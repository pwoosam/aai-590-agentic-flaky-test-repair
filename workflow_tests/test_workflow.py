import asyncio
import hashlib
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from src.workflow.cases import Case, prompt_messages, stage_archive
from src.workflow.experiment import complete_rows, select_cohort
from src.workflow.graph import Run, run_case
from src.workflow.maven import Baseline, Budget, Trial, Verdict, read_reports, screen
from src.workflow.providers import BASE, REVISION, ProviderFailure, Qwen
from src.workflow.training_audit import audit


class FixtureProposal:
    mode = "mock"

    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    async def propose(self, messages):
        self.requests.append(messages)
        result = next(self.replies)
        if isinstance(result, Exception):
            raise result
        return result


def fixture_case(arm, provider, attempts=3):
    case = Case("sample", "project", "fixture", "sample", ".", "example.Test#m")
    return Run(
        case,
        arm,
        Budget(attempts),
        Path("."),
        None,
        provider,
        {"test": case.test_name, "environment": {}, "files": []},
        None,
        recipe="fixture",
    )


class GraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_report_contains_the_applied_diff(self):
        provider = FixtureProposal(["raw model diff"])
        baseline = Baseline("reproduced", suite=Trial())
        with patch("src.workflow.graph.reproduce", return_value=baseline), patch(
            "src.workflow.graph.validate",
            return_value=Verdict(True, applied_patch="tested diff\r\n"),
        ):
            run = await run_case(fixture_case("one-shot-base", provider))
        self.assertEqual(run.candidate, "tested diff\r\n")

    async def exercise(self, arm, provider, verdicts, attempts=3):
        baseline = Baseline("reproduced", failure="original failure", suite=Trial())
        with patch("src.workflow.graph.reproduce", return_value=baseline), patch(
            "src.workflow.graph.validate", side_effect=verdicts
        ):
            run = await run_case(fixture_case(arm, provider, attempts))
        return run.record()

    async def test_categorized_retries(self):
        provider = FixtureProposal(["first", "second", "third"])
        row = await self.exercise(
            "workflow-base",
            provider,
            [
                Verdict(False, "malformed_diff", "line 1", True),
                Verdict(False, "compile_failure", "compiler message", True),
                Verdict(True),
            ],
        )
        self.assertEqual(row["attempt_count"], 3)
        self.assertEqual(row["retry_count"], 2)
        self.assertEqual(
            row["retry_counts_by_category"], {"malformed_diff": 1, "compile_failure": 1}
        )
        self.assertIn("compiler message", provider.requests[2][1]["content"])
        self.assertTrue(row["validated"])

    async def test_one_shot_does_not_retry_rejection(self):
        row = await self.exercise(
            "one-shot-base",
            FixtureProposal(["bad"]),
            [
                Verdict(False, "malformed_diff", retryable=True),
            ],
        )
        self.assertEqual(row["retry_count"], 0)
        self.assertEqual(row["rejection_reason"], "malformed_diff")
        self.assertIs(row["validated"], False)

    async def test_dispatched_retry_timeout_counts_without_candidate(self):
        row = await self.exercise(
            "workflow-base",
            FixtureProposal(
                [
                    "bad",
                    ProviderFailure("provider_timeout"),
                ]
            ),
            [Verdict(False, "compile_failure", retryable=True)],
        )
        self.assertEqual(row["attempt_count"], 1)
        self.assertEqual(row["retry_counts_by_category"], {"compile_failure": 1})
        self.assertIsNone(row["validated"])

    async def test_exhausted_run_counts_only_requests_sent(self):
        row = await self.exercise(
            "workflow-base",
            FixtureProposal(["a", "b"]),
            [
                Verdict(False, "malformed_diff", retryable=True),
                Verdict(False, "compile_failure", retryable=True),
            ],
            attempts=2,
        )
        self.assertEqual(row["retry_counts_by_category"], {"malformed_diff": 1})
        self.assertEqual(row["stop_reason"], "attempt_budget")


class IntakeTests(unittest.TestCase):
    def test_blind_mount_and_prompt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "case.zip"
            with ZipFile(archive, "w") as file:
                file.writestr("a/Flaky/pom.xml", "<project/>")
                file.writestr(
                    "a/Flaky/src/test/java/example/Test.java",
                    "class Test { void m() {} }",
                )
                for forbidden in (
                    "a/Fixed.patch",
                    "a/Fixed/x.java",
                    "a/issue.txt",
                    "a/Flaky/Fixed.patch",
                    "a/Flaky/.nondex/TEST-Test.xml",
                ):
                    file.writestr(forbidden, "SECRET_REFERENCE_SOLUTION")
            case = Case("a", "project", "validation", "a", ".", "example.Test#m")
            original, cache, context = stage_archive(archive, case, root)
            self.assertEqual(
                len([path for path in original.rglob("*") if path.is_file()]), 2
            )
            self.assertEqual(list(cache.iterdir()), [])
            self.assertNotIn("SECRET_REFERENCE_SOLUTION", str(prompt_messages(context)))

    def test_nondex_report_is_read_separately_and_exact_target_matched(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            report = root / ".nondex" / "id" / "TEST-example.Test.xml"
            report.parent.mkdir(parents=True)
            report.write_text(
                '<testsuite><testcase classname="example.Test" name="m"><failure message="order"/></testcase>'
                '<testcase classname="example.Other" name="m"/></testsuite>',
                encoding="utf-8",
            )
            trial = Trial(read_reports(root, nondex=True))
            self.assertEqual(trial.target("example.Test#m"), [("failure", "order")])
            self.assertEqual(read_reports(root), {})

    def test_patch_mode_change_rejected(self):
        patch_text = "diff --git a/X.java b/X.java\nold mode 100644\nnew mode 120000\n"
        self.assertEqual(screen(Path("."), patch_text).reason, "policy_rejection")


class ExperimentTests(unittest.TestCase):
    def test_project_aware_sampling_and_pair_requirement(self):
        rows = [
            {"case_id": key, "project": project}
            for key, project in [("a1", "a"), ("a2", "a"), ("b1", "b")]
        ]
        cohort = select_cohort(rows, 2, 590)
        self.assertIn("b1", cohort)
        self.assertEqual(cohort, select_cohort(list(reversed(rows)), 2, 590))
        with self.assertRaisesRegex(ValueError, "unpaired"):
            complete_rows([], cohort, ["workflow-base"])

    def test_mock_http_contract_rejects_mismatched_live_identity(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(
                    json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                )
                requested = seen[-1]["model"]
                result = {
                    "model": requested,
                    "choices": [{"message": {"content": "test diff"}}],
                }
                if requested != "qwen-test":
                    result["reproflake_model"] = {
                        "base": BASE,
                        "revision": REVISION,
                        "adapter_sha256": "a" * 64 if requested == "adapted" else None,
                        "quantization": "bnb-4bit-nf4",
                        "chat_template": "qwen2.5-instruct",
                        "do_sample": False,
                    }
                body = json.dumps(result).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
                reply = asyncio.run(Qwen(url, "qwen-test", mode="mock").propose([]))
                self.assertEqual(reply, "test diff")
                self.assertEqual(seen[0]["temperature"], 0)
                with self.assertRaisesRegex(ProviderFailure, "mismatch"):
                    asyncio.run(Qwen(url, "qwen-test").propose([]))
                self.assertEqual(
                    asyncio.run(Qwen(url, "base").propose([])), "test diff"
                )
                self.assertEqual(
                    asyncio.run(Qwen(url, "adapted", "a" * 64).propose([])), "test diff"
                )
                with self.assertRaisesRegex(ProviderFailure, "mismatch"):
                    asyncio.run(Qwen(url, "adapted", "b" * 64).propose([]))
            finally:
                server.shutdown()
                worker.join()

    def test_training_audit_accepts_post_state_final_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "train"
            adapter = train / "adapter"
            comparison = root / "comparison-validation"
            adapter.mkdir(parents=True)
            comparison.mkdir()

            def put(path, content):
                path.write_text(json.dumps(content), encoding="utf-8")

            config = {"model_id": BASE, "revision": REVISION}
            weight = b"synthetic adapter for test only"
            (adapter / "adapter_model.safetensors").write_bytes(weight)
            put(adapter / "adapter_config.json", {})
            put(adapter / "tokenizer_config.json", {})
            put(
                train / "run_config.json",
                {
                    "config": config,
                    "data_manifest_sha256": "dataset",
                    "dry_run": False,
                },
            )
            put(
                comparison / "run_config.json",
                {
                    "config": config,
                    "data_manifest_sha256": "dataset",
                    "split": "validation",
                    "adapter_sha256": hashlib.sha256(weight).hexdigest(),
                },
            )
            history = [
                {"step": 1, "loss": 1.0, "eval_loss": 1.1},
                {"step": 2, "loss": 0.6, "eval_loss": 0.9},
            ]
            put(train / "trainer_state.json", {"log_history": history})
            (train / "metrics.jsonl").write_text(
                "\n".join(map(json.dumps, [*history, {"step": 2, "eval_loss": 0.8}])),
                encoding="utf-8",
            )
            put(
                comparison / "validation_likelihood.json",
                {
                    "cohort": "matched validation",
                    "base": {
                        "examples": 3,
                        "sequence_sha256": "sequences",
                        "cross_entropy": 1.0,
                    },
                    "lora": {
                        "examples": 3,
                        "sequence_sha256": "sequences",
                        "cross_entropy": 0.8,
                    },
                },
            )
            audit(root, root / "audit")
            self.assertTrue((root / "audit" / "loss.svg").is_file())
            self.assertIn("0.9", (root / "audit" / "loss.csv").read_text())
