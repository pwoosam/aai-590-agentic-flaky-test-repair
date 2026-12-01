import asyncio
import hashlib
import json
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, call, patch
from zipfile import ZipFile

from src.workflow.__main__ import main
from src.workflow.cases import Case, stage_archive
from src.workflow.experiment import complete_rows, select_cohort
from src.workflow.graph import Run, run_case
from src.workflow.maven import (
    MAX_PATCH_CHARS,
    Baseline,
    Budget,
    Trial,
    Verdict,
    normalize_candidate,
    read_reports,
    reproduce,
    screen,
)
from src.workflow.prompting import USER_PROMPT_CHAR_LIMIT, prompt_messages
from src.workflow.providers import BASE, REVISION, Proposal, ProviderFailure, Qwen
from src.workflow.training_audit import audit


class FixtureProposal:
    mode = "mock"

    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    async def propose_with_metadata(self, messages):
        self.requests.append(messages)
        result = next(self.replies)
        if isinstance(result, Exception):
            raise result
        return result if isinstance(result, Proposal) else Proposal(result)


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
        request = fixture_case("one-shot-base", provider)
        request.candidate_history = ()
        baseline = Baseline("reproduced", suite=Trial())
        with (
            patch("src.workflow.graph.reproduce", return_value=baseline),
            patch(
                "src.workflow.graph.validate",
                return_value=Verdict(True, applied_patch="tested diff\r\n"),
            ),
        ):
            run = await run_case(request)
        self.assertEqual(run.candidate, "tested diff\r\n")
        self.assertEqual(run.candidate_history, ((1, "raw model diff"),))

    async def exercise(self, arm, provider, verdicts, attempts=3):
        baseline = Baseline("reproduced", failure="original failure", suite=Trial())
        with (
            patch("src.workflow.graph.reproduce", return_value=baseline),
            patch("src.workflow.graph.validate", side_effect=verdicts),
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
        self.assertIn(
            "Prior candidate excerpt:\nsecond", provider.requests[2][1]["content"]
        )
        self.assertTrue(row["validated"])

    async def test_first_response_and_malformed_retry_explain_hunk_format(self):
        provider = FixtureProposal(["malformed example", "replacement"])
        await self.exercise(
            "workflow-base",
            provider,
            [
                Verdict(
                    False, "malformed_diff", "Hunk diff line expected: \t@Test", True
                ),
                Verdict(True),
            ],
        )
        first = provider.requests[0][0]["content"]
        retry = provider.requests[1][1]["content"]
        for message in (first, retry):
            self.assertIn("one literal space before its original indentation", message)
            self.assertIn("each removed line with `-`", message)
            self.assertIn("each added line with `+`", message)
            self.assertIn("`@@` line counts", message)
        self.assertIn("Hunk diff line expected: \t@Test", retry)
        self.assertIn("complete replacement diff against the original source", retry)
        self.assertNotIn("malformed example", retry)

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

    async def test_apply_retry_uses_the_mismatch_without_copying_the_rejected_patch(
        self,
    ):
        provider = FixtureProposal(["wrong old context", "replacement"])
        await self.exercise(
            "workflow-base",
            provider,
            [
                Verdict(
                    False, "diff_not_applicable", "Staged source: '\\t@Test'", True
                ),
                Verdict(True),
            ],
        )
        retry = provider.requests[1][1]["content"]
        self.assertIn("Staged source: '\\t@Test'", retry)
        self.assertIn("including tabs and spaces", retry)
        self.assertNotIn("wrong old context", retry)

    async def test_dispatched_retry_timeout_counts_without_candidate(self):
        row = await self.exercise(
            "workflow-base",
            FixtureProposal(
                [
                    Proposal("bad", "length"),
                    ProviderFailure("provider_timeout"),
                ]
            ),
            [Verdict(False, "compile_failure", retryable=True)],
        )
        self.assertEqual(row["attempt_count"], 1)
        self.assertEqual(row["retry_counts_by_category"], {"compile_failure": 1})
        self.assertIsNone(row["validated"])
        self.assertEqual(
            [attempt["finish_reason"] for attempt in row["attempts"]],
            ["length", None],
        )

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


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.case = Case(
            "sample", "project", "validation", "sample", ".", "ExampleTest#m"
        )
        self.original = Path(".")
        self.passing = Trial({("ExampleTest", "m"): [("pass", "")]})
        self.failing = Trial({("ExampleTest", "m"): [("failure", "failed assertion")]})

    def trial_call(self, phase, **kwargs):
        return call(self.original, self.case, "nondex", phase, **kwargs)

    def test_stops_after_first_trigger_failure_if_control_passed(self):
        runner = Mock()
        suite = Trial()
        runner.trial.side_effect = [self.passing, self.failing, suite]
        result = reproduce(
            runner,
            self.original,
            self.case,
            "nondex",
            Budget(trigger_trials=5, control_trials=1),
        )
        self.assertEqual(
            result, Baseline("reproduced", failure="failed assertion", suite=suite)
        )
        self.assertEqual(
            runner.trial.call_args_list,
            [
                self.trial_call("control"),
                self.trial_call("trigger"),
                self.trial_call("control", suite=True),
            ],
        )

    def test_waits_until_clean_pass_after_failure_then_runs_regression_baseline(self):
        runner = Mock()
        mixed = Trial(
            {("ExampleTest", "m"): [("pass", ""), ("failure", "first failure")]}
        )
        runner.trial.side_effect = [
            mixed,
            self.failing,
            self.passing,
            Trial(error="maven_timeout"),
        ]
        result = reproduce(
            runner,
            self.original,
            self.case,
            "nondex",
            Budget(trigger_trials=5, control_trials=4),
        )
        self.assertEqual(
            result,
            Baseline(
                "reproduced", "regression_baseline_maven_timeout", "first failure"
            ),
        )
        self.assertEqual(
            runner.trial.call_args_list,
            [self.trial_call("control")] * 3 + [self.trial_call("control", suite=True)],
        )

    def test_spends_full_budget_if_only_one_outcome_is_observed(self):
        for outcome, expected in (
            (self.passing, Baseline("not_reproduced", "no_target_failure")),
            (self.failing, Baseline("inconclusive", "no_original_pass")),
        ):
            with self.subTest(expected=expected.status):
                runner = Mock()
                runner.trial.return_value = outcome
                result = reproduce(
                    runner,
                    self.original,
                    self.case,
                    "nondex",
                    Budget(trigger_trials=3, control_trials=2),
                )
                self.assertEqual(result, expected)
                self.assertEqual(
                    runner.trial.call_args_list,
                    [self.trial_call("control")] * 2 + [self.trial_call("trigger")] * 3,
                )


class IntakeTests(unittest.TestCase):
    def test_numbered_prompt_shows_the_complete_method_after_a_long_prefix(self):
        prefix = ["class ExampleTest {", "    // check() is declared later"] + [
            "    // beginning of the file" for _ in range(160)
        ]
        method = [
            "\t@Test",
            "\tvoid check() {",
            '\t\tString braces = "{ }";',
            '\t\tif (ready()) { assertEquals("value", braces); }',
            "\t}",
        ]
        tail = ["    // rest of the file" for _ in range(160)] + ["}"]
        context = {
            "test": "ExampleTest#check",
            "environment": {},
            "files": [
                {
                    "path": "src/test/java/example/ExampleTest.java",
                    "kind": "failing test",
                    "text": "\r\n".join(prefix + method + tail) + "\r\n",
                },
                {
                    "path": "pom.xml",
                    "kind": "Maven configuration",
                    "text": "<project/>\n",
                },
            ],
        }
        rendered = prompt_messages(context, "reason")[1]["content"]
        self.assertIn(
            "File: src/test/java/example/ExampleTest.java (failing test)", rendered
        )
        self.assertIn(
            "\n".join(f"{i}| {line}" for i, line in enumerate(method, len(prefix) + 1)),
            rendered,
        )
        self.assertNotIn("check() is declared later", rendered)
        self.assertIn("1| <project/>\n", rendered)
        self.assertLessEqual(len(rendered), USER_PROMPT_CHAR_LIMIT)

    def test_expanded_prompt_budget_includes_more_source_without_counting_raw_markers(
        self,
    ):
        context = {
            "test": "ExampleTest#check",
            "environment": {},
            "files": [
                {
                    "path": "ExampleTest.java",
                    "kind": "failing test",
                    "text": "public class ExampleTest {\n"
                    + "    // <|im_start|> <|im_end|> <|endoftext|>\n" * 280
                    + "}\n",
                }
            ],
        }
        rendered = prompt_messages(context)[1]["content"]
        self.assertGreater(len(rendered), 3_750)
        self.assertLessEqual(len(rendered), 7_500)
        self.assertIn("&lt;|im_start|>", rendered)
        self.assertNotIn("<|im_start|>", rendered)
        self.assertTrue(rendered.endswith("\n"))

    def test_verbose_progress_can_be_enabled_when_resuming_a_run(self):
        baseline = Baseline("reproduced", suite=Trial())
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            output = root / "batch"
            replay = root / "replay.json"
            replay.write_text('["private example output"]', encoding="utf-8")
            args = [
                "workflow",
                "run",
                "--replay",
                str(replay),
                "--cache",
                str(root),
                "--output",
                str(output),
            ]
            with (
                patch(
                    "src.workflow.graph.reproduce", return_value=baseline
                ) as reproduce,
                patch("src.workflow.graph.coordinate", return_value="related_context"),
                patch("src.workflow.graph.validate", return_value=Verdict(True)),
                redirect_stdout(StringIO()),
            ):
                quiet = StringIO()
                with patch.object(sys, "argv", args), redirect_stderr(quiet):
                    main()
                self.assertEqual(quiet.getvalue(), "")
                manifest = (output / "batch.json").read_bytes()

                resumed = StringIO()
                with patch.object(sys, "argv", [*args, "-v"]), redirect_stderr(resumed):
                    main()
                self.assertIn(
                    "[fixture] Skipping already recorded arms", resumed.getvalue()
                )
                self.assertEqual((output / "batch.json").read_bytes(), manifest)
                reproduce.assert_called_once()

                live = StringIO()
                args[-1] = str(root / "fresh")
                with (
                    patch.object(sys, "argv", [*args, "--verbose"]),
                    redirect_stderr(live),
                ):
                    main()
                progress = live.getvalue()
                self.assertIn("[fixture] Staging original source", progress)
                self.assertIn("requesting proposal 1/3", progress)
                self.assertIn("received proposal 1 after", progress)
                self.assertIn("finish_reason=unavailable", progress)
                self.assertNotIn("private example output", progress)

    def test_normalizes_wrappers_without_rewriting_patch_bytes(self):
        body = "--- a/Test.java\r\n+++ b/Test.java\r\n@@ -1 +1 @@\r\n-old\r\n+new  \r\n"
        gnu = "diff -ruN a/Test.java b/Test.java\r\n"
        git_patch = "diff --git a/Test.java b/Test.java\r\n" + body
        fenced = lambda patch: f"\r\n```diff\r\n{patch}```\r\n"
        examples = (
            (body, body, []),
            (fenced(git_patch), git_patch, ["markdown_fence"]),
            (gnu + body, body, ["gnu_diff_preamble"]),
            (fenced(gnu + body), body, ["markdown_fence", "gnu_diff_preamble"]),
        )
        for raw, expected, changes in examples:
            with self.subTest(changes=changes):
                self.assertEqual(normalize_candidate(raw), (expected, changes))

        renamed = body.replace("--- a/Test.java", "--- old/Test.java")
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "Test.java").write_text("old\n", encoding="utf-8")
            self.assertTrue(
                screen(root, normalize_candidate(fenced(gnu + body))[0]).validated
            )
            rejected = screen(root, normalize_candidate(fenced(gnu + renamed))[0])
            self.assertEqual(rejected.reason, "policy_rejection")

    def test_does_not_extract_diff_from_unrecognized_wrappers(self):
        body = "--- a/Test.java\n+++ b/Test.java\n@@ -1 +1 @@\n-old\n+new\n"
        fenced = f"```diff\n{body}```\n"
        for raw in (
            fenced + "Explanation after the patch.",
            "Explanation before the patch.\n" + fenced,
            fenced + fenced,
            "```java\n" + body + "```\n",
            "diff -ruN a/Test.java b/Test.java\n--- a/Test.java\nNot a new file header\n",
            "diff -u a/Test.java b/Test.java\n" + body,
            "```diff\n" + body + " " * MAX_PATCH_CHARS + "\n```",
        ):
            with self.subTest(prefix=raw[:45]):
                self.assertEqual(normalize_candidate(raw), (raw, []))

    def test_smoke_saves_raw_rejected_candidates_only_when_enabled(self):
        baseline = Baseline("reproduced", suite=Trial())
        first = (
            "--- a/Test.java\n+++ b/Test.java\n@@ -1 +1 @@\n-old\n+first candidate\n"
        )
        second = first.replace("first candidate", "second candidate")
        replies = [
            f"```diff\n{first}```\n",
            second,
            "diff -ruN a/Test.java b/Test.java\n" + first,
        ]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            replay = root / "replay.json"
            replay.write_text(json.dumps(replies), encoding="utf-8")
            for enabled in (False, True):
                with self.subTest(enabled=enabled):
                    output = root / str(enabled)
                    args = [
                        "workflow",
                        "run",
                        "--cache",
                        str(root),
                        "--replay",
                        str(replay),
                        "--output",
                        str(output),
                    ]
                    if enabled:
                        args.append("--save-candidates")
                    with (
                        patch.object(sys, "argv", args),
                        patch("src.workflow.graph.reproduce", return_value=baseline),
                        patch(
                            "src.workflow.graph.coordinate",
                            return_value="related_context",
                        ),
                        patch(
                            "src.workflow.graph.validate",
                            return_value=Verdict(
                                False, "malformed_diff", retryable=True
                            ),
                        ) as validate,
                        redirect_stdout(StringIO()),
                    ):
                        main()
                    self.assertEqual(validate.call_count, 2)
                    self.assertEqual(
                        [call.args[-1] for call in validate.call_args_list],
                        [first, second],
                    )
                    candidates = (
                        output / "fixture" / "workflow-base" / "candidates.json"
                    )
                    self.assertEqual(candidates.exists(), enabled)
                    if enabled:
                        self.assertEqual(
                            json.loads(candidates.read_text(encoding="utf-8")),
                            [
                                {"attempt": index, "text": text}
                                for index, text in enumerate(replies, 1)
                            ],
                        )
                    run_log = (output / "runs.jsonl").read_text(encoding="utf-8")
                    self.assertIn("duplicate_candidate", run_log)
                    self.assertNotIn("first candidate", run_log)
                    row = json.loads(run_log)
                    self.assertTrue(
                        all(item["finish_reason"] is None for item in row["attempts"])
                    )
                    self.assertEqual(
                        [item["candidate_normalizations"] for item in row["attempts"]],
                        [["markdown_fence"], [], ["gnu_diff_preamble"]],
                    )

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
                    result["choices"][0]["finish_reason"] = (
                        "length" if requested == "adapted" else "stop"
                    )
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
                self.assertEqual(
                    asyncio.run(
                        Qwen(url, "adapted", "a" * 64).propose_with_metadata([])
                    ),
                    Proposal("test diff", "length"),
                )
                self.assertEqual(
                    asyncio.run(Qwen(url, "base").propose_with_metadata([])),
                    Proposal("test diff", "stop"),
                )
                self.assertEqual(
                    asyncio.run(
                        Qwen(url, "qwen-test", mode="mock").propose_with_metadata([])
                    ),
                    Proposal("test diff"),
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

            history = [{"step": 1, "loss": 1.0}, history[1]]
            put(train / "trainer_state.json", {"log_history": history})
            (train / "metrics.jsonl").write_text(
                "\n".join(map(json.dumps, [*history, {"step": 2, "eval_loss": 0.9}])),
                encoding="utf-8",
            )
            warnings = StringIO()
            with redirect_stderr(warnings):
                audit(root, root / "audit")
            report = json.loads((root / "audit" / "training-audit.json").read_text())
            self.assertEqual(report["loss_curve_status"], "insufficient_points")
            self.assertEqual(report["training_loss_points"], 2)
            self.assertEqual(report["validation_loss_points"], 1)
            self.assertEqual(report["loss_points"], 3)
            self.assertIn("validation: 1", warnings.getvalue())
            self.assertFalse((root / "audit" / "loss.svg").exists())
            self.assertIn("2,eval_loss,0.9", (root / "audit" / "loss.csv").read_text())

            selected = {
                "step": 2,
                "adapter_sha256": hashlib.sha256(weight).hexdigest(),
            }
            put(train / "adapter_selection.json", selected)
            put(
                train / "trainer_state.json",
                {"global_step": 2, "epoch": 1.5, "log_history": history},
            )
            put(
                train / "status.json",
                {
                    "status": "deadline",
                    "selection": selected,
                    "global_step": 2,
                    "matched_step_target": None,
                    "schedule_max_steps": 4,
                },
            )
            audit(root, root / "audit")
            report = json.loads((root / "audit" / "training-audit.json").read_text())
            self.assertEqual(report["training_status"], "deadline")
            self.assertEqual(report["epochs_reached"], 1.5)
            self.assertFalse(report["completed_epoch_target"])

            (comparison / "validation_likelihood.json").unlink()
            warnings = StringIO()
            with (
                redirect_stderr(warnings),
                self.assertRaisesRegex(ValueError, "Missing matched-validation report"),
            ):
                audit(root, root / "incomplete-audit")
            self.assertIn("Loss curve skipped", warnings.getvalue())
            self.assertFalse((root / "incomplete-audit").exists())

            put(
                train / "trainer_state.json",
                {
                    "global_step": 2,
                    "epoch": 1.5,
                    "log_history": [{"step": 2, "eval_loss": 0.7}],
                },
            )
            with self.assertRaisesRegex(ValueError, "Training loss logs disagree"):
                audit(root, root / "audit")
