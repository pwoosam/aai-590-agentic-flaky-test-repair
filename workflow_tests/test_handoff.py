import asyncio
import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from src.workflow.__main__ import configure, freeze, live_provider, verify_live_models
from src.workflow.cases import load_cases
from src.workflow.experiment import fingerprint, summarize, write_json
from src.workflow.graph import ARMS
from src.workflow.prompting import (
    COORDINATOR_PREFLIGHT_SIGNAL,
    coordinator_message,
    coordinator_routing_signal,
    prompt_messages,
    qwen_preflight_messages,
    retry_feedback,
)
from src.workflow.providers import (
    BASE,
    QWEN_7B_BASE,
    QWEN_7B_REVISION,
    REVISION,
    ProviderFailure,
    Qwen,
)


class HandoffTests(unittest.TestCase):
    def test_external_prompt_templates_render_numbered_source_and_probe_messages(self):
        context = {
            "test": "ExampleTest#check",
            "environment": {"Java version": 11},
            "files": [
                {"path": "ExampleTest.java", "kind": "failing test", "text": "line\n"}
            ],
        }
        diagnostic = retry_feedback("compile_failure", "compiler message", "candidate")
        self.assertEqual(
            prompt_messages(context, diagnostic),
            [
                {
                    "role": "system",
                    "content": (
                        "Repair the reported flaky Java test while preserving its intended assertions. "
                        "Return only a complete unified diff with file headers and all hunks. "
                        "Start the first line with `diff --git ` or `--- `. "
                        "Do not include a `diff -ruN` command line, Markdown fences, or an explanation. "
                        "Keep the patch as small as possible while preserving the original assertions. "
                        "Use the displayed source and repository-relative paths exactly. Line numbers "
                        "before `|` identify original source lines; do not copy the display prefixes into "
                        "the hunk body. "
                        "Inside each hunk, prefix every unchanged line with one literal space before "
                        "its original indentation, each removed line with `-`, and each added line "
                        "with `+`. Make the `@@` line counts match the lines in the hunk.\n\n"
                        "Example format only (unrelated to the requested repair):\n"
                        "--- a/src/main/java/example/Counter.java\n"
                        "+++ b/src/main/java/example/Counter.java\n"
                        "@@ -8,3 +8,3 @@\n"
                        "     int initial() {\n"
                        "-        return 0;\n"
                        "+        return 1;\n"
                        "     }"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Failing test: ExampleTest#check\nEnvironment:\nJava version: 11\n"
                        "\nPrior rejected proposal; replace the full diff:\n"
                        "compile_failure: compiler message\nPrior candidate excerpt:\ncandidate\n"
                        "\nFile: ExampleTest.java (failing test)\n1| line\n"
                    ),
                },
            ],
        )
        self.assertEqual(
            coordinator_message(
                ("test_context", "related_context"),
                coordinator_routing_signal("nondex"),
            ),
            "Select a route label: test_context, related_context. The trigger recipe is "
            "nondex. Select test_context for a test-local repair, or related_context to "
            "also include original imports and Maven configuration.",
        )
        self.assertEqual(
            coordinator_message(("ready",), COORDINATOR_PREFLIGHT_SIGNAL),
            "Select a route label: ready. provider connectivity check",
        )
        self.assertEqual(
            qwen_preflight_messages(),
            [{"role": "user", "content": "Reply with READY. Do not write code."}],
        )

    def test_dotenv_fallback_and_shell_precedence_do_not_persist_secrets(self):
        args = Namespace(
            replay=None,
            profile="benchmark",
            split="validation",
            arm=None,
            coordinator="gpt-6.1-sol",
            allow_public_source=True,
            attempts=None,
            trigger_trials=None,
            control_trials=None,
            timeout=None,
            image=None,
            regression_scope="module",
            jobs=1,
        )
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / ".env").write_text(
                "export QWEN_ENDPOINT='http://127.0.0.1:8000/v1/chat/completions'\n"
                "QWEN_BASE_MODEL=file-base\n"
                "QWEN_ADAPTED_MODEL=adapted\n"
                f"QWEN_ADAPTER_SHA256={'a' * 64}\n"
                "QWEN_API_KEY='file-token-${UNRELATED}'\n"
                "UNRELATED=should-not-be-loaded\n",
                encoding="utf-8",
            )
            shell = {"QWEN_BASE_MODEL": "shell-base"}
            with patch("src.workflow.__main__.ROOT", root), patch.dict(
                os.environ, shell, clear=True
            ):
                settings, live = configure(args)
                self.assertEqual(
                    settings["models"],
                    {
                        "QWEN_BASE_MODEL": "shell-base",
                        "QWEN_ADAPTED_MODEL": "adapted",
                        "QWEN_ADAPTER_SHA256": "a" * 64,
                    },
                )
                self.assertEqual(dict(os.environ), shell)
                provider = live_provider(live, "workflow-base")
                self.assertEqual(settings["qwen_timeout_seconds"], 300)
                self.assertEqual(settings["qwen_max_tokens"], 2048)
                args.qwen_max_tokens = 1024
                capped, _ = configure(args)
                for arm in ARMS:
                    self.assertEqual(
                        live_provider(
                            live, arm, max_tokens=capped["qwen_max_tokens"]
                        ).max_tokens,
                        1024,
                    )
                args.qwen_max_tokens = 2049
                with self.assertRaisesRegex(ValueError, "--qwen-max-tokens"):
                    configure(args)
                args.qwen_max_tokens = 2048
                self.assertEqual(settings["user_prompt_char_limit"], 7500)
                self.assertEqual(
                    settings["diff_prompt_policy"], "source_mismatch_feedback_v4"
                )
                self.assertEqual(
                    settings["candidate_format_policy"], "source_whitespace_v5"
                )
                self.assertEqual(
                    settings["reproduction_policy"], "stop_after_pass_and_failure_v1"
                )
                self.assertEqual(provider.timeout, settings["qwen_timeout_seconds"])
                self.assertEqual(provider.api_key, "file-token-${UNRELATED}")
                self.assertNotIn("file-token", repr(provider))
                os.environ["QWEN_API_KEY"] = "shell-token"
                self.assertEqual(
                    live_provider(configure(args)[1], "workflow-base").api_key,
                    "shell-token",
                )
                (root / ".env").unlink()
                with self.assertRaisesRegex(ValueError, "QWEN_ENDPOINT"):
                    configure(args)

    def test_qwen_uses_300_second_http_timeout(self):
        provider = Qwen("http://127.0.0.1:8000/v1/chat/completions", "base", api_key="")
        with patch("src.workflow.providers.build_opener") as build_opener:
            opener = build_opener.return_value
            opener.open.side_effect = TimeoutError
            with self.assertRaisesRegex(ProviderFailure, "provider_timeout"):
                provider._request({"model": "base"})
            self.assertEqual(opener.open.call_args.kwargs["timeout"], 300)

    def test_7b_pins_identity_without_enabling_holdout(self):
        args = Namespace(
            qwen_checkpoint="7b",
            qwen_max_tokens=1024,
            replay=None,
            profile="benchmark",
            split="validation",
            arm=None,
            case=["pilot-case"],
            coordinator="gpt-6.1-sol",
            allow_public_source=True,
            attempts=None,
            trigger_trials=None,
            control_trials=None,
            timeout=None,
            image=None,
            regression_scope="module",
            jobs=1,
        )
        inputs = {
            "QWEN_ENDPOINT": "http://127.0.0.1:8000/v1/chat/completions",
            "QWEN_BASE_MODEL": "base",
            "QWEN_ADAPTED_MODEL": "adapted",
            "QWEN_ADAPTER_SHA256": "a" * 64,
        }
        with patch("src.workflow.__main__.live_setup", return_value=inputs):
            settings, live = configure(args)
            self.assertEqual(
                settings["qwen_checkpoint"],
                {
                    "family": "7b",
                    "base": QWEN_7B_BASE,
                    "revision": QWEN_7B_REVISION,
                },
            )
            self.assertEqual(settings["qwen_max_tokens"], 1024)
            self.assertEqual(
                live_provider(live, "workflow-adapted", checkpoint="7b").checkpoint,
                "7b",
            )
            for overrides in (
                {"split": "test", "frozen": Path("frozen.json")},
                {"case": None},
                {"jobs": 2},
            ):
                with self.subTest(overrides=overrides), self.assertRaisesRegex(
                    ValueError, "explicit validation pilot"
                ):
                    configure(Namespace(**{**vars(args), **overrides}))

        def inference(provider, payload):
            return {
                "model": payload["model"],
                "choices": [{"message": {"content": "READY"}}],
                "reproflake_model": {
                    "base": QWEN_7B_BASE,
                    "revision": QWEN_7B_REVISION,
                    "quantization": "bnb-4bit-nf4",
                    "chat_template": "qwen2.5-instruct",
                    "do_sample": False,
                    "adapter_sha256": (
                        "a" * 64 if payload["model"] == "adapted" else None
                    ),
                },
            }

        with patch("src.workflow.providers.Qwen._request", inference):
            asyncio.run(verify_live_models(inputs, checkpoint="7b"))
            with self.assertRaisesRegex(
                ProviderFailure, "workflow-base preflight failed"
            ):
                asyncio.run(verify_live_models(inputs))
            with self.assertRaisesRegex(
                ProviderFailure, "workflow-adapted preflight failed"
            ):
                asyncio.run(
                    verify_live_models(
                        dict(inputs, QWEN_ADAPTER_SHA256="b" * 64), checkpoint="7b"
                    )
                )

    def test_preflight_dispatches_only_generic_prompts_to_both_models(self):
        requests = []

        def inference(provider, payload):
            requests.append(payload)
            return {
                "model": provider.model,
                "choices": [{"message": {"content": "READY"}}],
                "reproflake_model": {
                    "base": BASE,
                    "revision": REVISION,
                    "quantization": "bnb-4bit-nf4",
                    "chat_template": "qwen2.5-instruct",
                    "do_sample": False,
                    "adapter_sha256": "a" * 64 if provider.model == "adapted" else None,
                },
            }

        inputs = {
            "QWEN_ENDPOINT": "http://127.0.0.1:8000/v1/chat/completions",
            "QWEN_BASE_MODEL": "base",
            "QWEN_ADAPTED_MODEL": "adapted",
            "QWEN_ADAPTER_SHA256": "a" * 64,
        }
        with patch("src.workflow.providers.Qwen._request", inference):
            asyncio.run(verify_live_models(inputs))
            self.assertEqual(
                [request["model"] for request in requests], ["base", "adapted"]
            )
            self.assertTrue(all(item["max_tokens"] == 16 for item in requests))
            self.assertEqual(requests[0]["messages"], requests[1]["messages"])
            self.assertIn("Do not write code", requests[0]["messages"][0]["content"])
            with self.assertRaisesRegex(
                ProviderFailure, "workflow-adapted preflight failed"
            ):
                asyncio.run(
                    verify_live_models(dict(inputs, QWEN_ADAPTER_SHA256="b" * 64))
                )

    def test_freeze_validated_cohort_and_export_paired_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cases = root / "cases.csv"
            cases.write_text(
                "case_id,project,split\nval-a,p1,validation\nval-b,p2,validation\n"
                "test-a,p3,test\ntest-b,p4,test\n",
                encoding="utf-8",
            )
            audit = root / "audit.json"
            write_json(
                audit, {"base": BASE, "revision": REVISION, "adapter_sha256": "a" * 64}
            )
            batch = root / "validation"
            batch.mkdir()
            manifest = {
                "split": "validation",
                "provider_mode": "live",
                "settings": {
                    "profile": "benchmark",
                    "models": {"QWEN_ADAPTER_SHA256": "a" * 64},
                },
                "case_ids": ["val-a", "val-b"],
                "arms": list(ARMS),
                "case_manifest": fingerprint(load_cases(cases)),
            }
            write_json(batch / "batch.json", manifest)
            records = [
                {
                    "case_id": identifier,
                    "project_id": project,
                    "arm": arm,
                    "split": "validation",
                    "provider_mode": "live",
                    "reproduced_status": "reproduced",
                    "attempt_count": 1,
                    "retry_count": 0,
                    "wall_clock_seconds": 2.0,
                    "validated": arm == "workflow-adapted",
                    "rejection_reason": (
                        None if arm == "workflow-adapted" else "compile_failure"
                    ),
                    "attempts": [
                        {"retry_category": None, "validated": arm == "workflow-adapted"}
                    ],
                }
                for identifier, project in (("val-a", "p1"), ("val-b", "p2"))
                for arm in ARMS
            ]
            path = batch / "runs.jsonl"

            def save(rows):
                path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

            args = Namespace(
                cases=cases,
                validation=batch,
                training_audit=audit,
                output=root / "frozen.json",
                limit=1,
                seed=590,
            )
            save(records[:-1])
            with self.assertRaisesRegex(ValueError, "unpaired"):
                freeze(args)
            save([dict(records[0], provider_mode="replay"), *records[1:]])
            with self.assertRaisesRegex(ValueError, "wrong split or provider mode"):
                freeze(args)
            save(records)
            freeze(args)
            frozen = json.loads(args.output.read_text(encoding="utf-8"))
            self.assertEqual(frozen["population_size"], 2)
            self.assertEqual(len(frozen["case_ids"]), 1)
            self.assertTrue(set(frozen["case_ids"]) <= {"test-a", "test-b"})
            summarize(records, root / "summary", manifest=manifest)
            report = (root / "summary" / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Not a held-out result", report)
            self.assertIn("workflow-adapted | workflow-base | 2 | 2 | 1.0", report)
