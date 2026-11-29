import asyncio
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from src.workflow.__main__ import freeze, verify_live_models
from src.workflow.cases import load_cases
from src.workflow.experiment import fingerprint, summarize, write_json
from src.workflow.graph import ARMS
from src.workflow.providers import BASE, REVISION, ProviderFailure


class HandoffTests(unittest.TestCase):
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
