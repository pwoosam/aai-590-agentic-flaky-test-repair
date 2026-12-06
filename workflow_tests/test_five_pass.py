import csv
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from src.holdout_local import Study
from src.workflow.__main__ import configure, execute, freeze
from src.workflow.cases import Case, load_cases
from src.workflow.experiment import fingerprint, jsonl, summarize, write_json
from src.workflow.graph import FIVE_PASS_ARMS, Run, run_case
from src.workflow.maven import Budget, Trial
from src.workflow.providers import Proposal

PATCH = """--- a/Test.java
+++ b/Test.java
@@ -1 +1 @@
-class Test { int value = 1; }
+class Test { int value = 2; }
"""


def run_args(family="7b", **overrides):
    values = dict(
        protocol="five-pass",
        source_review=Path("review/validation.json"),
        split="test",
        profile="benchmark",
        replay=None,
        arm=None,
        case=None,
        jobs=1,
        allow_public_source=True,
        qwen_checkpoint=family,
        coordinator="gpt-6.1-sol",
        attempts=2,
        trigger_trials=None,
        control_trials=None,
        timeout=300,
        regression_scope="module",
        image=None,
        frozen=Path("frozen.json"),
    )
    return Namespace(**(values | overrides))


LIVE = {
    "QWEN_BASE_MODEL": "base",
    "QWEN_ADAPTED_MODEL": "adapted",
    "QWEN_ADAPTER_SHA256": "a" * 64,
}


def settings(family="7b"):
    with patch("src.workflow.__main__.live_setup", return_value=LIVE):
        return configure(run_args(family))[0]


class FivePassTests(unittest.IsolatedAsyncioTestCase):
    def test_publisher_archive_ids_can_encode_nested_modules_with_plus(self):
        case = Case(
            "case",
            "org/project",
            "validation",
            "project=module+submodule=abcdef",
            "module/submodule",
            "Test#m",
        )
        self.assertEqual(case.archive_id, "project=module+submodule=abcdef")
        for unsafe in ("project/../../secret", "../outside", "project\\module"):
            with (
                self.subTest(unsafe=unsafe),
                self.assertRaisesRegex(ValueError, "Unsafe"),
            ):
                Case("case", "org/project", "validation", unsafe, ".", "Test#m")

    async def run_with(self, trials):
        case = Case("case", "org/project", "validation", "archive", ".", "Test#m")
        requests = []

        class Provider:
            mode = "live"

            async def propose_with_metadata(self, messages):
                requests.append(messages)
                return Proposal(PATCH)

        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp)
            (original / "Test.java").write_text("class Test { int value = 1; }\n")
            runner = Mock()
            runner.trial.side_effect = trials
            with (
                patch(
                    "src.workflow.graph.reproduce",
                    side_effect=AssertionError("original executed"),
                ),
                patch(
                    "src.workflow.maven.review_assertions",
                    side_effect=AssertionError("assertions reviewed"),
                ),
            ):
                result = await run_case(
                    Run(
                        case,
                        "workflow-base",
                        Budget(attempts=1),
                        original,
                        runner,
                        Provider(),
                        {"test": case.test_name, "environment": {}, "files": []},
                        None,
                        recipe="nondex",
                        five_pass=True,
                        candidate_history=(),
                    )
                )
            for invocation in runner.trial.call_args_list:
                self.assertEqual(invocation.args[1:], (case, "nondex", "trigger"))
                self.assertFalse(invocation.kwargs)
            self.assertEqual(result.candidate_history, ((1, PATCH),))
            self.assertIn("original was not run locally", requests[0][1]["content"])
        return result.record(), runner.trial.call_count

    async def test_exact_five_consecutive_post_patch_runs(self):
        passing = Trial({("Test", "m"): [("pass", "")]})
        row, count = await self.run_with([passing] * 5)
        self.assertEqual(count, 5)
        self.assertEqual(row["reproduced_status"], "not_checked")
        self.assertTrue(row["validated"])
        self.assertEqual(row["attempts"][0]["target_trials"], ["pass"] * 5)

    async def test_four_passes_do_not_hide_a_failure_or_absent_target(self):
        passing = Trial({("Test", "m"): [("pass", "")]})
        for last, reason in (
            (Trial({("Test", "m"): [("failure", "failed")]}), "target_still_fails"),
            (Trial({("Test", "m"): [("skipped", "")]}), "policy_rejection"),
            (Trial(error="maven_timeout"), "maven_timeout"),
        ):
            with self.subTest(reason=reason):
                row, count = await self.run_with([passing] * 4 + [last])
                self.assertEqual(count, 5)
                self.assertIsNot(row["validated"], True)
                self.assertEqual(
                    row["attempts"][0]["target_trials"], ["pass"] * 4 + [reason]
                )

    async def test_runner_retains_patches_and_records_blocked_cases_without_submission(
        self,
    ):
        async def propose(messages):
            return Proposal(PATCH)

        def stage(archive, case, root):
            self.assertEqual(case.case_id, "v")
            source = root / "source"
            source.mkdir()
            (source / "Test.java").write_text("class Test { int value = 1; }\n")
            return (
                source,
                root,
                {"test": case.test_name, "environment": {}, "files": []},
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            study = Study(root, root, root / "outputs", LIVE["QWEN_ADAPTER_SHA256"])
            study.cases.parent.mkdir(parents=True)
            study.cases.write_text(
                "case_id,project,split,archive_id,module,test_name,nondex_seed\n"
                "v,org/test,test,archive,.,Test#m,1\n"
                "blocked,org/test,test,archive,.,Test#m,1\n"
            )
            review = study.output / "review/test.json"
            review.parent.mkdir(parents=True)
            write_json(
                review,
                {
                    "cases": [
                        {"case_id": "v"},
                        {
                            "case_id": "blocked",
                            "flags": ["license_not_verified"],
                        },
                    ]
                },
            )
            run = run_args(
                "3b",
                source_review=review,
                cases=study.cases,
                archives=study.archives,
                output=study.output / "test",
                frozen=study.frozen,
            )
            provider = Mock(
                mode="live", propose_with_metadata=AsyncMock(side_effect=propose)
            )
            with (
                patch("src.workflow.__main__.ROOT", root),
                patch("src.workflow.__main__.live_setup", return_value=LIVE),
                patch(
                    "src.workflow.__main__.verify_live_models", new_callable=AsyncMock
                ),
                patch.object(Study, "require_review", return_value="verified"),
                patch("src.workflow.__main__.stage_archive", side_effect=stage),
                patch("src.workflow.__main__.live_provider", return_value=provider),
                patch("src.workflow.graph.coordinate", return_value="test_context"),
                patch(
                    "src.workflow.maven.Maven.trial",
                    return_value=Trial({("Test", "m"): [("pass", "")]}),
                ) as trial,
            ):
                freeze(
                    Namespace(
                        protocol="five-pass",
                        qwen_checkpoint="3b",
                        validation=None,
                        training_audit=None,
                        cases=study.cases,
                        seed=590,
                        limit=None,
                        output=study.frozen,
                        attempts=2,
                        timeout=300,
                    )
                )
                await execute(run)
                await execute(run)
            self.assertEqual(provider.propose_with_metadata.await_count, 2)
            self.assertEqual(trial.call_count, 10)
            records = jsonl(run.output / "runs.jsonl")
            self.assertEqual(
                [(r["case_id"], r["arm"]) for r in records],
                [
                    (case, arm)
                    for case in json.loads(study.frozen.read_text())["case_ids"]
                    for arm in FIVE_PASS_ARMS
                ],
            )
            self.assertTrue(
                all(r["validated"] is True for r in records if r["case_id"] == "v")
            )
            self.assertTrue(
                all(
                    r["rejection_reason"] == "source_review_blocked"
                    for r in records
                    if r["case_id"] == "blocked"
                )
            )
            for arm in FIVE_PASS_ARMS:
                out = run.output / "v" / arm
                self.assertEqual((out / "passing.patch").read_text(), PATCH)
                self.assertEqual(
                    json.loads((out / "candidates.json").read_text()),
                    [{"attempt": 1, "text": PATCH}],
                )

    def test_freeze_both_families_onto_same_full_cohort_and_summarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = root / "cases.csv"
            cases.write_text(
                "case_id,project,split\nv,org/val,validation\nt1,org/a,test\nt2,org/b,test\n"
            )
            seen = []
            for family in ("3b", "7b"):
                val = root / family
                val.mkdir()
                manifest = {
                    "split": "validation",
                    "provider_mode": "live",
                    "case_manifest": fingerprint(load_cases(cases)),
                    "case_ids": ["v"],
                    "arms": list(FIVE_PASS_ARMS),
                    "settings": settings(family),
                }
                records = [
                    {
                        "case_id": "v",
                        "project_id": "org/val",
                        "split": "validation",
                        "arm": arm,
                        "provider_mode": "live",
                        "reproduced_status": "not_checked",
                        "validated": arm == "workflow-adapted",
                        "attempt_count": 1,
                        "wall_clock_seconds": 1,
                        "retry_count": 0,
                        "rejection_reason": None,
                        "attempts": [
                            {
                                "validated": arm == "workflow-adapted",
                                "retry_category": None,
                            }
                        ],
                    }
                    for arm in FIVE_PASS_ARMS
                ]
                write_json(val / "batch.json", manifest)
                ledger = val / "runs.jsonl"
                ledger.write_text("".join(json.dumps(row) + "\n" for row in records))
                args = Namespace(
                    protocol="five-pass",
                    qwen_checkpoint=family,
                    validation=None,
                    training_audit=None,
                    attempts=2,
                    timeout=300,
                    cases=cases,
                    limit=1,
                    seed=590,
                    output=val / "frozen.json",
                )
                with patch("src.workflow.__main__.live_setup", return_value=LIVE):
                    with self.assertRaisesRegex(ValueError, "full test split"):
                        freeze(args)
                    args.limit = None
                    ledger.unlink()
                    freeze(args)
                frozen = json.loads(args.output.read_text())
                seen.append(frozen["case_ids"])
                self.assertEqual(frozen["experiment_version"], 2)
                self.assertEqual(frozen["cohort_source"], "full_test_split")
                self.assertNotIn("validation_evidence", frozen)
                self.assertEqual(set(frozen["case_ids"]), {"t1", "t2"})
                summarize(records, val / "paper", manifest=manifest)
                with (val / "paper/funnel.csv").open(newline="") as file:
                    base, adapted = list(csv.DictReader(file))
                self.assertNotIn("repair_rate_reproduced", base)
                self.assertEqual(adapted["five_pass_count"], "1")
                self.assertEqual(base["five_pass_count"], "0")
            self.assertEqual(*seen)
