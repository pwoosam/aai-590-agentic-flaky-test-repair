import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.holdout_local import (
    LICENSE_TEXT,
    SENSITIVE_TEXT,
    Study,
    check_batch,
    confirmation,
    digest,
)
from src.workflow.experiment import fingerprint
from src.workflow.graph import ARMS
from src.workflow.cases import Case
from src.workflow.maven import Maven, NONDEX, STUDY_IMAGES


class HoldoutLocalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = [
            {"case_id": "case1", "project": "p1", "split": "test"},
            {"case_id": "case2", "project": "p2", "split": "test"},
        ]
        self.ids = [row["case_id"] for row in self.rows]
        self.settings = {"profile": "benchmark"}
        self.manifest = {
            "split": "test",
            "provider_mode": "live",
            "case_ids": self.ids,
            "arms": list(ARMS),
            "settings": self.settings,
            "case_manifest": fingerprint(self.rows),
        }
        self.output = self.root / "study"
        self.output.mkdir()
        self.test = self.output / "test"
        self.test.mkdir()
        (self.test / "batch.json").write_text(json.dumps(self.manifest))
        self.records = [
            {
                **row,
                "project_id": row["project"],
                "arm": arm,
                "provider_mode": "live",
                "reproduced_status": "reproduced",
                "validated": arm == "workflow-adapted",
                "attempt_count": 1,
                "retry_count": 0,
                "wall_clock_seconds": 2.0,
                "rejection_reason": (
                    None if arm == "workflow-adapted" else "diff_not_applicable"
                ),
                "stop_reason": None,
                "attempts": [
                    {
                        "candidate_returned": True,
                        "retry_category": None,
                        "validated": arm == "workflow-adapted",
                    }
                ],
            }
            for row in self.rows
            for arm in ARMS
        ]

    def write_runs(self, rows):
        (self.test / "runs.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )

    def check(self, complete):
        return check_batch(
            self.test,
            "test",
            self.rows,
            self.ids,
            settings=self.settings,
            require_complete=complete,
        )

    def test_only_complete_case_prefix_can_resume(self):
        self.write_runs(self.records[:3])
        self.assertEqual(len(self.check(False)[1]), 3)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.check(True)
        for invalid in (self.records[:4], self.records[3:], self.records[:3] * 2):
            with self.subTest(count=len(invalid)):
                self.write_runs(invalid)
                with self.assertRaisesRegex(ValueError, "complete-case prefix"):
                    self.check(False)

    def test_wrong_project_extras_and_artifact_collision_rejected(self):
        self.write_runs([{**self.records[0], "project_id": "other"}])
        with self.assertRaisesRegex(ValueError, "record identity"):
            self.check(False)
        self.write_runs(self.records + self.records[:1])
        with self.assertRaisesRegex(ValueError, "unpaired"):
            self.check(True)
        self.write_runs(self.records[:3])
        (self.test / "case2" / ARMS[0]).mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Unrecorded case artifacts"):
            self.check(False)

    def test_manifest_confirmation_precedes_live_probes(self):
        study = Study(self.root, self.root, self.output, "test")
        study.frozen.write_text("{}")
        expected = confirmation(study.frozen, self.ids, self.test)
        self.assertIn(digest(study.frozen), expected)
        self.assertIn(str(self.test), expected)
        frozen = {**self.manifest, "population_size": 2}
        with (
            patch.object(Study, "frozen_identity", return_value=(frozen, {})),
            patch.object(Study, "rows", return_value=self.rows),
            patch.object(Study, "require_review", return_value="review"),
        ):
            with self.assertRaisesRegex(ValueError, "not authorized"):
                with study.authorized_holdout(lambda _: ""):
                    self.fail("An unconfirmed holdout became executable")
            self.assertFalse((self.output / "test-inputs.json").exists())

    def test_completed_holdout_does_not_prompt_or_create_new_authorization(self):
        self.write_runs(self.records)
        study = Study(self.root, self.root, self.output, "test")
        with (
            patch.object(Study, "frozen_identity", return_value=(self.manifest, {})),
            patch.object(Study, "rows", return_value=self.rows),
            patch.object(Study, "require_review") as review,
        ):
            with study.authorized_holdout(
                lambda _: self.fail("A completed batch triggered a prompt")
            ) as launch:
                self.assertIsNone(launch)
            review.assert_not_called()
        self.assertFalse((self.output / "test-inputs.json").exists())

    def test_source_checks_block_flagged_cases_without_an_approval_prompt(self):
        self.assertIsNotNone(
            LICENSE_TEXT.search("http://license.coscl.org.cn/MulanPSL2")
        )
        self.assertIsNotNone(SENSITIVE_TEXT.search("-----BEGIN PRIVATE KEY-----"))
        Study.check_review_findings(
            {"cases": [{"case_id": "unavailable", "unavailable": "case_metadata"}]}
        )
        with self.assertRaisesRegex(ValueError, "case2.*possible_sensitive_text"):
            Study.check_review_findings(
                {"cases": [{"case_id": "case2", "flags": ["possible_sensitive_text"]}]}
            )

    def test_java17_uses_packaged_nondex_only_when_jar_and_pom_are_present(self):
        plugin = self.root / "edu/illinois/nondex-maven-plugin/2.1.7"
        plugin.mkdir(parents=True)
        runner = Maven(self.root, STUDY_IMAGES["17"], 300)
        case = Case(
            "case",
            "org/project",
            "validation",
            "archive",
            ".",
            "T#test",
            java_version="17",
        )
        (plugin / "nondex-maven-plugin-2.1.7.jar").touch()
        self.assertEqual(runner.nondex_goal(case), NONDEX)
        (plugin / "nondex-maven-plugin-2.1.7.pom").touch()
        self.assertEqual(
            runner.nondex_goal(case), "edu.illinois:nondex-maven-plugin:2.1.7:nondex"
        )
        legacy = Case(
            "other",
            "org/project",
            "validation",
            "archive",
            ".",
            "T#test",
            java_version="11",
        )
        self.assertEqual(runner.nondex_goal(legacy), NONDEX)

    def test_image_identity_uses_runtime_resolution_and_cleans_up(self):
        study = Study(self.root, self.root, self.output, "test")
        image_id = "sha256:" + "a" * 64
        image = {"Os": "linux", "Architecture": "arm64", "Id": image_id}
        with (
            patch("src.holdout_local.IMAGES", {"17": STUDY_IMAGES["17"]}),
            patch("src.holdout_local.subprocess.check_output") as run,
        ):
            run.side_effect = ["container-id\n", image_id, json.dumps([image]), ""]
            self.assertEqual(study.image_identity()[STUDY_IMAGES["17"]]["id"], image_id)
            commands = [call.args[0] for call in run.call_args_list]
            self.assertEqual(
                commands[0][1:5],
                ["create", "--pull=never", "--network=none", STUDY_IMAGES["17"]],
            )
            self.assertEqual(commands[2], ["docker", "image", "inspect", image_id])
            self.assertEqual(commands[3], ["docker", "container", "rm", "container-id"])
            self.assertEqual(
                run.call_args_list[0].kwargs["env"]["DOCKER_DEFAULT_PLATFORM"],
                "linux/arm64",
            )
            run.reset_mock()
            run.side_effect = [
                "container-id",
                image_id,
                json.dumps([{**image, "Architecture": "amd64"}]),
                "",
            ]
            with self.assertRaisesRegex(ValueError, "platform"):
                study.image_identity()
            self.assertEqual(
                run.call_args.args[0], ["docker", "container", "rm", "container-id"]
            )
