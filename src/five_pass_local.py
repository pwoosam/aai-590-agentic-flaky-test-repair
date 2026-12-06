"""Notebook orchestration for the sequential 3B and 7B experiments."""

import csv
import sys
from dataclasses import replace
from pathlib import Path

from .holdout_local import (
    Study,
    bind,
    check_batch,
    digest,
    read,
    writer_lock,
)
from .workflow.experiment import fingerprint
from .workflow.graph import FIVE_PASS_ARMS
from .workflow.maven import FIVE_PASS_PROTOCOL, POST_PATCH_TRIALS
from .workflow.providers import QWEN_CHECKPOINTS

FLAGS = ("--attempts", "2", "--timeout", "300", "--qwen-max-tokens", "1024")
FAMILIES = ("3b", "7b")


class FivePassStudy:
    def __init__(self, repo: Path, output: Path, historical: Path):
        self.repo = repo
        self.output = output
        self.historical = historical
        self.study = Study(repo, repo, output, "")

    def for_family(self, family):
        if family not in FAMILIES:
            raise ValueError(f"Unknown model family: {family}")
        old_pilot = "pilot-qwen-1024" if family == "3b" else "pilot-qwen-7b-1024"
        adapter = read(self.historical / old_pilot / "batch.json")["settings"][
            "models"
        ]["QWEN_ADAPTER_SHA256"]
        return replace(
            self.study, output=self.output / family, expected_adapter=adapter
        )

    def _checked(self, family, split, *, require_complete=True):
        study = self.for_family(family)
        frozen = read(study.frozen) if split == "test" else None
        ids = frozen["case_ids"] if frozen else study.ids(split)
        settings = frozen["settings"] if frozen else None
        if frozen and (
            frozen["experiment_version"] != 2
            or frozen.get("cohort_source") != "full_test_split"
            or set(ids) != set(study.ids("test"))
            or len(ids) != len(study.ids("test"))
            or frozen["arms"] != list(FIVE_PASS_ARMS)
            or frozen["case_manifest"] != fingerprint(study.rows())
        ):
            raise ValueError(f"{family}: invalid full holdout freeze")
        manifest, records = check_batch(
            study.output / split,
            split,
            study.rows(),
            ids,
            settings=settings,
            arms=FIVE_PASS_ARMS,
            require_complete=require_complete,
        )
        if manifest:
            config = manifest["settings"]
            base, revision = QWEN_CHECKPOINTS[family]
            if (
                config.get("evaluation_protocol") != FIVE_PASS_PROTOCOL
                or config.get("post_patch_trials") != POST_PATCH_TRIALS
                or config.get("qwen_checkpoint")
                != {"family": family, "base": base, "revision": revision}
                or config["models"]["QWEN_ADAPTER_SHA256"] != study.expected_adapter
                or config["assertion_policy"] != "not_checked"
                or config["reproduction_policy"] != "not_checked"
            ):
                raise ValueError(f"{family}: wrong five-pass checkpoint or protocol")
            for record in records:
                attempts = [a for a in record["attempts"] if a.get("validated") is True]
                if (record["validated"] is True) != bool(attempts) or (
                    attempts
                    and (
                        len(attempts) != 1
                        or attempts[0]["target_trials"] != ["pass"] * POST_PATCH_TRIALS
                    )
                ):
                    raise ValueError(
                        f"{family}: five-pass outcome without exact trial evidence"
                    )
        return manifest, records, ids

    def _review_path(self, study, split, ids):
        study.review_packet(split, ids, five_pass=True)
        return study.output / "review" / f"{split}.json"

    def _run(self, study, family, split, review, lock):
        study.cli(
            "run",
            "--split",
            split,
            "--profile",
            "benchmark",
            "--protocol",
            FIVE_PASS_PROTOCOL,
            "--qwen-checkpoint",
            family,
            "--jobs",
            "1",
            "--allow-public-source",
            "--cases",
            study.cases,
            "--archives",
            study.archives,
            "--source-review",
            review,
            "--output",
            study.output / split,
            *FLAGS,
            *(("--frozen", study.frozen) if split == "test" else ()),
            private=True,
            lock=lock,
        )

    def freeze(self, family):
        study = self.for_family(family)
        study.ids("test")
        with writer_lock(self.output / ".study.lock") as lock:
            if family == "7b":
                self._checked("3b", "test")
            if not study.frozen.exists():
                study.check_endpoint_settings()
                study.cli(
                    "doctor",
                    "--qwen",
                    "--qwen-checkpoint",
                    family,
                    private=True,
                    lock=lock,
                )
                study.output.mkdir(parents=True, exist_ok=True)
                study.cli(
                    "freeze",
                    "--protocol",
                    FIVE_PASS_PROTOCOL,
                    "--qwen-checkpoint",
                    family,
                    "--cases",
                    study.cases,
                    "--output",
                    study.frozen,
                    *FLAGS,
                    lock=lock,
                )
            frozen = read(study.frozen)
            if (
                frozen["settings"]["qwen_checkpoint"]["family"] != family
                or frozen["settings"]["models"]["QWEN_ADAPTER_SHA256"]
                != study.expected_adapter
            ):
                raise ValueError(
                    f"{family}: freeze does not match the selected deployment"
                )
            bind(
                study.output / "frozen-provenance.json",
                {
                    "freeze_sha256": digest(study.frozen),
                    "protocol": study.protocol(),
                },
            )
            if family == "7b":
                first = read(self.for_family("3b").frozen)
                common = lambda value: {
                    key: item
                    for key, item in value["settings"].items()
                    if key not in {"models", "qwen_checkpoint"}
                }
                if first["case_ids"] != frozen["case_ids"] or common(first) != common(
                    frozen
                ):
                    raise ValueError(
                        "Both model families must freeze the same cases and workflow settings"
                    )
            self._checked(family, "test", require_complete=False)
            print(
                f"{family}: froze {len(frozen['case_ids'])} test cases; no cases executed."
            )

    def holdout(self, family):
        study = self.for_family(family)
        with writer_lock(self.output / ".study.lock") as lock:
            _, done, ids = self._checked(family, "test", require_complete=False)
            if len(done) == len(ids) * len(FIVE_PASS_ARMS):
                print(f"{family}: existing holdout is complete.")
                return
            frozen_hash = digest(study.frozen)
            provenance = {"freeze_sha256": frozen_hash, "protocol": study.protocol()}
            if read(study.output / "frozen-provenance.json") != provenance:
                raise ValueError(f"{family}: frozen environment changed")
            study.check_endpoint_settings()
            study.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "src.workflow.prepare",
                    "--split",
                    "test",
                    "--data",
                    study.cases.parent,
                    "--frozen",
                    study.frozen,
                ],
                lock=lock,
            )
            review = self._review_path(study, "test", ids)
            if (
                digest(study.frozen) != frozen_hash
                or study.protocol() != provenance["protocol"]
            ):
                raise ValueError("Freeze or runtime changed during preparation")
            self._run(study, family, "test", review, lock)
            print(
                f"{family}: {len(self._checked(family, 'test')[1])} holdout outcomes recorded."
            )

    def evidence(self):
        output = self.output / "paper"
        manifest = {}
        tables = {}
        for family in FAMILIES:
            study = self.for_family(family)
            self._checked(family, "test")
            out = output / family
            study.cli("summarize", "--batch", study.output / "test", "--output", out)
            tables[family] = {}
            for name in ("funnel", "paired", "retries", "reasons"):
                with (out / f"{name}.csv").open(newline="", encoding="utf-8") as file:
                    tables[family][name] = list(csv.DictReader(file))
            artifacts = [study.frozen, study.output / "frozen-provenance.json"]
            artifacts.append(study.output / "review" / "test.json")
            artifacts.extend(
                study.output / "test" / file for file in ("batch.json", "runs.jsonl")
            )
            artifacts.extend(
                out / f"{name}.csv"
                for name in ("funnel", "paired", "retries", "reasons")
            )
            for file in sorted((study.output / "test").glob("*/*/*")):
                if file.is_file() and file.name in {
                    "candidates.json",
                    "passing.patch",
                    "diagnostic.txt",
                }:
                    artifacts.append(file)
            manifest[family] = {
                str(file.relative_to(self.output)): digest(file) for file in artifacts
            }
        bind(output / "artifact-index.json", manifest)
        return tables
