"""Local notebook gates for the existing ReproFlake workflow CLI."""

import fcntl
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import reproflake_data
from dotenv import dotenv_values

from .training.prepare import OriginalSnapshot
from .workflow.cases import Case, allowed_path, load_cases
from .workflow.experiment import complete_rows, fingerprint, jsonl
from .workflow.graph import ARMS, DATASET_FLAKE_EVIDENCE, recipe_for
from .workflow.maven import STUDY_IMAGES
from .workflow.prompting import REPRODUCED_TARGET_EVIDENCE, prompt_messages
from .workflow.providers import SENSITIVE_TEXT

DEFAULT_FLAGS = (
    "--attempts",
    "2",
    "--trigger-trials",
    "3",
    "--control-trials",
    "2",
    "--timeout",
    "150",
    "--regression-scope",
    "module",
)
IMAGES = STUDY_IMAGES
LICENSE_NAME = re.compile(r"^(?:copying|licen[cs]e)(?:$|[._-])", re.I)
LICENSE_TEXT = re.compile(
    r"Apache License|Permission is hereby granted|GNU (?:General|Lesser|Affero)|"
    r"Mozilla Public License|Eclipse Public License|Common Development and Distribution License|"
    r"Redistribution and use in source and binary forms|SPDX-License-Identifier:|"
    r"license\.coscl\.org\.cn/MulanPSL2",
    re.I,
)
SAFE_EVENT = re.compile(
    r"(?:gpt-6\.1-sol: ready|Qwen base and adapted model identities verified|"
    r"error: (?:coordinator_(?:model_unavailable|model_mismatch|unavailable|route)|"
    r"workflow-(?:base|adapted) preflight failed: provider_(?:http_[0-9]{3}|timeout|"
    r"invalid_or_unreachable|model_or_response_mismatch|response_too_large))|"
    r"[A-Za-z0-9_.=-]+ (?:one-shot-base|workflow-base|workflow-adapted) "
    r"[a-z_]+ (?:True|False|None) [a-z0-9_-]+)\Z"
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def bind(path, value):
    """Create an immutable receipt; an existing receipt must be identical."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Existing receipt does not match: {path}")
        return
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True)
        file.write("\n")


@contextmanager
def writer_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"A workflow writer already holds {path}") from exc
        yield file.fileno()


def check_batch(
    batch, split, rows, ids, *, settings=None, require_complete=True, arms=ARMS
):
    """Validate identities and accept only a complete-case prefix on recovery."""
    manifest_path = batch / "batch.json"
    runs_path = batch / "runs.jsonl"
    if not manifest_path.exists():
        if not require_complete and not batch.exists():
            return None, []
        raise ValueError(f"Missing batch manifest: {manifest_path}")
    manifest = read(manifest_path)
    if (
        manifest["split"] != split
        or manifest["provider_mode"] != "live"
        or manifest["arms"] != list(arms)
        or manifest["case_ids"] != ids
        or manifest["case_manifest"] != fingerprint(rows)
        or manifest["settings"]["profile"] != "benchmark"
        or (settings is not None and manifest["settings"] != settings)
    ):
        raise ValueError(f"Batch does not match the selected protocol: {batch}")
    records = jsonl(runs_path) if runs_path.exists() else []
    projects = {row["case_id"]: row["project"] for row in rows}
    for row in records:
        if (
            row["split"] != split
            or row["provider_mode"] != "live"
            or row["project_id"] != projects.get(row["case_id"])
        ):
            raise ValueError(f"Incorrect record identity in {runs_path}")
    expected_order = [(case_id, arm) for case_id in ids for arm in arms]
    actual = [(row["case_id"], row["arm"]) for row in records]
    if require_complete:
        complete_rows(records, ids, arms)
    elif len(actual) % len(arms) or actual != expected_order[: len(actual)]:
        raise ValueError(
            "Not a complete-case prefix. Preserve the batch; do not resume."
        )
    saved_artifacts = {batch / case / arm for case, arm in actual}
    if any(p not in saved_artifacts for p in batch.glob("*/*") if p.is_dir()):
        raise ValueError("Unrecorded case artifacts found; preserve the batch.")
    return manifest, records


def confirmation(path, ids, output):
    return f"RUN {len(ids)} {digest(path)} {output.resolve()}"


@dataclass(frozen=True)
class Study:
    root: Path
    export: Path
    output: Path
    expected_adapter: str
    docker_platform: str = "linux/arm64"
    pilot_case_ids: tuple[str, ...] = ()

    @property
    def cases(self):
        return self.root / "data/reproflake/workflow_cases.csv"

    @property
    def archives(self):
        return self.cases.parent / "archives"

    @property
    def frozen(self):
        return self.output / "frozen.json"

    def env(self):
        return {
            **os.environ,
            "DOCKER_DEFAULT_PLATFORM": self.docker_platform,
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def run(self, args, *, private=False, lock=None):
        # Live subprocess output is allowlisted, not merely searched for known keys.
        with subprocess.Popen(
            args,
            cwd=self.root,
            env=self.env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
            pass_fds=(lock,) if lock is not None else (),
        ) as process:
            suppressed = 0
            try:
                for line in process.stdout:
                    line = line.rstrip()
                    if not private or SAFE_EVENT.fullmatch(line):
                        print(line, flush=True)
                    else:
                        suppressed += 1
                code = process.wait()
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                raise
        if suppressed:
            print(f"{suppressed} non-allowlisted output lines withheld.", flush=True)
        if code:
            action = (
                "Check the local Copilot login and the audited Colab endpoint/"
                "bearer settings, or inspect the preserved batch identity."
                if private
                else "See the command output above."
            )
            raise RuntimeError(f"{' '.join(args[:4])} exited {code}. {action}")

    def cli(self, *args, **kwargs):
        self.run(
            [sys.executable, "-u", "-m", "src.workflow", *map(str, args)], **kwargs
        )

    def check_endpoint_settings(self):
        path = self.root / ".env"
        if path.is_symlink() or (
            path.exists() and (not path.is_file() or path.stat().st_mode & 0o077)
        ):
            raise ValueError(
                "Protect the repository .env first: chmod 600 .env (regular file)."
            )
        values = {**dotenv_values(path, interpolate=False), **os.environ}
        required = (
            "QWEN_ENDPOINT",
            "QWEN_BASE_MODEL",
            "QWEN_ADAPTED_MODEL",
            "QWEN_API_KEY",
        )
        missing = [key for key in required if not values.get(key)]
        if missing:
            raise ValueError(f"Missing provider settings: {', '.join(missing)}")
        if values.get("QWEN_ADAPTER_SHA256") != self.expected_adapter:
            raise ValueError(
                "Effective QWEN_ADAPTER_SHA256 does not match the selected export."
            )

    def check_maven_images(self):
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise ValueError("Select the native Apple Silicon Jupyter kernel.")
        if self.docker_platform not in ("linux/arm64", "linux/amd64"):
            raise ValueError("Use an explicit supported platform.")
        images = self.image_identity()
        with tempfile.TemporaryDirectory(prefix="reproflake-mount-") as work:
            source = Path(work).resolve() / "source"
            cache = source.with_name("m2")
            source.mkdir()
            cache.mkdir()
            (cache / "sentinel").touch()
            for tag in IMAGES.values():
                self.run(
                    [
                        "docker",
                        "run",
                        "--rm",
                        "--pull=never",
                        "--network=none",
                        "--cap-drop=ALL",
                        "--security-opt=no-new-privileges",
                        "--memory=3g",
                        "--cpus=2",
                        "--pids-limit=384",
                        "-v",
                        f"{source}:/app",
                        "-v",
                        f"{cache}:/m2:ro",
                        "-w",
                        "/app",
                        tag,
                        "sh",
                        "-ec",
                        "test -f /m2/sentinel; if touch /m2/denied 2>/dev/null; then exit 1; fi; "
                        "touch /app/sentinel; mvn -o -version",
                    ]
                )
                (source / "sentinel").unlink()
        bind(self.output / f"docker-readiness-{fingerprint(images)[:12]}.json", images)
        return images

    def image_identity(self):
        opts = {
            "cwd": self.root,
            "env": self.env(),
            "text": True,
            "stderr": subprocess.DEVNULL,
        }
        result = {}
        for tag in IMAGES.values():
            # Resolve the tag the same way as the isolated runner. Docker Desktop
            # can reject tag inspection even when the pinned local image runs.
            try:
                container = subprocess.check_output(
                    ["docker", "create", "--pull=never", "--network=none", tag, "true"],
                    **opts,
                ).strip()
            except subprocess.CalledProcessError as exc:
                raise ValueError(
                    f"Docker could not resolve local image {tag} for {self.docker_platform}"
                ) from exc
            try:
                image_id = subprocess.check_output(
                    [
                        "docker",
                        "container",
                        "inspect",
                        "--format",
                        "{{.Image}}",
                        container,
                    ],
                    **opts,
                ).strip()
                (image,) = json.loads(
                    subprocess.check_output(
                        ["docker", "image", "inspect", image_id],
                        **opts,
                    )
                )
            finally:
                subprocess.check_output(
                    ["docker", "container", "rm", container], **opts
                )
            actual = f'{image["Os"]}/{image["Architecture"]}'
            if actual != self.docker_platform or image["Id"] != image_id:
                raise ValueError(
                    f"{tag}: resolved image ID or platform did not match {self.docker_platform}"
                )
            result[tag] = {
                "id": image["Id"],
                "digests": image.get("RepoDigests") or [],
                "platform": actual,
            }
        return result

    def record_training_export(self):
        train = self.export / "train"
        comparison = self.export / "comparison-validation"
        config = read(train / "run_config.json")
        evaluated = read(comparison / "run_config.json")
        status = read(train / "status.json")
        selection = read(self.export / "selection.json")
        selected = read(train / "adapter_selection.json")
        likelihood = read(comparison / "validation_likelihood.json")
        inputs = self.root / "outputs/reproflake/repair_pairs/manifest.json"
        if (
            status["status"] != "target_reached"
            or selection["winner"] != "primary"
            or selection["primary"] != status
            or status["selection"] != selected
            or digest(train / "adapter/adapter_model.safetensors")
            != self.expected_adapter
            or selected["adapter_sha256"] != self.expected_adapter
            or evaluated["adapter_sha256"] != self.expected_adapter
            or likelihood["base"]["supervised_tokens"]
            != likelihood["lora"]["supervised_tokens"]
            or likelihood["base"]["supervised_tokens"] < 1
            or digest(inputs) != config["data_manifest_sha256"]
        ):
            raise ValueError(
                "Selected export, matched likelihood, or dataset provenance differs."
            )
        out = self.output / "training"
        evidence = {
            "config": config["config"],
            "status": status,
            "selection": selection,
            "likelihood": likelihood,
            "eval_history": read(train / "validation_history.json"),
            "source_hashes": {
                str(path.relative_to(self.export)): digest(path)
                for path in (
                    train / "run_config.json",
                    comparison / "run_config.json",
                    train / "metrics.jsonl",
                    train / "trainer_state.json",
                    train / "status.json",
                    self.export / "selection.json",
                    train / "validation_history.json",
                    train / "adapter_selection.json",
                    comparison / "validation_likelihood.json",
                )
            },
        }
        bind(out / "export-evidence.json", evidence)

    def rows(self):
        rows = load_cases(self.cases)
        expected = {"train": (869, 98), "validation": (64, 21), "test": (182, 21)}
        for split, (cases, projects) in expected.items():
            selected = [row for row in rows if row["split"] == split]
            if (
                len(selected) != cases
                or len({row["project"] for row in selected}) != projects
            ):
                raise ValueError(f"Unexpected ReproFlake split inventory: {split}")
        if len(rows) != sum(count for count, _ in expected.values()):
            raise ValueError("Unexpected rows outside the ReproFlake splits.")
        return rows

    def ids(self, split):
        return [row["case_id"] for row in self.rows() if row["split"] == split]

    def pilots(self):
        rows = [row for row in self.rows() if row["split"] == "validation"]
        supported = []
        for row in rows:
            try:
                case = Case.from_row(row)
            except ValueError:
                # The full batch retains the CLI's staging outcome for these rows.
                continue
            if recipe_for(case) != "unsupported":
                supported.append(case)
        if self.pilot_case_ids:
            ids = set(self.pilot_case_ids)
            selected = [case for case in supported if case.case_id in ids]
            if {case.case_id for case in selected} != ids or {
                case.java_version for case in selected
            } != set(IMAGES):
                raise ValueError(
                    "Pilot cases must use supported recipes and cover every validation Java version."
                )
            return [case.case_id for case in selected]
        picked = []
        for java in IMAGES:
            candidates = [case for case in supported if case.java_version == java]
            if len(candidates) < 2:
                raise ValueError(
                    f"Fewer than two usable validation pilots for Java {java}."
                )
            anchor = "hutoolhutoolcore8761c24getFieldNamesTest"
            ordered = sorted(candidates, key=lambda case: case.case_id != anchor)
            picked.append(ordered[0].case_id)
            picked.append(
                next(
                    (c.case_id for c in ordered[1:] if c.project != ordered[0].project),
                    ordered[1].case_id,
                )
            )
        return [row["case_id"] for row in rows if row["case_id"] in picked]

    def archive_hashes(self, ids, *, verify_publisher=False):
        selected = set(ids)
        archives = {
            row["archive_id"] for row in self.rows() if row["case_id"] in selected
        }
        catalog = (
            reproflake_data.archive_catalog(self.cases.parent / "metadata").set_index(
                "archive_id", drop=False
            )
            if verify_publisher
            else None
        )
        result = {}
        for name in sorted(archives):
            path = self.archives / f"{name}.zip"
            if catalog is None:
                result[name] = digest(path)
            else:
                item = catalog.loc[name].to_dict()
                if not item["url"].startswith("https://zenodo.org/"):
                    raise ValueError(f"Unverified archive publisher: {name}")
                result[name] = reproflake_data.verify_download(path, item)["sha256"]
        return result

    def protocol(self):
        files = [
            *sorted((self.root / "src/workflow").glob("*.py")),
            *sorted((self.root / "prompts").glob("*.toml")),
            *(
                self.root / name
                for name in (
                    "src/holdout_local.py",
                    "src/five_pass_local.py",
                    "src/training/prepare.py",
                    "reproflake_data.py",
                )
            ),
        ]
        return {
            "commit": subprocess.check_output(
                ["git", "--no-pager", "rev-parse", "HEAD"], cwd=self.root, text=True
            ).strip(),
            "files": {str(path.relative_to(self.root)): digest(path) for path in files},
            "images": self.image_identity(),
            "python": platform.python_version(),
            "host": f"{platform.system()}/{platform.machine()}",
        }

    def review_packet(self, name, ids, *, five_pass=False):
        selected = set(ids)
        entries = []
        archive_hashes = self.archive_hashes(ids, verify_publisher=True)
        for row in self.rows():
            if row["case_id"] not in selected:
                continue
            entry = {key: row[key] for key in ("case_id", "project", "archive_id")}
            try:
                case = Case.from_row(row)
            except ValueError:
                # The unchanged workflow fails before staging or asking a model.
                entry["unavailable"] = "case_metadata"
                entries.append(entry)
                continue
            try:
                with ZipFile(self.archives / f"{case.archive_id}.zip") as archive:
                    original = OriginalSnapshot(archive, case.archive_id)
                    license_paths = [
                        path
                        for path in original.files
                        if "/" not in path and LICENSE_NAME.match(path)
                    ]
                    entry["license_files"] = [
                        path
                        for path in license_paths
                        if LICENSE_TEXT.search(original.read(path))
                    ]
                    context = original.context(
                        {
                            "test_name": case.test_name,
                            "module": case.module,
                            "java_version": case.java_version,
                            "nondex_seed": case.nondex_seed,
                            "polluter": case.polluter,
                        }
                    )
                context["files"] = [
                    f for f in context["files"] if allowed_path(f["path"])
                ]
                if five_pass:
                    context["environment"]["Dataset evidence"] = DATASET_FLAKE_EVIDENCE
                else:
                    context["environment"][
                        "Fresh original result"
                    ] = REPRODUCED_TARGET_EVIDENCE
                entry["recipe"] = recipe_for(case)
                entry["related_paths"] = [f["path"] for f in context["files"]]
                messages = prompt_messages(context)
                entry["prompt_sha256"] = fingerprint(messages)
                entry["flags"] = []
                if not entry["license_files"]:
                    entry["flags"].append("license_not_verified")
                if any(SENSITIVE_TEXT.search(f["text"]) for f in context["files"]):
                    entry["flags"].append("possible_sensitive_text")
            except (OSError, KeyError, ValueError, BadZipFile) as exc:
                if five_pass:
                    entry["flags"] = [f"source_context_{type(exc).__name__}"]
                    entries.append(entry)
                    continue
                raise ValueError(
                    f"Could not review original inputs for {case.case_id}"
                ) from exc
            entries.append(entry)
        review = self.output / "review"
        review.mkdir(parents=True, mode=0o700, exist_ok=True)
        if review.stat().st_mode & 0o077:
            raise ValueError(f"Restrict local review directory permissions: {review}")
        packet = review / f"{name}.json"
        document = {
            "cases": entries,
            "archives": archive_hashes,
            "case_ids": ids,
            "case_manifest": fingerprint(self.rows()),
            "protocol": self.protocol(),
            "scope": (
                "Verified publisher bytes, original-only prompt inputs, local license and common secret checks. No locally reproduced failure is sent; retries use bounded patch feedback."
                if five_pass
                else "Verified publisher bytes, original-only prompt inputs, local license and common secret checks. Live workflow additionally sends bounded fresh original and retry diagnostics."
            ),
            **({"five_pass": True} if five_pass else {}),
        }
        if packet.exists() and read(packet) != document:
            archived = packet.with_name(f"{packet.stem}-{digest(packet)}.json")
            if not archived.is_file():
                packet.rename(archived)
            else:
                packet.unlink()
        bind(packet, document)
        if not five_pass:
            self.check_review_findings(document)
        print(
            f"Recorded local source checks for {len(ids)} cases: {packet}", flush=True
        )
        return packet

    @staticmethod
    def check_review_findings(document):
        flagged = [
            f'{case["case_id"]} ({", ".join(case["flags"])})'
            for case in document["cases"]
            if case.get("flags")
        ]
        if flagged:
            raise ValueError("Source check blocked the batch: " + "; ".join(flagged))

    def require_review(self, name, ids, *, five_pass=False):
        packet = self.output / "review" / f"{name}.json"
        if not packet.is_file():
            raise ValueError(f"Run the local source checks first: {packet}.")
        document = read(packet)
        if not five_pass:
            self.check_review_findings(document)
        if (
            bool(document.get("five_pass")) != five_pass
            or (
                five_pass
                and (
                    len(document["cases"]) != len(ids)
                    or {entry["case_id"] for entry in document["cases"]} != set(ids)
                )
            )
            or document["case_ids"] != ids
            or document["case_manifest"] != fingerprint(self.rows())
            or document["protocol"] != self.protocol()
            or document["archives"] != self.archive_hashes(ids)
        ):
            raise ValueError(f"Stale or mismatched source checks: {packet}")
        return digest(packet)

    @contextmanager
    def validation_batch(self, name, flags, *, pilot=False):
        ids = self.pilots() if pilot else self.ids("validation")
        out = self.output / name
        with writer_lock(self.output / ".study.lock") as lock:
            if not pilot:
                decision = read(self.output / "calibration.json")
                if decision.get("flags") != list(flags) or not decision.get(
                    "rationale"
                ):
                    raise ValueError(
                        "Record the validation-only calibration before the full batch."
                    )
            receipt = self.require_review(name, ids)
            bind(
                self.output / f"{name}-inputs.json",
                {"review": receipt, "flags": list(flags)},
            )
            _, done = check_batch(
                out, "validation", self.rows(), ids, require_complete=False
            )
            yield lock, ids, len(done) != len(ids) * len(ARMS)
            check_batch(out, "validation", self.rows(), ids)

    @contextmanager
    def freeze_protocol(self, flags, *, pilot_name):
        with writer_lock(self.output / ".study.lock"):
            ids = self.ids("validation")
            pilot_dir = self.output / pilot_name
            pilot, pilot_runs = check_batch(
                pilot_dir, "validation", self.rows(), self.pilots()
            )
            validation = self.output / "validation"
            manifest, _ = check_batch(
                validation, "validation", self.rows(), ids, settings=pilot["settings"]
            )
            by_id = {row["case_id"]: row for row in self.rows()}
            if not all(
                any(
                    row["attempt_count"] > 0 and row["arm"] == arm for row in pilot_runs
                )
                for arm in ARMS
            ):
                raise ValueError("Pilot did not return proposals for each arm.")
            if not all(
                any(
                    row["reproduced_status"] in {"reproduced", "not_reproduced"}
                    and by_id[row["case_id"]]["java_version"] == java
                    for row in pilot_runs
                )
                for java in IMAGES
            ):
                raise ValueError(
                    "Pilot did not establish runnable evidence for every Java image."
                )
            protocol = self.protocol()
            audit = self.output / "training/training-audit.json"
            sidecar = self.output / "frozen-provenance.json"
            receipt = {
                "protocol": protocol,
                "flags": list(flags),
                "validation_batch": digest(validation / "batch.json"),
                "validation_runs": digest(validation / "runs.jsonl"),
                "training_audit": digest(audit),
                "validation_review": self.require_review("validation", ids),
                "pilot_review": self.require_review(pilot_name, self.pilots()),
                "pilot_runs": digest(pilot_dir / "runs.jsonl"),
                "calibration": read(self.output / "calibration.json"),
                "analysis": "All-selected case-weighted paired differences; conditional reproduced rates by arm.",
            }
            if (
                receipt["calibration"].get("flags") != list(flags)
                or receipt["calibration"].get("pilot") != pilot_name
            ):
                raise ValueError("Document validation-only calibration before freeze.")
            if self.docker_platform == "linux/amd64" and not receipt["calibration"].get(
                "emulation_latency"
            ):
                raise ValueError(
                    "Document the emulated validation latency before freeze."
                )
            needs_freeze = not self.frozen.exists()
            if needs_freeze and sidecar.exists():
                raise ValueError(
                    "A prior freeze receipt exists; preserve both identities."
                )
            if not needs_freeze and read(sidecar) != {
                "frozen_sha256": digest(self.frozen),
                **receipt,
            }:
                raise ValueError(
                    "Existing freeze does not match the finalized evidence."
                )
            yield needs_freeze
            if needs_freeze:
                bind(sidecar, {"frozen_sha256": digest(self.frozen), **receipt})
            if read(self.frozen)["settings"] != manifest["settings"]:
                raise ValueError("Frozen settings disagree with validation.")

    def frozen_identity(self):
        frozen = read(self.frozen)
        sidecar = read(self.output / "frozen-provenance.json")
        if (
            sidecar["frozen_sha256"] != digest(self.frozen)
            or sidecar["protocol"] != self.protocol()
            or frozen["case_manifest"] != fingerprint(self.rows())
            or len(frozen["case_ids"]) != len(set(frozen["case_ids"]))
            or set(frozen["case_ids"]) != set(self.ids("test"))
            or frozen["population_size"] != len(self.ids("test"))
            or sidecar["validation_batch"]
            != digest(self.output / "validation/batch.json")
            or sidecar["validation_runs"]
            != digest(self.output / "validation/runs.jsonl")
            or sidecar["training_audit"]
            != digest(self.output / "training/training-audit.json")
        ):
            raise ValueError("Frozen population or execution environment changed.")
        return frozen, sidecar

    @contextmanager
    def authorized_holdout(self, ask):
        with writer_lock(self.output / ".study.lock") as lock:
            frozen, sidecar = self.frozen_identity()
            ids = frozen["case_ids"]
            out = self.output / "test"
            _, done = check_batch(
                out,
                "test",
                self.rows(),
                ids,
                settings=frozen["settings"],
                require_complete=False,
            )
            if len(done) == len(ids) * len(ARMS):
                print("Verified complete; no holdout requests were sent.")
                yield None
                return
            review = self.require_review("test", ids)
            command = confirmation(self.frozen, ids, out)
            print(
                f"To authorize this launch, type the exact line:\n{command}", flush=True
            )
            if (
                ask("Frozen holdout authorization (blank to cancel): ").strip()
                != command
            ):
                raise ValueError(
                    "Holdout not authorized; no benchmark requests were sent."
                )
            if (
                self.frozen_identity() != (frozen, sidecar)
                or confirmation(self.frozen, ids, out) != command
            ):
                raise ValueError(
                    "Frozen identity changed while awaiting authorization."
                )
            bind(
                self.output / "test-inputs.json",
                {"review": review, "authorization": command},
            )
            if done:
                import shutil

                backup = self.output / "resume" / digest(out / "runs.jsonl")
                if not backup.exists():
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(out, backup)
                    shutil.copy2(self.frozen, backup / "frozen.json")
            yield lock, sidecar["flags"]
            check_batch(out, "test", self.rows(), ids, settings=frozen["settings"])
