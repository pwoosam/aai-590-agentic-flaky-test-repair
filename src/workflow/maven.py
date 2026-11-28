"""Maven execution and evidence gates independent of model output."""

import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from defusedxml.ElementTree import parse
from defusedxml.common import DefusedXmlException
from unidiff import PatchSet
from unidiff.errors import UnidiffParseError
from xml.etree.ElementTree import ParseError

from .assertions import REVIEW, WEAKENED, is_test_source, review_assertions
from .cases import Case, allowed_path

NONDEX = "edu.illinois:nondex-maven-plugin:2.1.1:nondex"
IMAGE = "maven:3.9.11-eclipse-temurin-17"
DISABLE = re.compile(
    r"@\s*(?:\w+\.)*(?:Ignore|Disabled|TestFactory|TestTemplate)\b|\benabled\s*=\s*false\b"
)


@dataclass(frozen=True)
class Budget:
    attempts: int = 3
    trigger_trials: int = 1
    control_trials: int = 1
    timeout: int = 50

    def __post_init__(self):
        if not (
            1 <= self.attempts <= 3
            and 1 <= self.trigger_trials <= 10
            and 1 <= self.control_trials <= 10
            and 1 <= self.timeout <= 600
        ):
            raise ValueError("Invalid run budget")


@dataclass
class Trial:
    tests: dict[tuple[str, str], list[tuple[str, str]]] = field(default_factory=dict)
    error: str = ""
    diagnostic: str = ""

    def target(self, selector):
        cls, method = selector.split("#")
        return [
            outcome
            for (name, reported), outcomes in self.tests.items()
            if name == cls and re.split(r"[\[(]", reported, maxsplit=1)[0] == method
            for outcome in outcomes
        ]


def read_reports(directory: Path, *, nondex=False) -> dict:
    tests = {}
    pattern = ".nondex/*/TEST-*.xml" if nondex else "**/target/*-reports/TEST-*.xml"
    for path in sorted(directory.glob(pattern)):
        if not nondex and path.parent.name not in {
            "surefire-reports",
            "failsafe-reports",
        }:
            continue
        if path.resolve() != path or not path.is_file():
            raise ValueError("Non-regular Maven report")
        if path.stat().st_size > 16_000_000:
            raise ValueError("Oversized Maven report")
        for node in parse(path).iter("testcase"):
            details = ("pass", "")
            for kind in ("failure", "error", "skipped"):
                item = node.find(kind)
                if item is not None:
                    details = (
                        kind,
                        " ".join(
                            part
                            for part in (item.get("type"), item.get("message"))
                            if part
                        )[:500],
                    )
                    break
            tests.setdefault(
                (node.attrib["classname"], node.attrib["name"]), []
            ).append(details)
    return tests


@dataclass(frozen=True)
class Maven:
    cache: Path
    image: str
    timeout: int
    regression_scope: str = "module"

    def trial(self, source: Path, case: Case, recipe: str, phase: str, *, suite=False):
        with tempfile.TemporaryDirectory(prefix="reproflake-maven-") as root:
            dest = Path(root) / "source"
            shutil.copytree(source, dest)
            name = f"reproflake-{uuid4().hex[:16]}"
            argv = [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--name",
                name,
                "--network=none",
                "--memory=3g",
                "--cpus=2",
                "--pids-limit=384",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "-v",
                f"{dest.resolve()}:/app",
                "-v",
                f"{self.cache.resolve()}:/m2:ro",
                "-w",
                "/app",
                self.image,
                "mvn",
                "-B",
                "-ntp",
                "-o",
                "-Dstyle.color=never",
                "-Dmaven.repo.local=/m2",
                "-Dsurefire.failIfNoSpecifiedTests=false",
            ]
            if case.module != ".":
                if phase == "trigger" and recipe == "nondex":
                    argv.extend(("-f", f"{case.module}/pom.xml"))
                else:
                    argv.extend(("-pl", case.module, "-am"))
            if not suite or self.regression_scope == "test-class":
                selector = case.test_name.split("#")[0] if suite else case.test_name
                argv.append(f"-Dtest={selector}")
            if phase == "trigger" and recipe == "nondex":
                argv.append(f"-DnondexSeed={case.nondex_seed}")
                argv.extend(
                    (
                        "-DnondexRuns=1",
                        "-DnondexRunsWithoutShuffling=0",
                        "test-compile",
                        NONDEX,
                    )
                )
            else:
                if recipe == "fixture":
                    argv.append(
                        f"-Dreproflake.fixture.trigger={'true' if phase == 'trigger' else 'false'}"
                    )
                argv.append("test")
            try:
                with tempfile.TemporaryFile() as logs:
                    completed = subprocess.run(
                        argv,
                        stdout=logs,
                        stderr=subprocess.STDOUT,
                        timeout=self.timeout,
                    )
                    logs.seek(max(0, logs.tell() - 24_000))
                    text = logs.read().decode("utf-8", errors="replace")
            except subprocess.TimeoutExpired:
                try:
                    subprocess.run(
                        ["docker", "rm", "-f", name], capture_output=True, timeout=15
                    )
                except (OSError, subprocess.TimeoutExpired):
                    return Trial(error="container_cleanup_failed")
                return Trial(
                    error="maven_timeout",
                    diagnostic=f"Maven {phase} exceeded its limit",
                )
            except OSError as exc:
                return Trial(error="maven_unavailable", diagnostic=str(exc))
            if completed.returncode in (125, 126, 127):
                return Trial(error="container_error", diagnostic=text[-1200:])
            if "COMPILATION ERROR" in text:
                details = "\n".join(
                    line for line in text.splitlines() if "[ERROR]" in line
                )
                return Trial(error="compile_failure", diagnostic=details[-1400:])
            try:
                area = dest.resolve() / case.module
                if area.resolve() != area:
                    return Trial(error="invalid_test_reports")
                tests = read_reports(
                    area, nondex=phase == "trigger" and recipe == "nondex"
                )
            except (OSError, KeyError, ValueError, ParseError, DefusedXmlException):
                return Trial(error="invalid_test_reports")
            if completed.returncode and not (
                tests
                and any(
                    kind in {"error", "failure"}
                    for group in tests.values()
                    for kind, _ in group
                )
            ):
                return Trial(error="maven_error", diagnostic=text[-1400:])
            if not tests:
                return Trial(error="no_test_reports")
            return Trial(tests)


@dataclass(frozen=True)
class Baseline:
    status: str
    reason: str = ""
    failure: str = ""
    suite: Trial | None = None


def reproduce(
    runner: Maven, original: Path, case: Case, recipe: str, budget: Budget
) -> Baseline:
    passes, failures = 0, []
    for phase, repeat in (
        ("control", budget.control_trials),
        ("trigger", budget.trigger_trials),
    ):
        for _ in range(repeat):
            trial = runner.trial(original, case, recipe, phase)
            if trial.error:
                return Baseline("inconclusive", trial.error, trial.diagnostic)
            outcomes = trial.target(case.test_name)
            if not outcomes or any(kind == "skipped" for kind, _ in outcomes):
                return Baseline("inconclusive", "target_missing_or_skipped")
            if any(kind != "pass" for kind, _ in outcomes):
                failures.extend(detail for kind, detail in outcomes if kind != "pass")
            else:
                passes += 1
    if not failures:
        return Baseline("not_reproduced", "no_target_failure")
    if not passes:
        return Baseline("inconclusive", "no_original_pass")
    suite = runner.trial(original, case, recipe, "control", suite=True)
    if suite.error:
        return Baseline("reproduced", "regression_baseline_" + suite.error, failures[0])
    return Baseline("reproduced", failure=failures[0], suite=suite)


@dataclass(frozen=True)
class Verdict:
    validated: bool | None
    reason: str = ""
    diagnostic: str = ""
    retryable: bool = False
    applied_patch: str | None = None
    maven_passed: bool = False


def _git_apply(root: Path, content: str, *args: str):
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    return subprocess.run(
        ["git", "apply", "--whitespace=nowarn", *args, "-"],
        cwd=root,
        input=content.encode("utf-8"),
        capture_output=True,
        timeout=10,
        env=env,
    )


def _match_source_line_endings(root: Path, patch: str) -> str:
    """Keep diff headers LF while matching hunk lines to each target file."""
    incoming = patch.split("\n")
    lines = patch.replace("\r\n", "\n").split("\n")
    for file in PatchSet("\n".join(lines)):
        source = (root / file.path).read_bytes()
        crlf_count = source.count(b"\r\n")
        lf_count = source.count(b"\n")
        if not crlf_count:
            continue
        mixed = crlf_count != lf_count
        for hunk in file:
            for line in hunk:
                if line.diff_line_no is None or not (
                    line.is_context or line.is_added or line.is_removed
                ):
                    continue
                index = line.diff_line_no - 1
                if (
                    index + 1 == len(lines)
                    or lines[index + 1] == r"\ No newline at end of file"
                ):
                    continue
                if mixed:
                    lines[index] = incoming[index]
                else:
                    lines[index] += "\r"
    return "\n".join(lines)


def screen(original: Path, patch: str) -> Verdict:
    if len(patch) > 120_000 or not patch.startswith(("diff --git ", "--- ")):
        return Verdict(
            False, "malformed_diff", "Expected one complete unified diff", True
        )
    if re.search(
        r"^(?:old mode |new mode |new file mode |deleted file mode |rename |copy |GIT binary patch|Binary files )",
        patch,
        re.M,
    ):
        return Verdict(
            False,
            "policy_rejection",
            "Only textual edits to existing source are accepted",
        )
    try:
        parsed = PatchSet(patch.replace("\r\n", "\n"))
    except UnidiffParseError as exc:
        return Verdict(False, "malformed_diff", str(exc), True)
    if not parsed or not all(file for file in parsed):
        return Verdict(False, "malformed_diff", "No patch hunks", True)
    seen = set()
    for file in parsed:
        path = file.path
        if (
            not allowed_path(path)
            or not path.endswith(".java")
            or not (original / path).is_file()
            or file.source_file.removeprefix("a/")
            != file.target_file.removeprefix("b/")
            or path in seen
        ):
            return Verdict(
                False,
                "policy_rejection",
                "Only edits to existing Java source are accepted",
            )
        seen.add(path)
        if not is_test_source(path):
            continue
        if any(
            DISABLE.search(line.value)
            for hunk in file
            for line in hunk
            if line.is_added
        ):
            return Verdict(
                False,
                "policy_rejection",
                "Patch disables a test or changes how it is discovered",
                True,
            )
    return Verdict(True)


def _regressed(original: Trial, updated: Trial) -> bool:
    if {key: len(rows) for key, rows in original.tests.items()} != {
        key: len(rows) for key, rows in updated.tests.items()
    }:
        return True
    for key, outcomes in updated.tests.items():
        old = Counter(item for item in original.tests[key] if item[0] != "pass")
        new = Counter(item for item in outcomes if item[0] != "pass")
        if new - old:
            return True
    return False


def validate(runner, original, case, recipe, budget, baseline, patch) -> Verdict:
    screened = screen(original, patch)
    if not screened.validated:
        return screened
    with tempfile.TemporaryDirectory(prefix="reproflake-candidate-") as root:
        dest = Path(root) / "original-copy"
        shutil.copytree(original, dest)
        patch = _match_source_line_endings(dest, patch)
        checked = _git_apply(dest, patch, "--check")
        if checked.returncode:
            diagnostic = checked.stderr[-1200:].decode("utf-8", errors="replace")
            return Verdict(False, "diff_not_applicable", diagnostic, True)
        applied = _git_apply(dest, patch)
        if applied.returncode:
            diagnostic = applied.stderr[-1200:].decode("utf-8", errors="replace")
            return Verdict(False, "diff_not_applicable", diagnostic, True)
        paths = [
            file.path
            for file in PatchSet(patch.replace("\r\n", "\n"))
            if is_test_source(file.path)
        ]
        review = review_assertions(original, dest, paths)
        if review.reason == WEAKENED:
            return Verdict(False, WEAKENED, review.diagnostic, True)
        for phase, repeat in (
            ("trigger", budget.trigger_trials),
            ("control", budget.control_trials),
        ):
            for _ in range(repeat):
                trial = runner.trial(dest, case, recipe, phase)
                if trial.error == "compile_failure":
                    return Verdict(False, trial.error, trial.diagnostic, True)
                if trial.error:
                    return Verdict(None, trial.error, trial.diagnostic)
                outcomes = trial.target(case.test_name)
                if not outcomes or any(kind == "skipped" for kind, _ in outcomes):
                    return Verdict(
                        False,
                        "policy_rejection",
                        "Target disappeared or was skipped",
                        True,
                    )
                failed = [detail for kind, detail in outcomes if kind != "pass"]
                if failed:
                    return Verdict(
                        False,
                        "target_still_fails",
                        f"{case.test_name} ({phase}): {failed[0]}",
                        True,
                    )
                if any(
                    kind in {"failure", "error"}
                    for results in trial.tests.values()
                    for kind, _ in results
                ):
                    return Verdict(
                        False, "regression", f"Other tests failed during {phase}", True
                    )
        suite = runner.trial(dest, case, recipe, "control", suite=True)
        if suite.error:
            return Verdict(None, suite.error, suite.diagnostic)
        if _regressed(baseline.suite, suite):
            return Verdict(
                False,
                "regression",
                "Regression suite results or discovery changed",
                True,
            )
        if review.reason == REVIEW:
            return Verdict(
                None, REVIEW, review.diagnostic, applied_patch=patch, maven_passed=True
            )
        return Verdict(True, applied_patch=patch, maven_passed=True)
