"""Maven execution and evidence gates independent of model output."""

import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

from defusedxml.ElementTree import parse
from defusedxml.common import DefusedXmlException
from unidiff import PatchSet
from unidiff.errors import UnidiffParseError
from xml.etree.ElementTree import ParseError

from .assertions import REVIEW, WEAKENED, is_test_source, review_assertions
from .cases import Case, allowed_path
from .diff_context import (
    NO_NEWLINE,
    match_old_whitespace,
    recount_hunks,
    restore_context_prefixes,
    source_lines,
)
from .progress import progress

NONDEX = "edu.illinois:nondex-maven-plugin:2.1.1:nondex"
IMAGE = "maven:3.9.11-eclipse-temurin-17"
STUDY_IMAGES = {
    java: f"maven:3.8.8-eclipse-temurin-{java}" for java in ("8", "11", "17")
}
MAVEN_COMPATIBILITY_POLICY = "java17_maven388_archived_nondex217_v1"
CANDIDATE_FORMAT_POLICY = "source_whitespace_v5"
REPRODUCTION_POLICY = "stop_after_pass_and_failure_v1"
FIVE_PASS_PROTOCOL = "five-pass"
POST_PATCH_TRIALS = 5
MAX_PATCH_CHARS = 120_000
PATCH_PREFIXES = ("diff --git ", "--- ")
FENCED_PATCH = re.compile(
    r"(?:[ \t]*\r?\n)*```(?:diff)?[ \t]*\r?\n"
    r"(?P<body>[\s\S]*?\n)```[ \t]*(?:\r?\n[ \t]*)*"
)
GNU_DIFF_PREAMBLE = re.compile(
    r"diff -ruN [^\r\n]+ [^\r\n]+\r?\n"
    r"(?=--- [^\r\n]+\r?\n\+\+\+ [^\r\n]+(?:\r?\n|\Z))"
)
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

    def nondex_goal(self, case: Case) -> str:
        if case.java_version == "17":
            plugin = self.cache / "edu/illinois/nondex-maven-plugin/2.1.7"
            if all(
                (plugin / f"nondex-maven-plugin-2.1.7.{suffix}").is_file()
                for suffix in ("jar", "pom")
            ):
                return "edu.illinois:nondex-maven-plugin:2.1.7:nondex"
        return NONDEX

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
                        self.nondex_goal(case),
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
    saw_clean_pass = False
    first_failure = None
    for phase, repeat in (
        ("control", budget.control_trials),
        ("trigger", budget.trigger_trials),
    ):
        for index in range(1, repeat + 1):
            progress(
                case.case_id, "Maven original %s trial %d/%d", phase, index, repeat
            )
            trial = runner.trial(original, case, recipe, phase)
            if trial.error:
                return Baseline("inconclusive", trial.error, trial.diagnostic)
            outcomes = trial.target(case.test_name)
            if not outcomes or any(kind == "skipped" for kind, _ in outcomes):
                return Baseline("inconclusive", "target_missing_or_skipped")
            failure = next(
                (detail for kind, detail in outcomes if kind != "pass"), None
            )
            if failure is None:
                saw_clean_pass = True
            elif first_failure is None:
                first_failure = failure
            if saw_clean_pass and first_failure is not None:
                progress(
                    case.case_id,
                    "Observed both outcomes; skipping remaining original target trials",
                )
                progress(case.case_id, "Maven original regression suite")
                suite = runner.trial(original, case, recipe, "control", suite=True)
                if suite.error:
                    return Baseline(
                        "reproduced",
                        "regression_baseline_" + suite.error,
                        first_failure,
                    )
                return Baseline("reproduced", failure=first_failure, suite=suite)
    if first_failure is None:
        return Baseline("not_reproduced", "no_target_failure")
    return Baseline("inconclusive", "no_original_pass")


@dataclass(frozen=True)
class Verdict:
    validated: bool | None
    reason: str = ""
    diagnostic: str = ""
    retryable: bool = False
    applied_patch: str | None = None
    maven_passed: bool = False
    validation_stage: str | None = None
    target_trials: tuple[str, ...] = ()


def _git_apply(root: Path, content: str, *args: str):
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, LC_ALL="C")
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


def _parse_patch(patch: str) -> PatchSet:
    normalized = patch.replace("\r\n", "\n")
    parsed = PatchSet(normalized)
    lines = normalized.split("\n")
    for file in parsed:
        for hunk in file:
            end = max((line.diff_line_no or 0 for line in hunk), default=0)
            if not end:
                continue
            if lines[end : end + 1] == [NO_NEWLINE]:
                end += 1
            extra = lines[end : end + 1]
            if not extra or extra[0][:1] not in {" ", "+", "-"}:
                continue
            if (
                extra[0].startswith("--- ")
                and len(lines) > end + 2
                and lines[end + 1].startswith("+++ ")
                and lines[end + 2].startswith("@@ ")
            ):
                continue
            # unidiff can leave extra marked lines outside a too-short hunk.
            raise UnidiffParseError(f"Marked line outside hunk at diff line {end + 1}")
    return parsed


def normalize_candidate(
    raw: str, original: Path | None = None
) -> tuple[str, list[str]]:
    """Unwrap known packaging and normalize source-proven hunk details."""
    if len(raw) > MAX_PATCH_CHARS:
        return raw, []
    body, changes = raw, []
    fence = FENCED_PATCH.fullmatch(raw)
    if fence and not re.search(r"^```", fence["body"], re.MULTILINE):
        body = fence["body"]
        changes.append("markdown_fence")
    preamble = GNU_DIFF_PREAMBLE.match(body)
    if preamble:
        body = body[preamble.end() :]
        changes.append("gnu_diff_preamble")
    if not body.startswith(PATCH_PREFIXES):
        return raw, []
    if original is None and body.endswith("\n"):
        return body, changes
    try:
        parsed = _parse_patch(body)
    except UnidiffParseError as exc:
        if original is None:
            return body, changes
        repairs = [(recount_hunks, "hunk_recount")]
        if str(exc).startswith("Hunk diff line expected:"):
            repairs.insert(0, (restore_context_prefixes, "missing_context_prefix"))
        for repair, kind in repairs:
            repaired = repair(body, original)
            if repaired is None or repaired == body or len(repaired) > MAX_PATCH_CHARS:
                continue
            try:
                parsed = _parse_patch(repaired)
            except UnidiffParseError:
                continue
            body = repaired
            changes.append(kind)
            break
        else:
            return body, changes
    if (
        not body.endswith("\n")
        and len(body) < MAX_PATCH_CHARS
        and parsed
        and parsed[-1]
    ):
        last_line = body.count("\n") + 1
        if body.rsplit("\n", 1)[-1].removesuffix("\r") == NO_NEWLINE:
            last_line -= 1
        # A parsed final hunk line (or its explicit EOF marker) is not stray prose.
        if any(line.diff_line_no == last_line for line in parsed[-1][-1]):
            body += "\n"
            changes.append("terminal_newline")
    if original is not None:
        matched = match_old_whitespace(body, original, parsed)
        if matched != body and len(matched) <= MAX_PATCH_CHARS:
            return matched, [*changes, "source_whitespace"]
    return body, changes


def screen(original: Path, patch: str) -> Verdict:
    if len(patch) > MAX_PATCH_CHARS or not patch.startswith(PATCH_PREFIXES):
        return Verdict(
            False,
            "malformed_diff",
            "Expected one complete unified diff starting with 'diff --git ' or '--- '",
            True,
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
        parsed = _parse_patch(patch)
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


def _apply_diagnostic(original: Path, patch: str, stderr: bytes) -> str:
    diagnostic = stderr[-1200:].decode("utf-8", errors="replace")
    failed = re.search(
        r"^error: patch failed: (.+):([0-9]+)$", diagnostic, re.MULTILINE
    )
    if not failed:
        return diagnostic
    path, start = failed[1], int(failed[2])
    for file in _parse_patch(patch):
        if file.path != path:
            continue
        source = source_lines(original, path)
        if source is None:
            break
        for hunk in file:
            if hunk.source_start != start:
                continue
            for line in hunk:
                number = line.source_line_no
                if number is None or not (line.is_context or line.is_removed):
                    continue
                actual = source[number - 1] if 0 < number <= len(source) else None
                supplied = line.value.removesuffix("\n")
                if supplied != actual:
                    expected = (
                        repr(actual[:140]) if actual is not None else "end of file"
                    )
                    return (
                        f"Old-side mismatch at {path}:{number} (declared position).\n"
                        f"Staged source: {expected}\nPatch old line: {supplied[:140]!r}\n"
                        + diagnostic
                    )
    return diagnostic


def _validate_five_pass(runner, dest, case, recipe, patch):
    results = []
    for index in range(POST_PATCH_TRIALS):
        progress(
            case.case_id,
            "Maven patched trigger trial %d/%d",
            index + 1,
            POST_PATCH_TRIALS,
        )
        trial = runner.trial(dest, case, recipe, "trigger")
        status, reason, diagnostic, retryable = True, "", "", False
        if trial.error:
            status = False if trial.error == "compile_failure" else None
            reason, diagnostic, retryable = (
                trial.error,
                trial.diagnostic,
                status is False,
            )
        else:
            outcomes = trial.target(case.test_name)
            if not outcomes or any(kind == "skipped" for kind, _ in outcomes):
                status, reason, diagnostic, retryable = (
                    False,
                    "policy_rejection",
                    "Target disappeared or was skipped",
                    True,
                )
            elif any(kind != "pass" for kind, _ in outcomes):
                status, reason, diagnostic, retryable = (
                    False,
                    "target_still_fails",
                    next(detail for kind, detail in outcomes if kind != "pass"),
                    True,
                )
            elif any(
                kind in {"error", "failure"}
                for entries in trial.tests.values()
                for kind, _ in entries
            ):
                status, reason, diagnostic, retryable = (
                    False,
                    "other_test_failed",
                    "Another reported test failed",
                    True,
                )
        results.append("pass" if status is True else reason)
        if status is not True:
            return Verdict(
                status,
                reason,
                diagnostic,
                retryable,
                validation_stage="maven",
                target_trials=tuple(results),
            )
    return Verdict(
        True,
        applied_patch=patch,
        maven_passed=True,
        validation_stage="maven",
        target_trials=tuple(results),
    )


def validate(
    runner, original, case, recipe, budget, baseline, patch, *, five_pass=False
) -> Verdict:
    progress(case.case_id, "Screening unified diff")
    screened = screen(original, patch)
    if not screened.validated:
        return replace(screened, validation_stage="screen")
    with tempfile.TemporaryDirectory(prefix="reproflake-candidate-") as root:
        dest = Path(root) / "original-copy"
        shutil.copytree(original, dest)
        patch = _match_source_line_endings(dest, patch)
        progress(case.case_id, "Applying patch to an isolated copy")
        checked = _git_apply(dest, patch, "--check")
        if checked.returncode:
            diagnostic = _apply_diagnostic(dest, patch, checked.stderr)
            return Verdict(
                False, "diff_not_applicable", diagnostic, True, validation_stage="apply"
            )
        applied = _git_apply(dest, patch)
        if applied.returncode:
            diagnostic = _apply_diagnostic(dest, patch, applied.stderr)
            return Verdict(
                False, "diff_not_applicable", diagnostic, True, validation_stage="apply"
            )
        if five_pass:
            return _validate_five_pass(runner, dest, case, recipe, patch)
        paths = [
            file.path
            for file in PatchSet(patch.replace("\r\n", "\n"))
            if is_test_source(file.path)
        ]
        progress(case.case_id, "Checking assertion preservation")
        review = review_assertions(original, dest, paths)
        if review.reason == WEAKENED:
            return Verdict(
                False, WEAKENED, review.diagnostic, True, validation_stage="assertions"
            )
        for phase, repeat in (
            ("trigger", budget.trigger_trials),
            ("control", budget.control_trials),
        ):
            for index in range(1, repeat + 1):
                progress(
                    case.case_id, "Maven patched %s trial %d/%d", phase, index, repeat
                )
                trial = runner.trial(dest, case, recipe, phase)
                if trial.error == "compile_failure":
                    return Verdict(
                        False,
                        trial.error,
                        trial.diagnostic,
                        True,
                        validation_stage="maven",
                    )
                if trial.error:
                    return Verdict(
                        None, trial.error, trial.diagnostic, validation_stage="maven"
                    )
                outcomes = trial.target(case.test_name)
                if not outcomes or any(kind == "skipped" for kind, _ in outcomes):
                    return Verdict(
                        False,
                        "policy_rejection",
                        "Target disappeared or was skipped",
                        True,
                        validation_stage="maven",
                    )
                failed = [detail for kind, detail in outcomes if kind != "pass"]
                if failed:
                    return Verdict(
                        False,
                        "target_still_fails",
                        f"{case.test_name} ({phase}): {failed[0]}",
                        True,
                        validation_stage="maven",
                    )
                if any(
                    kind in {"failure", "error"}
                    for results in trial.tests.values()
                    for kind, _ in results
                ):
                    return Verdict(
                        False,
                        "regression",
                        f"Other tests failed during {phase}",
                        True,
                        validation_stage="maven",
                    )
        progress(case.case_id, "Maven patched regression suite")
        suite = runner.trial(dest, case, recipe, "control", suite=True)
        if suite.error:
            return Verdict(
                None, suite.error, suite.diagnostic, validation_stage="maven"
            )
        if _regressed(baseline.suite, suite):
            return Verdict(
                False,
                "regression",
                "Regression suite results or discovery changed",
                True,
                validation_stage="maven",
            )
        if review.reason == REVIEW:
            return Verdict(
                None,
                REVIEW,
                review.diagnostic,
                applied_patch=patch,
                maven_passed=True,
                validation_stage="maven",
            )
        return Verdict(
            True, applied_patch=patch, maven_passed=True, validation_stage="maven"
        )
