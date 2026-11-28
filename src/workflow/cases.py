"""Prepare only original source and bounded, original-only prompt context."""

import csv
import re
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from src.training.prepare import OriginalSnapshot, safe_relative

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.=-]{0,299}")
TEST = re.compile(r"[\w$.]+#[\w$]+", re.ASCII)
HIDDEN = {
    ".git",
    ".github",
    ".mvn",
    ".nondex",
    "target",
    "fixed",
    "fixed.patch",
    ".env",
}
SYSTEM = (
    "Repair the reported flaky Java test while preserving its intended assertions. "
    "Return only a unified diff with file headers and all hunks. "
    "Do not include Markdown fences or an explanation."
)


@dataclass(frozen=True)
class Case:
    case_id: str
    project: str
    split: str
    archive_id: str
    module: str
    test_name: str
    category: str = ""
    java_version: str = ""
    nondex_seed: str = ""
    polluter: str = ""

    def __post_init__(self):
        if not ID.fullmatch(self.case_id) or not ID.fullmatch(self.archive_id):
            raise ValueError("Unsafe case or archive identifier")
        if (
            not safe_relative(self.module)
            or self.module.startswith("-")
            or not TEST.fullmatch(self.test_name)
        ):
            raise ValueError("Invalid Maven module or test identifier")
        if self.split not in {"fixture", "train", "validation", "test"}:
            raise ValueError("Invalid case split")
        for value in (self.java_version, self.nondex_seed):
            if value and not re.fullmatch(r"[0-9]{1,18}", value):
                raise ValueError("Expected numeric Java version and NonDex seed")

    @classmethod
    def from_row(cls, row):
        keys = (
            "case_id",
            "project",
            "split",
            "archive_id",
            "module",
            "test_name",
            "category",
            "java_version",
            "nondex_seed",
            "polluter",
        )
        values = {key: (row.get(key) or "").strip() for key in keys}
        values["module"] = values["module"] or "."
        # Parameterized names are matched by exact class and base method in Surefire.
        values["test_name"] = re.sub(r"\[[^\r\n]*\]$", "", values["test_name"])
        return cls(**values)


def load_cases(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    result = []
    seen = set()
    splits = {}
    for row in rows:
        case_id, project, split = (
            (row.get(key) or "").strip() for key in ("case_id", "project", "split")
        )
        if not ID.fullmatch(case_id) or not project or case_id in seen:
            raise ValueError("Missing or repeated case/project identity")
        if splits.setdefault(project, split) != split:
            raise ValueError("Case manifest is not project-disjoint")
        seen.add(case_id)
        result.append(row)
    return result


def allowed_path(name: str) -> bool:
    parts = PurePosixPath(name).parts
    return (
        safe_relative(name)
        and bool(parts)
        and not HIDDEN.intersection(part.lower() for part in parts)
        and not any(part.lower().startswith(".env.") for part in parts)
        and parts[-1].lower() not in {"mvnw", "mvnw.cmd"}
    )


def _extract(archive: ZipFile, prefix: str, dest: Path, *, dependencies=False):
    dest.mkdir()
    for entry in archive.infolist():
        if not entry.filename.startswith(prefix) or entry.is_dir():
            continue
        path = entry.filename[len(prefix) :]
        if not allowed_path(path):
            continue
        if dependencies and path.endswith((".lastUpdated", "_remote.repositories")):
            # Maven offline should resolve staged dependencies regardless of mirror ID.
            continue
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if mode not in {0, stat.S_IFREG}:
            raise ValueError("Non-regular archive member in staged inputs")
        output = dest / path
        output.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(entry) as source, output.open("xb") as target:
            shutil.copyfileobj(source, target)


def stage_archive(zip_path: Path, case: Case, work: Path) -> tuple[Path, Path, dict]:
    with ZipFile(zip_path) as archive:
        original, cache = work / "original", work / "m2"
        _extract(archive, f"{case.archive_id}/Flaky/", original)
        _extract(
            archive,
            f"{case.archive_id}/Flakym2/.m2/repository/",
            cache,
            dependencies=True,
        )
        if not (original / case.module / "pom.xml").is_file():
            raise ValueError("Original Maven module has no POM")
        snapshot = OriginalSnapshot(archive, case.archive_id)
        context = snapshot.context(
            {
                "test_name": case.test_name,
                "module": case.module,
                "java_version": case.java_version,
                "nondex_seed": case.nondex_seed,
                "polluter": case.polluter,
            }
        )
        context["files"] = [
            item for item in context["files"] if allowed_path(item["path"])
        ]
    return original, cache, context


def prompt_messages(context: dict, diagnostic: str = "") -> list[dict[str, str]]:
    environment = "\n".join(
        f"{key}: {value}" for key, value in context["environment"].items()
    )
    prefix = f"Failing test: {context['test']}\nEnvironment:\n{environment}\n"
    if diagnostic:
        prefix += (
            f"\nPrior rejected proposal; replace the full diff:\n{diagnostic[:1100]}\n"
        )
    files = []
    remainder = 3750 - len(prefix)
    for item in context["files"]:
        header = f"\nFile: {item['path']} ({item['kind']})\n"
        if remainder < len(header) + 60:
            break
        content = item["text"]
        limit = min(remainder - len(header), 2800)
        if len(content) > limit:
            lines = content.splitlines(keepends=True)
            method = item.get("method")
            anchor = next(
                (
                    index
                    for index, line in enumerate(lines)
                    if method and re.search(rf"\b{re.escape(method)}\s*\(", line)
                ),
                0,
            )
            start = max(0, anchor - 9)
            content = ("[excerpt]\n" + "".join(lines[start:]))[:limit]
        files.append(header + content)
        remainder -= len(files[-1])
    user = prefix + "".join(files)
    for special in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
        user = user.replace(special, "&lt;" + special[1:])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
