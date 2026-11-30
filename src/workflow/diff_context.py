"""Normalize patch context against the staged original without changing proposed edits."""

import re
from pathlib import Path

from unidiff import PatchSet

from .cases import allowed_path

HUNK = re.compile(
    r"@@ -([0-9]{1,9})(?:,([0-9]{1,9}))? \+([0-9]{1,9})(?:,([0-9]{1,9}))? @@(?: .*)?"
)
INDEX = re.compile(r"index [0-9a-f]+\.\.[0-9a-f]+(?: [0-7]{6})?")
NO_NEWLINE = r"\ No newline at end of file"
MAX_SOURCE_BYTES = 4 * 1024 * 1024


def _file_path(header: str, prefix: str) -> str:
    return header[4:].split("\t", 1)[0].removeprefix(prefix)


def source_lines(root: Path, path: str) -> list[str] | None:
    if not allowed_path(path):
        return None
    try:
        root = root.resolve()
        file = root / path
        if not file.is_file() or file.resolve() != root / path:
            return None
        with file.open("rb") as stream:
            data = stream.read(MAX_SOURCE_BYTES + 1)
        if len(data) > MAX_SOURCE_BYTES or b"\0" in data:
            return None
        source = data.decode("utf-8")
    except (OSError, UnicodeError):
        return None
    if "\r" in source.replace("\r\n", "") or 0 < source.count("\r\n") < source.count(
        "\n"
    ):
        return None
    return source.replace("\r\n", "\n").removesuffix("\n").split("\n") if source else []


def _restore_hunk(
    lines: list[str],
    syntax: list[str],
    cursor: int,
    source: list[str],
    start: int,
    old_left: int,
    new_left: int,
) -> int | None:
    offset = start - 1 if old_left else start
    if offset < 0 or offset + old_left > len(source):
        return None
    while old_left or new_left:
        if cursor >= len(lines):
            return None
        line = syntax[cursor]
        marker, text = line[:1], line[1:]
        if marker == "+":
            new_left -= 1
        else:
            if old_left <= 0:
                return None
            expected = source[offset]
            if not (marker in {"-", " "} and text == expected):
                if marker in {"-", "+", "\\"} or line != expected:
                    return None
                lines[cursor] = " " + lines[cursor]
                marker = " "
            offset += 1
            old_left -= 1
            if marker == " ":
                new_left -= 1
        if new_left < 0:
            return None
        cursor += 1
        if cursor < len(lines) and syntax[cursor] == NO_NEWLINE:
            cursor += 1
    return cursor


def _recount_hunk(
    syntax: list[str], cursor: int, source: list[str], old_start: int
) -> tuple[int, int, int] | None:
    old_lines = []
    new_count = 0
    data_line = False
    while cursor < len(syntax):
        line = syntax[cursor]
        if line.startswith("diff --git ") or HUNK.fullmatch(line):
            break
        # Without a git file header, this could be either an edit pair or another file.
        if (
            line.startswith("--- ")
            and cursor + 1 < len(syntax)
            and syntax[cursor + 1].startswith("+++ ")
        ):
            return None
        if line == NO_NEWLINE and data_line:
            data_line = False
        elif line[:1] in {" ", "-", "+"}:
            if line[0] != "+":
                old_lines.append(line[1:])
            if line[0] != "-":
                new_count += 1
            data_line = True
        else:
            return None
        cursor += 1

    offset = old_start - 1
    if (
        not old_lines
        or offset < 0
        or source[offset : offset + len(old_lines)] != old_lines
    ):
        return None
    return cursor, len(old_lines), new_count


def _normalize_hunks(patch: str, original: Path, *, recount: bool) -> str | None:
    root = original.resolve()
    lines = patch.split("\n")
    if lines[-1] == "":
        lines.pop()
    syntax = [line.removesuffix("\r") for line in lines]
    cursor = 0
    seen = set()
    while cursor < len(lines):
        git_header = None
        if syntax[cursor].startswith("diff --git "):
            git_header = syntax[cursor]
            cursor += 1
            if cursor < len(lines) and INDEX.fullmatch(syntax[cursor]):
                cursor += 1
        if (
            cursor + 2 >= len(lines)
            or not syntax[cursor].startswith("--- ")
            or not syntax[cursor + 1].startswith("+++ ")
        ):
            return None
        path = _file_path(syntax[cursor], "a/")
        if (
            path != _file_path(syntax[cursor + 1], "b/")
            or not path.endswith(".java")
            or not allowed_path(path)
            or path in seen
            or (
                git_header is not None and git_header != f"diff --git a/{path} b/{path}"
            )
        ):
            return None
        source = source_lines(root, path)
        if source is None:
            return None
        seen.add(path)
        cursor += 2
        if not HUNK.fullmatch(syntax[cursor]):
            return None
        delta, old_end = 0, 0
        while cursor < len(lines) and (header := HUNK.fullmatch(syntax[cursor])):
            old_start, old_length, new_start, new_length = header.groups()
            old_count, new_count = int(old_length or 1), int(new_length or 1)
            if recount:
                counted = _recount_hunk(syntax, cursor + 1, source, int(old_start))
                if counted is None:
                    return None
                end, actual_old, actual_new = counted
                old_offset = int(old_start) - 1
                new_offset = int(new_start) - bool(actual_new)
                if old_offset < old_end or new_offset != old_offset + delta:
                    return None
                old_end = old_offset + actual_old
                delta += actual_new - actual_old
                if (old_count, new_count) != (actual_old, actual_new):
                    tail = lines[cursor][
                        header.end(4 if new_length is not None else 3) :
                    ]
                    lines[cursor] = (
                        f"@@ -{old_start},{actual_old} +{new_start},{actual_new}{tail}"
                    )
                cursor = end
                continue
            if (new_count and int(new_start) == 0) or not (old_count or new_count):
                return None
            restored = _restore_hunk(
                lines, syntax, cursor + 1, source, int(old_start), old_count, new_count
            )
            if restored is None:
                return None
            cursor = restored
    return "\n".join(lines) + ("\n" if patch.endswith("\n") else "")


def restore_context_prefixes(patch: str, original: Path) -> str | None:
    return _normalize_hunks(patch, original, recount=False)


def recount_hunks(patch: str, original: Path) -> str | None:
    return _normalize_hunks(patch, original, recount=True)


def match_old_whitespace(patch: str, original: Path, parsed: PatchSet) -> str:
    """Restore old-side horizontal whitespace at a unique source match."""
    lines = patch.split("\n")
    for file in parsed:
        path = file.path
        if not path.endswith(".java") or file.source_file.removeprefix(
            "a/"
        ) != file.target_file.removeprefix("b/"):
            return patch
        source = source_lines(original, path)
        if source is None:
            return patch
        # Bound each search by newlines so a hunk can only match whole source lines.
        exact = "\n" + "\n".join(source) + "\n"
        stripped = "\n" + "\n".join(line.strip(" \t") for line in source) + "\n"
        for hunk in file:
            old = [line for line in hunk if line.is_context or line.is_removed]
            if not old:
                continue
            supplied = [
                line.value.removesuffix("\n").removesuffix("\r") for line in old
            ]
            if "\n" + "\n".join(supplied) + "\n" in exact:
                continue
            insensitive = [line.strip(" \t") for line in supplied]
            needle = "\n" + "\n".join(insensitive) + "\n"
            match = stripped.find(needle)
            if (
                not any(insensitive)
                or match < 0
                or stripped.find(needle, match + 1) >= 0
            ):
                return patch
            start = stripped.count("\n", 0, match)
            for line, raw, expected in zip(
                old, supplied, source[start : start + len(old)], strict=True
            ):
                if raw == expected:
                    continue
                if line.diff_line_no is None:
                    return patch
                index = line.diff_line_no - 1
                if not lines[index].startswith(line.line_type):
                    return patch
                ending = "\r" if lines[index].endswith("\r") else ""
                lines[index] = line.line_type + expected + ending
    return "\n".join(lines)
