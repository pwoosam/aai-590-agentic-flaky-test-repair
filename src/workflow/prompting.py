"""Render the reviewable templates in the repository's prompts directory."""

import re
import tomllib
from pathlib import Path

from tree_sitter import Parser

from .assertions import JAVA

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
DIFF_PROMPT_POLICY = "source_mismatch_feedback_v4"
USER_PROMPT_CHAR_LIMIT = 7_500
RELATED_FILE_CHAR_LIMIT = 2_800
CHAT_MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")


def _read_templates(filename: str) -> dict:
    with (PROMPTS / filename).open("rb") as file:
        return tomllib.load(file)


_QWEN = _read_templates("qwen.toml")
_COPILOT = _read_templates("copilot.toml")["coordinator"]
_HUNK_GUIDANCE = _QWEN["repair"]["hunk_guidance"]
_QWEN_SYSTEM = _QWEN["repair"]["system"].format(
    hunk_guidance=_HUNK_GUIDANCE, format_example=_QWEN["repair"]["format_example"]
)
REPRODUCED_TARGET_EVIDENCE = _QWEN["context"]["reproduced_target"]
COORDINATOR_PREFLIGHT_SIGNAL = _COPILOT["preflight_signal"]


def coordinator_routing_signal(recipe: str) -> str:
    return _COPILOT["routing_signal"].format(recipe=recipe)


def coordinator_message(allowed: tuple[str, ...], signal: str) -> str:
    return _COPILOT["message"].format(labels=", ".join(allowed), signal=signal)


def qwen_preflight_messages() -> list[dict[str, str]]:
    return [{"role": "user", "content": _QWEN["preflight"]["message"]}]


def retry_feedback(reason: str, diagnostic: str, candidate: str) -> str:
    templates = _QWEN["retry"]
    if reason == "diff_not_applicable":
        return templates["apply"].format(reason=reason, diagnostic=diagnostic[:560])
    if reason == "malformed_diff":
        return templates["malformed"].format(
            reason=reason, diagnostic=diagnostic[:720], hunk_guidance=_HUNK_GUIDANCE
        )
    return templates["validation"].format(
        reason=reason, diagnostic=diagnostic[:720], excerpt=candidate[:300]
    )


def _java_method_span(text: str, method: str) -> tuple[int, int] | None:
    tree = Parser(JAVA).parse(text.encode("utf-8"))
    pending = [tree.root_node]
    matches = []
    while pending:
        node = pending.pop()
        if node.type == "method_declaration":
            name = node.child_by_field_name("name")
            if (
                name is not None
                and name.text == method.encode("utf-8")
                and node.child_by_field_name("body") is not None
                and not node.has_error
            ):
                matches.append((node.start_point.row, node.end_point.row + 1))
        pending.extend(node.named_children)
    return matches[0] if len(matches) == 1 else None


def _escape_chat_markers(text: str) -> str:
    for marker in CHAT_MARKERS:
        text = text.replace(marker, "&lt;" + marker[1:])
    return text


def _numbered_source(item: dict, limit: int, method: str) -> str:
    templates = _QWEN["context"]
    text = item["text"].replace("\r\n", "\n")
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()

    def display(index: int) -> str:
        return (
            templates["line"].format(
                number=index + 1, text=_escape_chat_markers(lines[index])
            )
            + "\n"
        )

    whole = []
    remaining = limit
    for index in range(len(lines)):
        line = display(index)
        remaining -= len(line)
        if remaining < 0:
            break
        whole.append(line)
    else:
        return "".join(whole)

    label = templates["excerpt"]
    remaining = limit - len(label)
    if remaining <= 0:
        return ""
    span = (
        _java_method_span(text, method)
        if method and item["path"].endswith(".java")
        else None
    )
    if span is not None:
        start, end = span
        body = "".join(display(index) for index in range(start, end))
        if len(body) <= remaining:
            remaining -= len(body)
            before, after = [], []
            for index in range(start - 1, max(-1, start - 4), -1):
                line = display(index)
                if len(line) > remaining:
                    break
                before.append(line)
                remaining -= len(line)
            for index in range(end, min(len(lines), end + 3)):
                line = display(index)
                if len(line) > remaining:
                    break
                after.append(line)
                remaining -= len(line)
            return label + "".join(reversed(before)) + body + "".join(after)
        start = span[0]
    else:
        pattern = re.compile(rf"\b{re.escape(method)}\s*\(") if method else None
        start = next(
            (
                index
                for index, line in enumerate(lines)
                if pattern and pattern.search(line)
            ),
            0,
        )
    excerpt = []
    for index in range(start, len(lines)):
        line = display(index)
        if len(line) > remaining:
            break
        excerpt.append(line)
        remaining -= len(line)
    return label + "".join(excerpt) if excerpt else ""


def prompt_messages(context: dict, diagnostic: str = "") -> list[dict[str, str]]:
    templates = _QWEN["context"]
    environment = "\n".join(
        f"{key}: {value}" for key, value in context["environment"].items()
    )
    prefix = templates["intro"].format(test=context["test"], environment=environment)
    if diagnostic:
        prefix += templates["retry"].format(diagnostic=diagnostic[:1100])
    prefix = _escape_chat_markers(prefix)[:USER_PROMPT_CHAR_LIMIT]
    files = []
    remainder = USER_PROMPT_CHAR_LIMIT - len(prefix)
    for item in context["files"]:
        header = _escape_chat_markers(
            templates["file"].format(path=item["path"], kind=item["kind"])
        )
        if remainder < len(header) + 60:
            break
        is_target = item["kind"] == "failing test"
        limit = remainder - len(header)
        method = item.get("method") or (
            context["test"].partition("#")[2] if is_target else ""
        )
        content = _numbered_source(
            item, limit if is_target else min(limit, RELATED_FILE_CHAR_LIMIT), method
        )
        if not content:
            continue
        files.append(header + content)
        remainder -= len(files[-1])
    return [
        {"role": "system", "content": _QWEN_SYSTEM},
        {"role": "user", "content": prefix + "".join(files)},
    ]
