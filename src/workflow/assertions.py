"""Conservative, reference-blind comparison of Java test assertions."""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from tree_sitter import Language, Node, Parser
from tree_sitter_java import language

JAVA = Language(language())
COMMENTS = {"line_comment", "block_comment"}
ASSERTION = re.compile(r"(?:assert\w*|fail|verify\w*|assume\w*)")
COLLECTION_FACTORIES = {"Arrays.asList", "CollUtil.newArrayList", "List.of"}
REVIEW = "assertion_review_required"
WEAKENED = "assertion_weakened"


@dataclass(frozen=True)
class AssertionReview:
    reason: str = ""
    diagnostic: str = ""


@dataclass(frozen=True)
class Check:
    syntax: str
    scope: tuple[str, ...]
    node: Node

    @property
    def key(self):
        return self.syntax, self.scope


def _named(node: Node) -> list[Node]:
    return [child for child in node.named_children if child.type not in COMMENTS]


def _text(node: Node | None) -> str:
    if node is None:
        return ""
    if node.type in COMMENTS:
        return ""
    if (
        node.type in {"string_literal", "character_literal", "text_block"}
        or not node.child_count
    ):
        return node.text.decode("utf-8")
    return "".join(_text(child) for child in node.children)


def _call(node: Node):
    if node.type != "method_invocation":
        return "", "", []
    return (
        _text(node.child_by_field_name("object")),
        _text(node.child_by_field_name("name")),
        _named(node.child_by_field_name("arguments")),
    )


def _equality(node: Node) -> tuple[Node, Node] | None:
    owner, name, args = _call(node)
    if (
        owner
        in {
            "",
            "Assert",
            "Assertions",
            "org.junit.Assert",
            "org.junit.jupiter.api.Assertions",
        }
        and name == "assertEquals"
        and len(args) == 2
    ):
        return args[0], args[1]
    return None


def _condition(node: Node) -> Node | None:
    owner, name, args = _call(node)
    if (
        owner
        in {
            "",
            "Assert",
            "Assertions",
            "org.junit.Assert",
            "org.junit.jupiter.api.Assertions",
        }
        and name == "assertTrue"
        and len(args) == 1
    ):
        return args[0]
    return None


def _walk(node: Node):
    yield node
    for child in _named(node):
        yield from _walk(child)


def _methods(root: Node) -> dict[tuple[str, ...], Node]:
    def visit(node: Node, scope: tuple[str, ...]):
        if node.type.endswith("_declaration") and node.type not in {
            "field_declaration",
            "local_variable_declaration",
        }:
            name = node.child_by_field_name("name")
            if name:
                scope = (*scope, _text(name))
        if node.type == "method_declaration":
            parameters = _text(node.child_by_field_name("parameters"))
            body = node.child_by_field_name("body")
            if body is not None:
                yield (*scope, parameters), body
        # A local or anonymous class can have a separate method with the same name.
        if node.type == "object_creation_expression":
            scope = (*scope, _text(node.child_by_field_name("type")))
        for child in _named(node):
            yield from visit(child, scope)

    return dict(visit(root, ()))


def _checks(body: Node | None) -> list[Check]:
    def visit(node: Node, scope: tuple[str, ...]):
        if node.type in {"method_declaration", "class_declaration"}:
            return
        _, name, _ = _call(node)
        if ASSERTION.fullmatch(name) or node.type == "assert_statement":
            yield Check(_text(node), scope, node)
        for child in _named(node):
            if node == body or node.type == "expression_statement":
                yield from visit(child, scope)
            else:
                yield from visit(child, (*scope, _text(node)))

    return list(visit(body, ())) if body is not None else []


def _difference(left: list[Check], right: list[Check]) -> list[Check]:
    available = Counter(check.key for check in right)
    changed = []
    for check in left:
        if available[check.key]:
            available[check.key] -= 1
        else:
            changed.append(check)
    return changed


def _vacuous(check: Check) -> bool:
    if check.node.type == "assert_statement":
        return _text(check.node.named_children[0]) == "true"
    _, name, args = _call(check.node)
    if name in {"assertTrue", "assertFalse"}:
        value = "true" if name == "assertTrue" else "false"
        return any(_text(arg) == value for arg in args) and all(
            _text(arg) == value or arg.type == "string_literal" for arg in args
        )
    args = _equality(check.node)
    if args and args[0].type in {
        "identifier",
        "decimal_integer_literal",
        "string_literal",
        "null_literal",
    }:
        return _text(args[0]) == _text(args[1])
    return False


def _other_statements(body: Node | None, checks: list[Check]) -> list[str]:
    if body is None:
        return []
    direct = {check.node.parent for check in checks if not check.scope}
    return [_text(statement) for statement in _named(body) if statement not in direct]


def _literal(node: Node) -> bool:
    return node.type in {
        "string_literal",
        "character_literal",
        "decimal_integer_literal",
    }


def _membership_rewrite(
    removed: list[Check], added: list[Check]
) -> AssertionReview | None:
    if len(removed) != 1:
        return None
    args = _equality(removed[0].node)
    if not args:
        return None
    factory, name, values = _call(args[0])
    subject = args[1]
    if (
        f"{factory}.{name}" not in COLLECTION_FACTORIES
        or subject.type != "identifier"
        or not values
        or not all(_literal(value) for value in values)
    ):
        return None
    expected = {_text(value) for value in values}
    if len(expected) != len(values):
        return None
    found = set()
    for check in added:
        predicate = _condition(check.node)
        if predicate is None:
            return None
        owner, method, values = _call(predicate)
        if (
            owner != _text(subject)
            or method != "contains"
            or len(values) != 1
            or not _literal(values[0])
        ):
            return None
        found.add(_text(values[0]))
    if found < expected:
        return AssertionReview(
            WEAKENED, "Order-independent rewrite omits expected values"
        )
    return AssertionReview() if found == expected else None


def _constructor_args(node: Node, type_name: str) -> list[Node] | None:
    if node.type != "object_creation_expression" or _text(
        node.child_by_field_name("type")
    ).split("<")[0] not in {type_name, f"java.util.{type_name}"}:
        return None
    return _named(node.child_by_field_name("arguments"))


def _set_literal(statement: Node, name: str) -> list[str] | None:
    if statement.type != "local_variable_declaration":
        return None
    declarations = statement.children_by_field_name("declarator")
    if (
        len(declarations) != 1
        or _text(declarations[0].child_by_field_name("name")) != name
    ):
        return None
    value = declarations[0].child_by_field_name("value")
    if value is None or _constructor_args(value, "HashSet") != []:
        return None
    body = next((child for child in _named(value) if child.type == "class_body"), None)
    if body is None or len(_named(body)) != 1 or _named(body)[0].type != "block":
        return None
    result = []
    for entry in _named(_named(body)[0]):
        if entry.type != "expression_statement" or len(_named(entry)) != 1:
            return None
        owner, method, args = _call(_named(entry)[0])
        if owner or method != "add" or len(args) != 1 or not _literal(args[0]):
            return None
        result.append(_text(args[0]))
    return result


def _indexed_set_rewrite(removed, added, old_checks, old_setup, new_setup) -> bool:
    if len(added) != 1:
        return False
    args = _equality(added[0].node)
    if not args or args[0].type != "identifier":
        return False
    subjects = _constructor_args(args[1], "HashSet")
    if not subjects or len(subjects) != 1 or subjects[0].type != "identifier":
        return False
    subject = _text(subjects[0])
    by_index = {}
    for check in removed:
        expected = _equality(check.node)
        if not expected or not _literal(expected[0]):
            return False
        owner, method, args = _call(expected[1])
        if (
            owner != subject
            or method != "get"
            or len(args) != 1
            or not _text(args[0]).isdigit()
        ):
            return False
        index = int(_text(args[0]))
        if index in by_index:
            return False
        by_index[index] = _text(expected[0])
    n = len(removed)
    if set(by_index) != set(range(n)) or len(set(by_index.values())) != n:
        return False
    has_size_check = any(
        not check.scope
        and (args := _equality(check.node))
        and _text(args[0]) == str(n)
        and _text(args[1]) == f"{subject}.size()"
        for check in old_checks
    )
    if not has_size_check:
        return False
    previous = added[0].node.parent.prev_named_sibling
    if previous is None:
        return False
    expected = _set_literal(previous, _text(_equality(added[0].node)[0]))
    if (
        expected is None
        or len(expected) != n
        or set(expected) != set(by_index.values())
    ):
        return False
    return (
        len(new_setup) == len(old_setup) + 1
        and [item for item in new_setup if item != _text(previous)] == old_setup
    )


def _sorted_rewrite(removed, added, old_setup, new_setup) -> bool:
    if len(removed) != 1 or len(added) != 1:
        return False
    old, new = _equality(removed[0].node), _equality(added[0].node)
    if not old or not new or _text(old[0]) != _text(new[0]):
        return False
    before = _call(old[1])
    after = _call(new[1])
    if (
        before[:2] != ("Arrays", "asList")
        or before[:2] != after[:2]
        or len(before[2]) != 1
        or len(after[2]) != 1
    ):
        return False
    alias = after[2][0]
    if alias.type != "identifier":
        return False
    sort = added[0].node.parent.prev_named_sibling
    declaration = sort.prev_named_sibling if sort else None
    if (
        not sort
        or sort.type != "expression_statement"
        or not declaration
        or declaration.type != "local_variable_declaration"
    ):
        return False
    owner, method, args = _call(_named(sort)[0])
    if (
        owner != "Arrays"
        or method != "sort"
        or not 1 <= len(args) <= 2
        or _text(args[0]) != _text(alias)
    ):
        return False
    if len(args) == 2:
        comp_owner, comp_name, comp_args = _call(args[1])
        if (
            comp_owner != "Comparator"
            or comp_name != "comparing"
            or len(comp_args) != 1
            or not re.fullmatch(r"\w+::toString", _text(comp_args[0]))
        ):
            return False
    fields = declaration.children_by_field_name("declarator")
    return (
        len(fields) == 1
        and _text(fields[0].child_by_field_name("name")) == _text(alias)
        and _text(fields[0].child_by_field_name("value")) == _text(before[2][0])
        and len(new_setup) == len(old_setup) + 2
        and [
            stmt for stmt in new_setup if stmt not in {_text(declaration), _text(sort)}
        ]
        == old_setup
    )


def _method_review(before: Node | None, after: Node | None) -> AssertionReview:
    old, new = _checks(before), _checks(after)
    removed, added = _difference(old, new), _difference(new, old)
    if any(_vacuous(check) for check in added):
        return AssertionReview(
            WEAKENED, "Added an assertion that can pass without checking a result"
        )
    if not removed:
        if old and any(_call(check.node)[1].startswith("assume") for check in added):
            return AssertionReview(
                REVIEW, "New assumption can bypass existing assertions"
            )
        # An early exit added before a previously unconditional assertion can
        # bypass it even though the assertion text remains unchanged.
        if before is not None and after is not None and old:
            exits = {"return_statement", "throw_statement"}
            early_checks = [check.node.start_byte for check in new if not check.scope]
            old_exits = Counter(
                _text(node) for node in _walk(before) if node.type in exits
            )
            new_exits = Counter(
                _text(node)
                for node in _walk(after)
                if node.type in exits
                and early_checks
                and node.start_byte < max(early_checks)
            )
            if new_exits - old_exits:
                return AssertionReview(REVIEW, "New early exit can bypass an assertion")
        return AssertionReview()
    old_setup, new_setup = _other_statements(before, old), _other_statements(after, new)
    if not added and (after is None or old_setup == new_setup):
        return AssertionReview(
            WEAKENED, "Removed checks without a replacement in the same method"
        )
    if before is not None:
        method = before.parent
        method_name = _text(method.child_by_field_name("name"))
        modifiers = next(
            (node for node in _named(method) if node.type == "modifiers"), None
        )
        contract = re.sub(
            r"(?<=[a-z])(?=[A-Z])", " ", f"{method_name} {_text(modifiers)}"
        )
        if re.search(
            r"\b(?:order(?:ed|ing)?|sorted|ascending|descending)\b",
            contract.lower().replace("_", " "),
        ):
            return AssertionReview(
                REVIEW, "The original test explicitly names an ordering requirement"
            )
    if not any(check.scope for check in (*removed, *added)):
        if old_setup == new_setup:
            membership = _membership_rewrite(removed, added)
            if membership is not None:
                return membership
        if _indexed_set_rewrite(
            removed, added, old, old_setup, new_setup
        ) or _sorted_rewrite(removed, added, old_setup, new_setup):
            return AssertionReview()
    return AssertionReview(
        REVIEW,
        "Could not establish that the revised checks preserve the test's purpose",
    )


def is_test_source(path: str) -> bool:
    return "/src/test/" in f"/{path}"


def review_assertions(
    original: Path, candidate: Path, paths: list[str]
) -> AssertionReview:
    parser = Parser(JAVA)
    pending = []
    for path in paths:
        old = parser.parse((original / path).read_bytes()).root_node
        new = parser.parse((candidate / path).read_bytes()).root_node
        if old.has_error or new.has_error:
            pending.append(f"{path}: Java source could not be fully parsed")
            continue
        before, after = _methods(old), _methods(new)
        for name in sorted(before.keys() | after.keys()):
            verdict = _method_review(before.get(name), after.get(name))
            if verdict.reason == WEAKENED:
                return AssertionReview(
                    WEAKENED, f"{path} ({'.'.join(name[:-1])}): {verdict.diagnostic}"
                )
            if verdict.reason:
                pending.append(f"{path} ({'.'.join(name[:-1])}): {verdict.diagnostic}")
    return (
        AssertionReview(REVIEW, "\n".join(pending)[:1200])
        if pending
        else AssertionReview()
    )
