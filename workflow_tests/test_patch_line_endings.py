import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.workflow.cases import Case
from src.workflow.maven import (
    Baseline,
    Budget,
    Trial,
    _git_apply,
    normalize_candidate,
    validate,
)

DIFF = """\
--- a/Example.java
+++ b/Example.java
@@ -1,3 +1,3 @@
 class Example {
-    int value = 0;
+    int value = 1;
 }
"""


class PatchLineEndingTests(unittest.TestCase):
    def setUp(self):
        self.case = Case("sample", "project", "fixture", "sample", ".", "ExampleTest#m")
        self.trial = Trial({("ExampleTest", "m"): [("pass", "")]})
        self.baseline = Baseline("reproduced", suite=self.trial)

    def validate(self, original, runner, patch):
        return validate(
            runner, original, self.case, "fixture", Budget(), self.baseline, patch
        )

    def test_normalizes_old_whitespace_at_unique_offset_without_changing_edit(self):
        source = b"class Example {\n\tint value = 0;\t\n\tvoid keep() {}\n}\n"
        raw = (
            "--- a/Example.java\n+++ b/Example.java\n@@ -3,2 +3,2 @@\n"
            "-    int value = 0; \n+\tint value = 1;\n     void keep() {}\n"
        )
        with tempfile.TemporaryDirectory() as working:
            root = Path(working)
            path = root / "Example.java"
            path.write_bytes(source)
            self.assertNotEqual(_git_apply(root, raw, "--check").returncode, 0)
            candidate, changes = normalize_candidate(raw, root)
            self.assertEqual(changes, ["source_whitespace"])
            self.assertEqual(
                candidate,
                raw.replace("-    int value = 0; \n", "-\tint value = 0;\t\n").replace(
                    "     void keep() {}\n", " \tvoid keep() {}\n"
                ),
            )
            runner = Mock()

            def trial(copy, *_args, **_kwargs):
                self.assertEqual(
                    (copy / path.name).read_bytes(),
                    source.replace(b"value = 0;\t", b"value = 1;"),
                )
                return self.trial

            runner.trial.side_effect = trial
            result = self.validate(root, runner, candidate)
            self.assertTrue(result.maven_passed, result.diagnostic)
            self.assertEqual(path.read_bytes(), source)

    def test_whitespace_normalization_rejects_ambiguous_or_non_whitespace_matches(self):
        raw = (
            "--- a/Example.java\n+++ b/Example.java\n@@ -2,2 +2,2 @@\n"
            "-    int value = 0;\n+    int value = 1;\n     void keep() {}\n"
        )
        for text in (
            "class Example {\n\tint value = 0;\n\tvoid keep() {}\n"
            "\t\tint value = 0;\n\t\tvoid keep() {}\n}\n",
            "class Example {\n\tint value = 9;\n\tvoid keep() {}\n}\n",
            "class Example {\n\tint value  = 0;\n\tvoid keep() {}\n}\n",
        ):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as working:
                root = Path(working)
                (root / "Example.java").write_text(text, encoding="utf-8")
                self.assertEqual(normalize_candidate(raw, root), (raw, []))

    def test_whitespace_normalization_preserves_an_exact_match(self):
        with tempfile.TemporaryDirectory() as working:
            root = Path(working)
            (root / "Example.java").write_text(
                "class Example {\n    int value = 0;\n    void keep() {}\n"
                "\tint value = 0;\n\tvoid keep() {}\n}\n",
                encoding="utf-8",
            )
            raw = (
                "--- a/Example.java\n+++ b/Example.java\n@@ -2,2 +2,2 @@\n"
                "-    int value = 0;\n+    int value = 1;\n     void keep() {}\n"
            )
            self.assertEqual(normalize_candidate(raw, root), (raw, []))

    def test_completes_patch_newline_without_changing_edit_or_source_eof(self):
        with tempfile.TemporaryDirectory() as working:
            root = Path(working)
            path = root / "Example.java"
            path.write_text(
                "class Example {\n    int value = 0;\n}\n", encoding="utf-8"
            )
            for counts, steps in (
                ("-1,3 +1,3", ["terminal_newline"]),
                ("-1,7 +1,7", ["hunk_recount", "terminal_newline"]),
            ):
                with self.subTest(counts=counts):
                    raw = DIFF.replace("-1,3 +1,3", counts).removesuffix("\n")
                    patch, changes = normalize_candidate(raw, root)
                    self.assertEqual((patch, changes), (DIFF, steps))
                    self.assertEqual(_git_apply(root, patch, "--check").returncode, 0)
            trailing = DIFF + "Explanation after the patch."
            self.assertEqual(normalize_candidate(trailing, root), (trailing, []))

            path.write_bytes(b"old")
            raw = (
                "--- a/Example.java\n+++ b/Example.java\n@@ -1 +1 @@\n"
                "-old\n\\ No newline at end of file\n+new\n\\ No newline at end of file"
            )
            patch, changes = normalize_candidate(raw, root)
            self.assertEqual((patch, changes), (raw + "\n", ["terminal_newline"]))
            self.assertEqual(_git_apply(root, patch).returncode, 0)
            self.assertEqual(path.read_bytes(), b"new")

    def test_recounts_balanced_marked_hunks_without_moving_them(self):
        with tempfile.TemporaryDirectory() as working:
            root = Path(working)
            source = b"class Example {\n    int value = 0;\n}\n"
            (root / "Example.java").write_bytes(source)
            for counts in ("-1,7 +1,7", "-1 +1"):
                with self.subTest(counts=counts):
                    raw = DIFF.replace("-1,3 +1,3", counts)
                    candidate, changes = normalize_candidate(raw, root)
                    self.assertEqual(candidate, DIFF)
                    self.assertEqual(changes, ["hunk_recount"])
                    self.assertEqual(
                        _git_apply(root, candidate, "--check").returncode, 0
                    )
                    self.assertEqual((root / "Example.java").read_bytes(), source)

    def test_recounts_multiple_hunks_using_original_and_new_offsets(self):
        with tempfile.TemporaryDirectory() as working:
            root = Path(working)
            lines = [f"// line {i}\n" for i in range(1, 13)]
            (root / "Example.java").write_text("".join(lines), encoding="utf-8")
            raw = (
                "--- a/Example.java\n+++ b/Example.java\n"
                "@@ -1,2 +1,2 @@ section\n // line 1\n+// inserted\n // line 2\n"
                "@@ -10,9 +11,9 @@ next section\n // line 10\n-// line 11\n"
                "+// replaced\n // line 12\n"
            )
            expected = raw.replace("+1,2", "+1,3").replace("-10,9 +11,9", "-10,3 +11,3")
            self.assertEqual(
                normalize_candidate(raw, root), (expected, ["hunk_recount"])
            )
            self.assertEqual(_git_apply(root, expected, "--check").returncode, 0)
            shifted = raw.replace("+11,9", "+10,9")
            self.assertEqual(normalize_candidate(shifted, root), (shifted, []))

    def test_recount_rejects_mismatches_and_ambiguous_boundaries(self):
        raw = DIFF.replace("-1,3 +1,3", "-1,7 +1,7")
        with tempfile.TemporaryDirectory() as working:
            root = Path(working)
            for path in ("Example.java", "Other.java"):
                (root / path).write_text(
                    "class Example {\n    int value = 0;\n}\n", encoding="utf-8"
                )
            other = DIFF.replace("Example.java", "Other.java")
            for candidate in (
                raw.replace("value = 0", "value = 9"),
                raw.replace(" class Example", "class Example"),
                raw + other,
                raw + "Explanation after the patch.\n",
            ):
                with self.subTest(candidate=candidate):
                    self.assertEqual(
                        normalize_candidate(candidate, root), (candidate, [])
                    )
            second = "diff --git a/Other.java b/Other.java\n" + other
            self.assertEqual(
                normalize_candidate(raw + second, root),
                (DIFF + second, ["hunk_recount"]),
            )

    def test_restores_only_missing_context_markers_and_reaches_maven(self):
        broken = DIFF.replace(" class Example {", "class Example {").replace(
            "\n }\n", "\n}\n"
        )
        for ending in ("\n", "\r\n"):
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as working:
                root = Path(working)
                source = ending.join(
                    ("class Example {", "    int value = 0;", "}", "")
                ).encode()
                (root / "Example.java").write_bytes(source)
                wrapped = (f"```diff\n{broken}```\n").replace("\n", ending)
                patch, changes = normalize_candidate(wrapped, root)
                self.assertEqual(patch, DIFF.replace("\n", ending))
                self.assertEqual(changes, ["markdown_fence", "missing_context_prefix"])
                self.assertEqual(normalize_candidate(patch, root), (patch, []))
                runner = Mock()

                def trial(candidate, *_args, **_kwargs):
                    self.assertEqual(
                        (candidate / "Example.java").read_bytes(),
                        source.replace(b"value = 0", b"value = 1"),
                    )
                    return self.trial

                runner.trial.side_effect = trial
                result = self.validate(root, runner, patch)
                self.assertTrue(result.maven_passed, result.diagnostic)
                self.assertEqual((root / "Example.java").read_bytes(), source)

    def test_invalid_source_match_hunk_counts_and_trailing_text_are_not_repaired(self):
        broken = DIFF.replace(" class Example {", "class Example {")
        for candidate in (
            broken.replace("class Example", "class Other"),
            broken.replace("-1,3 +1,3", "-1,4 +1,4"),
            broken.replace("value = 0", "value = 9"),
            broken.replace("@@ -1,3 +1,3", "@@ -2,3 +2,3"),
            broken + "Trailing explanation.\n",
            broken.replace("a/Example.java", "a/../Example.java").replace(
                "b/Example.java", "b/../Example.java"
            ),
        ):
            with self.subTest(
                candidate=candidate
            ), tempfile.TemporaryDirectory() as working:
                root = Path(working)
                (root / "Example.java").write_text(
                    "class Example {\n    int value = 0;\n}\n", encoding="utf-8"
                )
                self.assertEqual(normalize_candidate(candidate, root), (candidate, []))
                runner = Mock()
                self.assertEqual(
                    self.validate(root, runner, candidate).reason, "malformed_diff"
                )
                runner.trial.assert_not_called()

    def test_recovers_a_missing_space_before_source_indentation_without_relaxing_policy(
        self,
    ):
        path = "src/test/java/example/ExampleTest.java"
        body = (
            f"--- a/{path}\n+++ b/{path}\n@@ -1,3 +1,4 @@\n"
            "class ExampleTest {\n\t@Test\n+    @Ignore\n     void m() {}\n"
        )
        with tempfile.TemporaryDirectory() as working:
            root = Path(working)
            source = root / path
            source.parent.mkdir(parents=True)
            source.write_text(
                "class ExampleTest {\n\t@Test\n    void m() {}\n", encoding="utf-8"
            )
            patch, changes = normalize_candidate(body, root)
            self.assertEqual(changes, ["missing_context_prefix"])
            self.assertIn("\n \t@Test\n+    @Ignore\n", patch)
            runner = Mock()
            self.assertEqual(
                self.validate(root, runner, patch).reason, "policy_rejection"
            )
            runner.trial.assert_not_called()

    def test_patch_matches_each_file_and_leaves_original_unchanged(self):
        with tempfile.TemporaryDirectory() as working:
            root = Path(working)
            source = b"class Example {\n    int value = 0;\n}\n"
            updated = source.replace(b"value = 0", b"value = 1")
            files = {"Example.java": b"\r\n", "Other.java": b"\n"}
            for name, ending in files.items():
                (root / name).write_bytes(source.replace(b"\n", ending))
            patch = DIFF + DIFF.replace("Example.java", "Other.java")

            def trial(candidate, *args, **kwargs):
                for name, ending in files.items():
                    self.assertEqual(
                        (candidate / name).read_bytes(), updated.replace(b"\n", ending)
                    )
                return self.trial

            runner = Mock()
            runner.trial.side_effect = trial
            result = self.validate(root, runner, patch)
            self.assertTrue(result.validated, result.diagnostic)
            self.assertEqual(runner.trial.call_count, 3)
            self.assertIn("-    int value = 0;\r\n", result.applied_patch)
            self.assertEqual(
                _git_apply(root, result.applied_patch, "--check").returncode, 0
            )
            for name, ending in files.items():
                self.assertEqual(
                    (root / name).read_bytes(), source.replace(b"\n", ending)
                )

    def test_crlf_diff_for_lf_file_and_no_final_newline(self):
        patch = DIFF + "\\ No newline at end of file\n"
        # Replace the final context line so source and target can both explicitly
        # declare that the final line has no terminator.
        patch = patch.replace(
            " }\n\\ No newline at end of file\n",
            "-}\n\\ No newline at end of file\n+}\n\\ No newline at end of file\n",
        )
        for ending in (b"\n", b"\r\n"):
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as working:
                root = Path(working)
                original = ending.join(
                    (b"class Example {", b"    int value = 0;", b"}")
                )
                (root / "Example.java").write_bytes(original)

                def trial(candidate, *args, **kwargs):
                    self.assertEqual(
                        (candidate / "Example.java").read_bytes(),
                        original.replace(b"value = 0", b"value = 1"),
                    )
                    return self.trial

                runner = Mock()
                runner.trial.side_effect = trial
                result = self.validate(root, runner, patch.replace("\n", "\r\n"))
                self.assertTrue(result.validated, result.diagnostic)

    def test_wrong_context_still_rejected_before_tests(self):
        with tempfile.TemporaryDirectory() as working:
            root = Path(working)
            (root / "Example.java").write_bytes(
                b"class Example {\r\n    int value = 9;\r\n}\r\n"
            )
            runner = Mock()
            result = self.validate(root, runner, DIFF)
            self.assertEqual(result.reason, "diff_not_applicable")
            self.assertIn("Old-side mismatch at Example.java:2", result.diagnostic)
            self.assertIn("Staged source: '    int value = 9;'", result.diagnostic)
            self.assertIn("Patch old line: '    int value = 0;'", result.diagnostic)
            runner.trial.assert_not_called()

    def test_mixed_source_requires_exact_hunk_endings(self):
        with tempfile.TemporaryDirectory() as working:
            root = Path(working)
            source = b"class Example {\r\n    int value = 0;\n}\r\n"
            (root / "Example.java").write_bytes(source)
            runner = Mock()
            rejected = self.validate(root, runner, DIFF)
            self.assertEqual(rejected.reason, "diff_not_applicable")
            runner.trial.assert_not_called()
            exact = DIFF.replace(" class Example {\n", " class Example {\r\n").replace(
                " }\n", " }\r\n"
            )
            runner.trial.return_value = self.trial
            result = self.validate(root, runner, exact)
            self.assertTrue(result.validated, result.diagnostic)
            self.assertEqual(result.applied_patch, exact)
