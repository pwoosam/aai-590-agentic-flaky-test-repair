import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.workflow.cases import Case
from src.workflow.maven import Baseline, Budget, Trial, _git_apply, validate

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
