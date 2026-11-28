import difflib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.workflow.assertions import REVIEW, WEAKENED
from src.workflow.cases import Case
from src.workflow.maven import Baseline, Budget, Trial, validate

TEST_FILE = "src/test/java/example/FieldsTest.java"
CASE = Case("sample", "project", "fixture", "sample", ".", "example.FieldsTest#fields")
PASS = Trial({("example.FieldsTest", "fields"): [("pass", "")]})
BASELINE = Baseline("reproduced", suite=PASS)


def sources(body, additional=""):
    return f"""\
class FieldsTest {{
    @Test void fields() {{
        List<String> fields = fetchFields();
        {body}
    }}
    {additional}
}}
"""


class AssertionTests(unittest.TestCase):
    def candidate(self, old, new, *, trial=PASS):
        patch = "".join(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile=f"a/{TEST_FILE}",
                tofile=f"b/{TEST_FILE}",
            )
        )
        with tempfile.TemporaryDirectory() as working:
            original = Path(working)
            test = original / TEST_FILE
            test.parent.mkdir(parents=True)
            test.write_text(old, encoding="utf-8")
            runner = Mock()
            runner.trial.return_value = trial
            verdict = validate(
                runner, original, CASE, "fixture", Budget(), BASELINE, patch
            )
            return verdict, runner

    def test_collection_order_independent_membership_retains_expected_fields(self):
        old = sources('Assert.assertEquals(List.of("id", "label"), fields);')
        new = sources(
            'Assert.assertTrue(fields.contains("label"));\n        Assert.assertTrue(fields.contains("id"));'
        )
        verdict, runner = self.candidate(old, new)
        self.assertTrue(verdict.validated, verdict.diagnostic)
        self.assertTrue(verdict.maven_passed)
        self.assertEqual(runner.trial.call_count, 3)

    def test_membership_that_omits_a_value_fails_before_maven(self):
        old = sources('Assert.assertEquals(List.of("id", "label"), fields);')
        new = sources('Assert.assertTrue(fields.contains("id"));')
        verdict, runner = self.candidate(old, new)
        self.assertEqual(verdict.reason, WEAKENED)
        self.assertIn("omits expected values", verdict.diagnostic)
        runner.trial.assert_not_called()

    def test_explicit_ordering_contract_is_not_removed_automatically(self):
        order_contract = "returnsFieldsInDeclarationOrder"
        old = sources('assertEquals(List.of("id", "label"), fields);').replace(
            "void fields", f"void {order_contract}"
        )
        new = sources(
            'assertTrue(fields.contains("id"));\n        assertTrue(fields.contains("label"));'
        ).replace("void fields", f"void {order_contract}")
        verdict, _ = self.candidate(old, new)
        self.assertEqual(verdict.reason, REVIEW)
        self.assertIn("ordering requirement", verdict.diagnostic)

    def test_existing_cardinality_cannot_be_dropped(self):
        old = sources(
            "Assert.assertEquals(2, fields.size());\n"
            '        Assert.assertEquals(List.of("id", "label"), fields);'
        )
        new = sources(
            'Assert.assertTrue(fields.contains("id"));\n        Assert.assertTrue(fields.contains("label"));'
        )
        verdict, _ = self.candidate(old, new)
        self.assertIsNone(verdict.validated)
        self.assertEqual(verdict.reason, REVIEW)

    def test_indexed_equality_to_set_equality_with_same_values_and_size(self):
        old = sources(
            "assertEquals(2, fields.size());\n"
            '        assertEquals("id", fields.get(0));\n'
            '        assertEquals("label", fields.get(1));'
        )
        new = sources(
            "assertEquals(2, fields.size());\n"
            "        HashSet<String> expected = new HashSet<String>() {{\n"
            '            add("id"); add("label");\n'
            "        }};\n"
            "        assertEquals(expected, new HashSet<String>(fields));"
        )
        verdict, _ = self.candidate(old, new)
        self.assertTrue(verdict.validated, verdict.diagnostic)

    def test_sorting_actual_preserves_expected_values_and_exact_equality(self):
        old = sources(
            'assertEquals(Arrays.asList("id", "label"), Arrays.asList(fetchArray()));'
        )
        new = sources(
            "String[] actual = fetchArray();\n"
            "        Arrays.sort(actual, Comparator.comparing(String::toString));\n"
            '        assertEquals(Arrays.asList("id", "label"), Arrays.asList(actual));'
        )
        verdict, _ = self.candidate(old, new)
        self.assertTrue(verdict.validated, verdict.diagnostic)

    def test_removal_cannot_be_replaced_by_a_check_in_a_different_method(self):
        old = sources("assertEquals(2, fields.size());")
        new = sources(
            "", "@Test void unrelated() { assertEquals(2, fetchFields().size()); }"
        )
        verdict, runner = self.candidate(old, new)
        self.assertEqual(verdict.reason, WEAKENED)
        runner.trial.assert_not_called()

    def test_tautologies_and_disabled_tests_remain_rejected(self):
        old = sources("assertEquals(2, fields.size());")
        candidates = (
            (sources("Assert.assertTrue(true);"), WEAKENED),
            (sources("assertEquals(fields, fields);"), WEAKENED),
            (old.replace("@Test", "@Disabled @Test"), "policy_rejection"),
        )
        for new, reason in candidates:
            with self.subTest(reason=reason):
                verdict, runner = self.candidate(old, new)
                self.assertEqual(verdict.reason, reason)
                runner.trial.assert_not_called()

    def test_ambiguous_assertion_is_not_a_validated_repair_even_when_maven_passes(self):
        old = sources('assertEquals("id", fields.get(0));')
        new = sources(
            'assertTrue(fields.get(0).equals("id") || fields.get(0).equals("label"));'
        )
        verdict, runner = self.candidate(old, new)
        self.assertIsNone(verdict.validated)
        self.assertEqual(verdict.reason, REVIEW)
        self.assertTrue(verdict.maven_passed)
        self.assertIn("FieldsTest.fields", verdict.diagnostic)
        self.assertIsNotNone(verdict.applied_patch)
        self.assertEqual(runner.trial.call_count, 3)

    def test_new_guard_cannot_silently_hide_assertion(self):
        old = sources("assertEquals(2, fields.size());")
        new = sources("if (skipCheck) { assertEquals(2, fields.size()); }")
        verdict, _ = self.candidate(old, new)
        self.assertIsNone(verdict.validated)
        self.assertEqual(verdict.reason, REVIEW)

    def test_an_ambiguous_patch_that_still_fails_is_not_sent_for_review(self):
        old = sources('assertEquals("id", fields.get(0));')
        new = sources(
            'assertTrue(fields.get(0).equals("id") || fields.get(0).equals("label"));'
        )
        failing = Trial({("example.FieldsTest", "fields"): [("failure", "order")]})
        verdict, _ = self.candidate(old, new, trial=failing)
        self.assertIs(verdict.validated, False)
        self.assertEqual(verdict.reason, "target_still_fails")
        self.assertFalse(verdict.maven_passed)
