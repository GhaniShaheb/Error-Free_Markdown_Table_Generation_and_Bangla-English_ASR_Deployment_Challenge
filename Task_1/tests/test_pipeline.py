"""End-to-end tests of the Phase 1 pipeline (Tier A only)."""
import inspect
import unittest
from unittest import mock

from table_repair import DEFAULT_CONFIG, RepairConfig, correct_table, repair_with_audit
from table_repair.cleaning import financial_signature

MESSY = ("Here is the table:\n"
         "```markdown\n"
         "| 0 | 1 | 2 |\n"
         "|:--|:--|:--|\n"
         "|  Cash   |  3 | 1,000 |\n"
         "| Loans | 2,000 |\n"          # short row
         "```\n"
         "Hope this helps\n")


def rules(result):
    return [entry["rule"] for entry in result.audit]


class InterfaceTests(unittest.TestCase):
    def test_correct_table_has_exactly_one_parameter_named_raw_response(self):
        self.assertEqual(list(inspect.signature(correct_table).parameters), ["raw_response"])

    def test_returns_a_string_for_odd_inputs(self):
        for value in (None, float("nan"), "", "   ", "no table here", 123):
            self.assertIsInstance(correct_table(value), str)


class FormattingRepairTests(unittest.TestCase):
    def test_messy_table_exact_output(self):
        expected = ("| 0 | 1 | 2 |\n"
                    "| :--- | :--- | :--- |\n"
                    "| Cash | 3 | 1,000 |\n"
                    "| Loans | 2,000 |  |")
        self.assertEqual(correct_table(MESSY), expected)

    def test_messy_table_audit_records_every_structural_change(self):
        result = repair_with_audit(MESSY)
        self.assertEqual(rules(result).count("surrounding_text_removed"), 4)
        self.assertEqual(rules(result).count("short_row_padded"), 1)
        self.assertIn("cell_text_cleaned_summary", rules(result))
        padded = [e for e in result.audit if e["rule"] == "short_row_padded"][0]
        self.assertIn("row 2", padded["location"])     # row 0 = header, row 1 = Cash, row 2 = Loans
        self.assertIn("EMPTY", padded["note"])
        self.assertNotIn("delimiter_row_regenerated", rules(result))     # same width and alignment: nothing to log

    def test_header_padded_when_a_body_row_is_wider(self):
        result = repair_with_audit("| A |\n|---|\n| 1 | 2 | 3 |")
        self.assertEqual(result.markdown, "| A |  |  |\n| --- | --- | --- |\n| 1 | 2 | 3 |")
        self.assertIn("delimiter_row_regenerated", rules(result))
        self.assertTrue(any("row 0 (header)" in e["location"] for e in result.audit if e["rule"] == "short_row_padded"))

    def test_missing_delimiter_row_is_added_and_logged(self):
        result = repair_with_audit("| A | B |\n| 1 | 2 |")
        self.assertEqual(result.markdown, "| A | B |\n| --- | --- |\n| 1 | 2 |")
        self.assertIn("delimiter_row_added", rules(result))

    def test_missing_outer_pipes(self):
        result = repair_with_audit("A | B\n--- | ---\n1 | 2")
        self.assertEqual(result.markdown, "| A | B |\n| --- | --- |\n| 1 | 2 |")
        self.assertIn("outer_pipes_added", rules(result))

    def test_alignment_colons_are_kept_not_treated_as_errors(self):
        self.assertEqual(correct_table("|A|B|\n|:--|--:|\n|1|2|"), "| A | B |\n| :--- | ---: |\n| 1 | 2 |")

    def test_escaped_pipe_round_trip(self):
        out = correct_table("| a \\| b | c |\n|---|---|\n| 1 | 2 |")
        self.assertIn("a \\| b", out)
        self.assertEqual(correct_table(out), out)

    def test_multiple_blocks_are_merged_with_a_warning(self):
        result = repair_with_audit("| A |\n|---|\n| 1 |\n\n| B |\n| 2 |")
        self.assertIn("multiple_table_blocks_merged", rules(result))
        self.assertEqual(result.markdown.count("\n"), 4)          # header, delimiter, 3 more rows

    def test_delimiter_like_row_is_kept_with_a_warning(self):
        result = repair_with_audit("| A | B |\n|---|---|\n| - | - |\n| x | y |")
        self.assertIn("delimiter_like_row_kept_as_data", rules(result))
        self.assertIn("| - | - |", result.markdown)


class NoTableTests(unittest.TestCase):
    def test_text_without_table_is_returned_unchanged(self):
        result = repair_with_audit("Sorry, I cannot produce a table.")
        self.assertEqual(result.markdown, "Sorry, I cannot produce a table.")
        self.assertEqual(result.status, "no_table")
        self.assertFalse(result.changed)
        self.assertEqual(rules(result), ["no_table_found"])

    def test_none_and_nan_give_empty_string(self):
        self.assertEqual(correct_table(None), "")
        self.assertEqual(correct_table(float("nan")), "")


class PhaseOneDoesNotOverReachTests(unittest.TestCase):
    """Phase 1 must NOT remove or rewrite anything beyond formatting. These tests guard that promise."""
    TABLE = ("| 0 | 1 | 2 |\n|---|---|---|\n"
             "| Cash |  | 5 |\n"
             "| Cash |  | 5 |\n"            # adjacent exact duplicate
             "|  |  |  |\n"                 # all-empty row
             "| Loans |  | (7) |\n"
             "| Total | 7.965,250,332 | 1,568,487560 |")

    def test_nothing_is_removed_or_rewritten(self):
        result = repair_with_audit(self.TABLE)
        lines = result.markdown.split("\n")
        self.assertEqual(len(lines), 2 + 5)                       # header + delimiter + 5 body rows (all kept)
        self.assertEqual(lines[0], "| 0 | 1 | 2 |")               # placeholder header untouched
        self.assertIn("| Loans |  | (7) |", lines)                # brackets kept
        self.assertIn("7.965,250,332", result.markdown)           # dot/comma format NOT 'fixed' yet
        self.assertIn("1,568,487560", result.markdown)            # missing comma NOT inserted

    def test_diagnostics_report_what_later_rules_will_have_to_decide(self):
        d = repair_with_audit(self.TABLE).diagnostics
        self.assertEqual(d["all_empty_rows"], [3])                # row 0 is the header
        self.assertEqual(d["all_empty_columns"], [])              # column 1 has a value in the last row
        self.assertEqual(d["adjacent_exact_duplicate_rows"], [2])
        self.assertTrue(d["integer_placeholder_header"])

    def test_diagnostics_detect_a_column_that_is_empty_everywhere(self):
        d = repair_with_audit("| A |  | C |\n|---|---|---|\n| 1 |  | 3 |").diagnostics
        self.assertEqual(d["all_empty_columns"], [1])
        self.assertFalse(d["integer_placeholder_header"])


class InvariantTests(unittest.TestCase):
    def test_financial_characters_identical_before_and_after(self):
        text = "|  A |\u00a0B |\n|---|---|\n| ( 1,234 ) |\u200b-5 |\n| \u22127.5% | (\u2013) |"
        out = correct_table(text)
        self.assertEqual(financial_signature(out.replace("| --- | --- |", "")),
                         financial_signature(text.replace("|---|---|", "")))

    def test_unsafe_edit_is_caught_and_input_returned_unchanged(self):
        original = "| A |\n|---|\n| 1 |"
        with mock.patch("table_repair.pipeline.clean_cell", side_effect=lambda t, c: (t.replace("1", "7"), ["bad"])):
            result = repair_with_audit(original)
        self.assertEqual(result.status, "invariant_failed")
        self.assertEqual(result.markdown, original)
        self.assertIn("invariant_failed", rules(result))

    def test_output_is_rectangular(self):
        out = correct_table("| A | B | C |\n|---|---|---|\n| 1 |\n| 1 | 2 | 3 | 4 |")
        widths = {line.count(" | ") for line in out.split("\n") if not line.startswith("| ---")}
        self.assertEqual(len(widths), 1)

    def test_idempotent(self):
        samples = [MESSY, "A | B\n--- | ---\n1 | 2", "| A |\n|---|\n| 1 | 2 | 3 |", "| a \\| b |\n|---|\n| 1 |",
                   PhaseOneDoesNotOverReachTests.TABLE, "plain text", ""]
        for sample in samples:
            once = correct_table(sample)
            self.assertEqual(correct_table(once), once, sample)


class SwitchTests(unittest.TestCase):
    def test_switch_names(self):
        self.assertEqual(set(RepairConfig.switch_names()),
                         {"remove_invisible_chars", "convert_unicode_spaces", "collapse_whitespace",
                          "pad_short_rows", "keep_delimiter_alignment", "audit_cell_edits",
                          "promote_header", "consolidate_header", "merge_columns", "collapse_rows"})

    def test_pad_short_rows_off_leaves_ragged_rows(self):
        out = repair_with_audit(MESSY, DEFAULT_CONFIG.with_changes(pad_short_rows=False)).markdown
        self.assertIn("| Loans | 2,000 |\n", out + "\n")
        self.assertNotIn("| Loans | 2,000 |  |", out)

    def test_keep_delimiter_alignment_off_gives_plain_delimiters(self):
        out = correct_table_with(MESSY, keep_delimiter_alignment=False)
        self.assertIn("| --- | --- | --- |", out)

    def test_audit_cell_edits_gives_one_entry_per_edited_cell(self):
        result = repair_with_audit("|  A |\n|---|\n|  1  |", DEFAULT_CONFIG.with_changes(audit_cell_edits=True))
        self.assertEqual(rules(result).count("cell_text_cleaned"), 2)


def correct_table_with(text, **changes):
    return repair_with_audit(text, DEFAULT_CONFIG.with_changes(**changes)).markdown


if __name__ == "__main__":
    unittest.main()
