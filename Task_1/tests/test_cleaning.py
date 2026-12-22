"""Cleaning tests: only whitespace / invisible characters may change. Financial characters never."""
import unittest

from table_repair.cleaning import clean_cell, financial_signature
from table_repair.config import DEFAULT_CONFIG


def clean(text, config=DEFAULT_CONFIG):
    return clean_cell(text, config)[0]


class WhitespaceTests(unittest.TestCase):
    def test_trim_and_collapse(self):
        self.assertEqual(clean("  a   b \t c  "), "a b c")

    def test_non_breaking_and_thin_space_become_normal_space(self):
        self.assertEqual(clean("a\u00a0b\u2009c"), "a b c")

    def test_zero_width_space_and_bom_removed(self):
        self.assertEqual(clean("\u200b12\ufeff3"), "123")

    def test_zero_width_joiners_are_preserved(self):
        text = "\u0995\u200d\u09b7 \u200c"      # Bangla text with ZWJ / ZWNJ
        self.assertIn("\u200d", clean(text))
        self.assertIn("\u200c", clean("\u0995\u200c\u09b7"))

    def test_internal_single_spaces_are_kept(self):
        self.assertEqual(clean("( 1,234 )"), "( 1,234 )")      # not our job to remove them (a later numeric rule)
        self.assertEqual(clean("12 345"), "12 345")

    def test_markup_and_letters_untouched(self):
        self.assertEqual(clean("  **Assets**  "), "**Assets**")
        self.assertEqual(clean("Property,plantand equipment"), "Property,plantand equipment")

    def test_bangla_text_untouched(self):
        self.assertEqual(clean(" \u09ac\u09be\u0982\u09b2\u09be  \u09aa\u09be\u09a0 "), "\u09ac\u09be\u0982\u09b2\u09be \u09aa\u09be\u09a0")

    def test_idempotent(self):
        for text in ("  a   b ", "\u00a0x\u200b ", "( 1 )", "", "   "):
            once = clean(text)
            self.assertEqual(clean(once), once)

    def test_applied_rule_names(self):
        self.assertEqual(clean_cell("\u200ba\u00a0 b ", DEFAULT_CONFIG)[1],
                         ["invisible_chars_removed", "unicode_spaces_converted", "whitespace_collapsed"])
        self.assertEqual(clean_cell("clean", DEFAULT_CONFIG)[1], [])


class FinancialValuesTests(unittest.TestCase):
    SAMPLES = ["(1,234)", "\u22125", "-12.5", "( 1,234 )", "12 345", "1.234,56", "0.5%", "-", "(\u2013)",
               "1.312.345", "(1.573,773)", "1,568,487560", "[7]", "+3", "\u2014", "  (1,000)  ", "\u00a0(2,000)\u00a0"]

    def test_digits_signs_brackets_survive_every_cleaning_rule(self):
        for text in self.SAMPLES:
            self.assertEqual(financial_signature(clean(text)), financial_signature(text), text)

    def test_no_financial_character_is_added_or_dropped_even_with_odd_spacing(self):
        text = "\u200b (\u00a01,234\t) \ufeff"
        self.assertEqual(clean(text), "( 1,234 )")
        self.assertEqual(financial_signature(clean(text)), "(1,234)")


class SwitchTests(unittest.TestCase):
    def test_each_rule_can_be_disabled_independently(self):
        off = DEFAULT_CONFIG.with_changes
        self.assertEqual(clean("  a   b  ", off(collapse_whitespace=False)), "  a   b  ")
        self.assertEqual(clean("a\u00a0b", off(convert_unicode_spaces=False, collapse_whitespace=False)), "a\u00a0b")
        self.assertEqual(clean("a\u200bb", off(remove_invisible_chars=False)), "a\u200bb")
        # unicode-space conversion off, collapse on: NBSP is left alone (collapse only handles ASCII whitespace)
        self.assertEqual(clean(" a\u00a0b ", off(convert_unicode_spaces=False)), "a\u00a0b")

    def test_unknown_switch_name_is_rejected(self):
        with self.assertRaises(TypeError):
            DEFAULT_CONFIG.with_changes(not_a_rule=True)


if __name__ == "__main__":
    unittest.main()
