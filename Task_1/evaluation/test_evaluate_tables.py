"""
Tests for evaluate_tables.py using small, hand-built Markdown tables.
Every expected number below was worked out by hand (the arithmetic is shown in the comments).

Run:   python test_evaluate_tables.py        (or: python -m unittest -v test_evaluate_tables)
No extra libraries are needed beyond pandas.
"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import evaluate_tables as ev

# Reference used by many tests: 4 cells -> (0,0)=H1  (0,1)=H2  (1,0)=a  (1,1)="b c"
REF_A = "| H1 | H2 |\n|---|---|\n| a | b c |"


class CellScoringTests(unittest.TestCase):

    def test_identical_tables_score_one(self):
        result = ev.evaluate_pair(REF_A, REF_A)
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["cells_compared"], 4)
        self.assertEqual(result["missing_cells"], 0)
        self.assertEqual(result["extra_cells"], 0)

    def test_partial_token_overlap(self):
        # Cell "b c" vs "b d": tokens {b,c} and {b,d} -> intersection 1, union 3 -> 1/3.
        # Table score = (1 + 1 + 1 + 1/3) / 4 = 0.8333...
        pred = "| H1 | H2 |\n|---|---|\n| a | b d |"
        self.assertAlmostEqual(ev.evaluate_pair(pred, REF_A)["score"], (3 + 1 / 3) / 4)

    def test_jaccard_function_directly(self):
        self.assertEqual(ev.jaccard(frozenset({"a", "b", "c"}), frozenset({"a", "b", "d"})), 0.5)  # 2/4
        self.assertEqual(ev.jaccard(frozenset(), frozenset()), 1.0)       # both empty -> agree
        self.assertEqual(ev.jaccard(frozenset({"a"}), frozenset()), 0.0)  # one empty -> 0

    def test_completely_wrong_cell_scores_zero(self):
        pred = "| H1 | H2 |\n|---|---|\n| a | zzz |"       # (1,1): {zzz} vs {b,c} -> 0
        self.assertAlmostEqual(ev.evaluate_pair(pred, REF_A)["score"], 3 / 4)


class MissingAndExtraTests(unittest.TestCase):

    def test_missing_cell_counts_as_zero(self):
        pred = "| H1 | H2 |\n|---|---|\n| a |"            # cell (1,1) is missing
        result = ev.evaluate_pair(pred, REF_A)
        self.assertEqual(result["missing_cells"], 1)
        self.assertEqual(result["cells_compared"], 4)     # the missing position still counts
        self.assertAlmostEqual(result["score"], 3 / 4)
        self.assertEqual((result["pred_cells"], result["ref_cells"]), (3, 4))

    def test_extra_cell_counts_as_zero(self):
        pred = "| H1 | H2 |\n|---|---|\n| a | b c | z |"   # extra cell at (1,2)
        result = ev.evaluate_pair(pred, REF_A)
        self.assertEqual(result["extra_cells"], 1)
        self.assertEqual(result["cells_compared"], 5)
        self.assertAlmostEqual(result["score"], 4 / 5)

    def test_extra_row(self):
        pred = REF_A + "\n| x | y |"
        result = ev.evaluate_pair(pred, REF_A)
        self.assertEqual(result["extra_cells"], 2)
        self.assertEqual(result["row_count_diff"], 1)
        self.assertAlmostEqual(result["score"], 4 / 6)

    def test_missing_row(self):
        pred = "| H1 | H2 |\n|---|---|"                     # data row absent
        result = ev.evaluate_pair(pred, REF_A)
        self.assertEqual(result["missing_cells"], 2)
        self.assertEqual(result["row_count_diff"], -1)
        self.assertAlmostEqual(result["score"], 2 / 4)

    def test_row_shift_is_punished_by_position_matching_but_not_by_bag_of_cells(self):
        # The prediction has ONE extra title row on top, so every later row moves down by one.
        ref = "| H1 | H2 |\n|---|---|\n| a | b |\n| c | d |"
        pred = "| 0 | 1 |\n|---|---|\n| H1 | H2 |\n| a | b |\n| c | d |"
        result = ev.evaluate_pair(pred, ref)
        # Positional: every compared pair differs (0 vs H1, 1 vs H2, H1 vs a, ...), plus 2 extra cells.
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["cells_compared"], 8)
        # Bag of cells: pred {0,1,H1,H2,a,b,c,d}, ref {H1,H2,a,b,c,d} -> 6 / 8 = 0.75
        self.assertAlmostEqual(result["bag_of_cells_jaccard"], 0.75)


class EmptyCellTests(unittest.TestCase):
    REF_EMPTY = "| A | B |\n|---|---|\n| 1 | |"             # cells: A, B, 1, (empty)

    def test_empty_equals_empty_is_a_match_but_is_counted(self):
        result = ev.evaluate_pair(self.REF_EMPTY, self.REF_EMPTY)
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["both_empty_cells"], 1)
        self.assertEqual(result["score_excluding_empty_matches"], 1.0)   # 3 / 3

    def test_empty_versus_non_empty_is_zero(self):
        pred = "| A | B |\n|---|---|\n| 1 | x |"
        result = ev.evaluate_pair(pred, self.REF_EMPTY)
        self.assertEqual(result["empty_vs_nonempty_cells"], 1)
        self.assertAlmostEqual(result["score"], 3 / 4)
        self.assertAlmostEqual(result["score_excluding_empty_matches"], 3 / 4)

    def test_empty_matches_inflate_the_plain_score(self):
        # Reference: 1 real cell + 3 empty cells. Prediction gets the real cell WRONG but keeps the empties.
        ref = "| A | |\n|---|---|\n| | |"
        pred = "| Z | |\n|---|---|\n| | |"
        result = ev.evaluate_pair(pred, ref)
        self.assertAlmostEqual(result["score"], 3 / 4)                    # looks good...
        self.assertAlmostEqual(result["score_excluding_empty_matches"], 0.0)   # ...but 0 of the 1 real cell


class ParsingTests(unittest.TestCase):

    def test_delimiter_style_and_alignment_colons_do_not_matter(self):
        pred = "| H1 | H2 |\n|:---|---:|\n| a | b c |"
        self.assertEqual(ev.evaluate_pair(pred, REF_A)["score"], 1.0)

    def test_missing_delimiter_row_is_not_scored(self):
        # The evaluator compares cells, not Markdown syntax validity.
        pred = "| H1 | H2 |\n| a | b c |"
        self.assertEqual(ev.evaluate_pair(pred, REF_A)["score"], 1.0)

    def test_padding_and_extra_spaces_are_ignored(self):
        pred = "|   H1|H2   |\n|-|-|\n|a|   b    c |"
        self.assertEqual(ev.evaluate_pair(pred, REF_A)["score"], 1.0)

    def test_escaped_pipe_stays_inside_one_cell(self):
        text = r"| a \| b | c |"
        rows = ev.parse_table(text).rows
        self.assertEqual(len(rows[0]), 2)
        self.assertEqual(ev.normalise_cell(rows[0][0]), "a | b")
        self.assertEqual(ev.evaluate_pair(text, text)["cells_compared"], 2)

    def test_text_around_the_table_is_ignored_but_counted(self):
        pred = "Here is the table:\n```\n" + REF_A + "\n```\nHope this helps"
        result = ev.evaluate_pair(pred, REF_A)
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["pred_ignored_lines"], 4)    # 'Here is...', two fences, 'Hope...'

    def test_windows_line_endings(self):
        self.assertEqual(ev.evaluate_pair(REF_A.replace("\n", "\r\n"), REF_A)["score"], 1.0)


class NoTableTests(unittest.TestCase):

    def test_prediction_without_a_table_scores_zero(self):
        result = ev.evaluate_pair("Sorry, I cannot do that.", REF_A)
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["missing_cells"], 4)
        self.assertEqual(result["pred_cells"], 0)
        self.assertEqual(result["pred_ignored_lines"], 1)

    def test_none_and_nan_predictions_score_zero(self):
        for missing_value in (None, float("nan"), ""):
            result = ev.evaluate_pair(missing_value, REF_A)
            self.assertEqual(result["score"], 0.0)
            self.assertEqual(result["missing_cells"], 4)

    def test_nothing_on_either_side_gives_no_score(self):
        result = ev.evaluate_pair("just text", "")
        self.assertIsNone(result["score"])
        self.assertEqual(result["cells_compared"], 0)


class NormalisationOptionTests(unittest.TestCase):

    def test_case_is_significant_by_default(self):
        self.assertEqual(ev.evaluate_pair("| assets |", "| Assets |")["score"], 0.0)
        self.assertEqual(ev.evaluate_pair("| assets |", "| Assets |", ev.EvalConfig(ignore_case=True))["score"], 1.0)

    def test_bold_markers_are_significant_by_default(self):
        ref, pred = "| **A** | b |", "| A | b |"
        self.assertAlmostEqual(ev.evaluate_pair(pred, ref)["score"], 0.5)          # (0 + 1) / 2
        self.assertEqual(ev.evaluate_pair(pred, ref, ev.EvalConfig(strip_emphasis=True))["score"], 1.0)

    def test_losing_brackets_around_a_negative_number_is_an_error(self):
        # '(1,573)' is ONE token, so '1,573' shares nothing with it.
        self.assertEqual(ev.evaluate_pair("| 1,573 |", "| (1,573) |")["score"], 0.0)

    def test_token_sets_ignore_repetition_and_order(self):
        # Documented property of set-Jaccard: 'a a b' and 'b a' have the same token SET.
        self.assertEqual(ev.evaluate_pair("| a a b |", "| b a |")["score"], 1.0)


class AggregationTests(unittest.TestCase):

    def test_cell_weighted_versus_record_mean(self):
        # Record 1: 4 cells, all right (score 1.0). Record 2: 1 cell, wrong (score 0.0).
        # cell-weighted = 4 / 5 = 0.8 ; record-mean = (1 + 0) / 2 = 0.5
        results = ev.evaluate_dataset([REF_A, "| y |"], [REF_A, "| x |"])
        summary = ev.summarise(results)
        self.assertEqual(summary["cells_compared_total"], 5)
        self.assertAlmostEqual(summary["score_cell_weighted"], 0.8)
        self.assertAlmostEqual(summary["score_record_mean"], 0.5)

    def test_records_without_cells_are_reported_not_averaged(self):
        results = ev.evaluate_dataset([REF_A, "| y |", "text only"], [REF_A, "| x |", ""])
        summary = ev.summarise(results)
        self.assertEqual(summary["records_total"], 3)
        self.assertEqual(summary["records_scored"], 2)
        self.assertEqual(summary["records_without_any_cells"], 1)
        self.assertAlmostEqual(summary["score_record_mean"], 0.5)
        self.assertAlmostEqual(summary["score_cell_weighted"], 0.8)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            ev.evaluate_dataset([REF_A], [REF_A, REF_A])


class CommandLineTests(unittest.TestCase):

    def _run(self, argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return ev.run_cli(argv)

    def test_end_to_end_and_input_csv_is_untouched(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder) / "data.csv"
            frame = pd.DataFrame({
                "raw_response": ["| H1 |\n|---|\n| a |", "| x |"],
                "response": ["| H1 |\n|---|\n| a |", "| y |"],
                "fixed": ["| H1 |\n|---|\n| a |", "| y |"],       # a stand-in 'prediction' column
            })
            frame.to_csv(csv_path, index=False)
            bytes_before = csv_path.read_bytes()

            runs = self._run(["--csv", str(csv_path), "--pred-col", "fixed", "--label", "demo",
                              "--output-dir", str(Path(folder) / "out"), "--hide-records"])

            self.assertEqual(csv_path.read_bytes(), bytes_before)               # original not modified
            self.assertEqual(len(runs), 2)                                       # baseline + demo
            baseline_summary, demo_summary = runs[0][1], runs[1][1]
            self.assertAlmostEqual(baseline_summary["score_cell_weighted"], 2 / 3)   # 2 right of 3 cells
            self.assertAlmostEqual(demo_summary["score_cell_weighted"], 1.0)
            out = Path(folder) / "out"
            self.assertTrue((out / "evaluation_summary.json").exists())
            self.assertEqual(len(list(out.glob("evaluation_report_*.csv"))), 2)

    def test_reference_column_cannot_be_used_as_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder) / "data.csv"
            pd.DataFrame({"raw_response": ["| x |"], "response": ["| y |"]}).to_csv(csv_path, index=False)
            with self.assertRaises(SystemExit):
                self._run(["--csv", str(csv_path), "--pred-col", "response", "--output-dir", folder])


class SubsetTests(unittest.TestCase):
    """--split-csv / --subset: score only dev rows; held-out scoring is blocked without confirmation."""

    def _setup(self, folder):
        csv_path = Path(folder) / "data.csv"
        pd.DataFrame({
            "raw_response": ["| a |", "| b |", "| c |", "| d |"],
            "response":     ["| a |", "| x |", "| c |", "| y |"],
            "fixed":        ["| a |", "| x |", "| c |", "| d |"],
        }).to_csv(csv_path, index=False)
        split_path = Path(folder) / "split.csv"
        pd.DataFrame({"row_id": [0, 1, 2, 3], "split": ["dev", "dev", "heldout", "dev"]}).to_csv(split_path, index=False)
        return csv_path, split_path

    def _run(self, argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return ev.run_cli(argv)

    def test_dev_subset_scores_only_dev_rows_and_keeps_original_row_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path, split_path = self._setup(folder)
            runs = self._run(["--csv", str(csv_path), "--split-csv", str(split_path), "--subset", "dev",
                              "--pred-col", "fixed", "--label", "demo", "--output-dir", str(Path(folder) / "o"),
                              "--hide-records"])
            baseline_label, baseline_summary, baseline_results = runs[0]
            self.assertTrue(baseline_label.endswith("[dev]"))
            self.assertEqual(baseline_results["row_id"].tolist(), [0, 1, 3])          # original ids, row 2 excluded
            self.assertEqual(baseline_summary["records_total"], 3)
            self.assertAlmostEqual(baseline_summary["score_cell_weighted"], 1 / 3)    # only row 0 matches
            self.assertAlmostEqual(runs[1][1]["score_cell_weighted"], 2 / 3)          # rows 0 and 1 right, row 3 wrong

    def test_heldout_is_blocked_without_confirmation_and_allowed_with_it(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path, split_path = self._setup(folder)
            base = ["--csv", str(csv_path), "--split-csv", str(split_path), "--subset", "heldout",
                    "--output-dir", str(Path(folder) / "o"), "--hide-records"]
            with self.assertRaises(SystemExit):
                self._run(base)
            runs = self._run(base + ["--confirm-final-heldout"])
            self.assertEqual(runs[0][2]["row_id"].tolist(), [2])

    def test_split_options_must_be_used_together_and_match_the_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path, split_path = self._setup(folder)
            with self.assertRaises(SystemExit):
                self._run(["--csv", str(csv_path), "--subset", "dev", "--output-dir", str(Path(folder) / "o")])
            pd.DataFrame({"row_id": [0], "split": ["dev"]}).to_csv(split_path, index=False)
            with self.assertRaises(SystemExit):
                self._run(["--csv", str(csv_path), "--split-csv", str(split_path), "--subset", "dev",
                           "--output-dir", str(Path(folder) / "o")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
