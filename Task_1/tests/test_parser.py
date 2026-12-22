"""Parser tests: structure only, no text editing."""
import unittest

from table_repair.parser import (alignment_of, coerce_to_text, is_delimiter_line, parse_markdown_table,
                                 split_row)


class SplitRowTests(unittest.TestCase):
    def test_normal_row_keeps_padding_and_reports_pipes(self):
        cells, lead, trail = split_row("|  a | b  |")
        self.assertEqual(cells, ["  a ", " b  "])
        self.assertTrue(lead and trail)

    def test_missing_outer_pipes(self):
        cells, lead, trail = split_row("a | b")
        self.assertEqual(cells, ["a ", " b"])
        self.assertFalse(lead or trail)

    def test_escaped_pipe_stays_in_cell_and_is_unescaped(self):
        cells, _, _ = split_row(r"| a \| b | c |")
        self.assertEqual(cells, [" a | b ", " c "])

    def test_escaped_pipe_at_end_is_not_a_closing_pipe(self):
        cells, lead, trail = split_row(r"| a | b \|")
        self.assertEqual(len(cells), 2)
        self.assertFalse(trail)

    def test_adjacent_pipes_make_an_empty_cell(self):
        cells, _, _ = split_row("| a || b |")
        self.assertEqual([c.strip() for c in cells], ["a", "", "b"])

    def test_empty_cell_at_the_end(self):
        cells, _, trail = split_row("| a |  |")
        self.assertEqual([c.strip() for c in cells], ["a", ""])
        self.assertTrue(trail)


class DelimiterTests(unittest.TestCase):
    def test_delimiter_line_detection(self):
        for line in ("|---|---|", "|:--|--:|", "--- | ---", "| :---: | --- |", "|---|--- "):
            self.assertTrue(is_delimiter_line(line), line)
        for line in ("| a | b |", "| 1 | - |x", "||", "|  |  |"):
            self.assertFalse(is_delimiter_line(line), line)

    def test_alignment(self):
        self.assertEqual([alignment_of(c) for c in (":---", "---:", ":---:", "---", " :-- ", "abc")],
                         ["left", "right", "center", "none", "left", "none"])


class ParseTableTests(unittest.TestCase):
    def test_basic_table(self):
        parsed = parse_markdown_table("| A | B |\n|---|---|\n| 1 | 2 |")
        self.assertEqual(len(parsed.rows), 2)                       # header + one body row
        self.assertIsNotNone(parsed.delimiter)
        self.assertEqual(parsed.delimiter_alignments, ["none", "none"])
        self.assertEqual(parsed.n_table_lines, 3)
        self.assertEqual(parsed.n_blocks, 1)
        self.assertEqual(parsed.rows[1].line_number, 3)

    def test_delimiter_only_recognised_as_second_table_line(self):
        parsed = parse_markdown_table("| A | B |\n| 1 | 2 |\n|---|---|")
        self.assertIsNone(parsed.delimiter)
        self.assertEqual(len(parsed.rows), 3)
        self.assertEqual(parsed.delimiter_like_data_rows, [2])      # kept as data, reported

    def test_dash_cells_row_is_kept_as_data(self):
        parsed = parse_markdown_table("| A | B |\n|---|---|\n| - | - |\n| x | y |")
        self.assertEqual(len(parsed.rows), 3)
        self.assertEqual(parsed.delimiter_like_data_rows, [1])

    def test_missing_delimiter_row(self):
        parsed = parse_markdown_table("| A | B |\n| 1 | 2 |")
        self.assertIsNone(parsed.delimiter)
        self.assertEqual(len(parsed.rows), 2)

    def test_prose_and_code_fences_are_ignored_but_recorded(self):
        parsed = parse_markdown_table("Here it is:\n```markdown\n| A |\n|---|\n| 1 |\n```\nThanks")
        self.assertEqual(len(parsed.rows), 2)
        self.assertEqual([text for _, text in parsed.ignored_lines], ["Here it is:", "```markdown", "```", "Thanks"])
        self.assertEqual([n for n, _ in parsed.ignored_lines], [1, 2, 6, 7])

    def test_blank_lines_are_skipped_and_blocks_counted(self):
        parsed = parse_markdown_table("| A |\n|---|\n| 1 |\n\n| B |\n| 2 |")
        self.assertEqual(parsed.n_blocks, 2)
        self.assertEqual([r.cells[0].strip() for r in parsed.rows], ["A", "1", "B", "2"])

    def test_windows_line_endings(self):
        parsed = parse_markdown_table("| A |\r\n|---|\r\n| 1 |")
        self.assertEqual(len(parsed.rows), 2)

    def test_ragged_rows_are_not_padded(self):
        parsed = parse_markdown_table("| A | B | C |\n|---|---|---|\n| 1 |\n| 1 | 2 | 3 | 4 |")
        self.assertEqual([len(r.cells) for r in parsed.rows], [3, 1, 4])

    def test_no_table(self):
        for text in ("", "just text", "   \n  "):
            self.assertEqual(parse_markdown_table(text).rows, [])

    def test_single_line_table(self):
        parsed = parse_markdown_table("| only header |")
        self.assertEqual(len(parsed.rows), 1)
        self.assertIsNone(parsed.delimiter)


class CoerceTests(unittest.TestCase):
    def test_coerce_to_text(self):
        self.assertEqual(coerce_to_text(None), "")
        self.assertEqual(coerce_to_text(float("nan")), "")
        self.assertEqual(coerce_to_text(5), "5")
        self.assertEqual(coerce_to_text("x"), "x")


if __name__ == "__main__":
    unittest.main()
