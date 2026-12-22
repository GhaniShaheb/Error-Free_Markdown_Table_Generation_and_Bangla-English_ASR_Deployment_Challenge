"""Renderer tests: canonical layout."""
import unittest

from table_repair.parser import parse_markdown_table
from table_repair.renderer import escape_cell, render_delimiter_row, render_row, render_table


class RendererTests(unittest.TestCase):
    def test_row_and_empty_cell(self):
        self.assertEqual(render_row(["a", "", "c"]), "| a |  | c |")

    def test_pipe_is_escaped(self):
        self.assertEqual(escape_cell("a|b"), "a\\|b")
        self.assertEqual(render_row(["a|b"]), "| a\\|b |")

    def test_delimiter_alignments(self):
        self.assertEqual(render_delimiter_row(["none", "left", "right", "center"]),
                         "| --- | :--- | ---: | :---: |")

    def test_full_table(self):
        text = render_table([["A", "B"], ["1", ""]], ["none", "right"])
        self.assertEqual(text, "| A | B |\n| --- | ---: |\n| 1 |  |")

    def test_header_only_table(self):
        self.assertEqual(render_table([["A"]], ["none"]), "| A |\n| --- |")

    def test_no_trailing_newline(self):
        self.assertFalse(render_table([["A"]], ["none"]).endswith("\n"))

    def test_render_then_parse_round_trip(self):
        rows = [["Item", "Note"], ["a|b", ""], ["", "(1,234)"]]
        parsed = parse_markdown_table(render_table(rows, ["left", "none"]))
        round_tripped = [[c.strip() for c in r.cells] for r in parsed.rows]
        self.assertEqual(round_tripped, rows)
        self.assertEqual(parsed.delimiter_alignments, ["left", "none"])


if __name__ == "__main__":
    unittest.main()
