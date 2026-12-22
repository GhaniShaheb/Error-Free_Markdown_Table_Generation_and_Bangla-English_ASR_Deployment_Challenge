"""Canonical Markdown rendering: one consistent, valid layout regardless of how the input was formatted."""
from typing import List, Sequence

_DELIMITER_TEXT = {"none": "---", "left": ":---", "right": "---:", "center": ":---:"}


def escape_cell(text: str) -> str:
    """A literal '|' inside a cell must be written as '\\|' so it is not read as a column separator."""
    return text.replace("|", "\\|")


def render_row(cells: Sequence[str]) -> str:
    """| a | b |   (an empty cell is rendered as two spaces between its pipes)."""
    return "| " + " | ".join(escape_cell(cell) for cell in cells) + " |"


def render_delimiter_row(alignments: Sequence[str]) -> str:
    return "| " + " | ".join(_DELIMITER_TEXT.get(a, "---") for a in alignments) + " |"


def render_table(rows: List[List[str]], alignments: Sequence[str]) -> str:
    """Header row, delimiter row, then body rows. Lines are joined with '\\n' (no trailing newline)."""
    lines = [render_row(rows[0]), render_delimiter_row(alignments)]
    lines.extend(render_row(row) for row in rows[1:])
    return "\n".join(lines)
