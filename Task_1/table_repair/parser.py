"""
Tolerant Markdown-table PARSER. It only reads structure; it never edits text.

Rules (kept identical to the evaluator so both tools see the same table):
  * A TABLE LINE is a line with at least one unescaped '|'. Blank lines are skipped.
  * Non-blank lines WITHOUT a pipe (prose, code fences) are 'ignored lines'; they are recorded so the
    pipeline can log their removal.
  * The DELIMITER ROW (|---|---|, colons allowed) is recognised only as the 2nd table line (GitHub rule).
    A delimiter-LOOKING line anywhere else is kept as an ordinary data row and reported.
  * Cells are split on unescaped pipes; '\\|' becomes a literal '|' inside the cell.
  * Rows are NOT padded here, so ragged rows stay ragged.
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")
DELIMITER_LINE = re.compile(r"^[\s|:\-]+$")      # only | - : and spaces
DELIMITER_CELL = re.compile(r"^:?-+:?$")         # one well-formed delimiter cell, e.g. ---  :--  --:  :-:


@dataclass
class SourceRow:
    line_number: int            # 1-based line number in the input text
    cells: List[str]            # cell texts exactly as written (padding NOT yet removed)
    had_leading_pipe: bool
    had_trailing_pipe: bool
    raw_line: str               # the original line (kept for the audit log)


@dataclass
class ParsedTable:
    rows: List[SourceRow] = field(default_factory=list)            # header + body rows (delimiter row excluded)
    delimiter: Optional[SourceRow] = None                           # the delimiter row if the source had one
    delimiter_alignments: List[str] = field(default_factory=list)   # 'none' | 'left' | 'right' | 'center' per column
    delimiter_like_data_rows: List[int] = field(default_factory=list)  # indexes in `rows` that look like a delimiter
    ignored_lines: List[Tuple[int, str]] = field(default_factory=list)  # (line_number, text) of non-table lines
    n_table_lines: int = 0
    n_blocks: int = 0           # groups of consecutive table lines


def coerce_to_text(value) -> str:
    """None / NaN -> '' ; anything else -> str(value)."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:     # NaN is the only value not equal to itself
        return ""
    return value if isinstance(value, str) else str(value)


def is_delimiter_line(line: str) -> bool:
    """True for |---|---|, |:--|--:|, '--- | ---' ... (must contain a dash and only | - : and spaces)."""
    body = line.strip()
    return "-" in body and DELIMITER_LINE.match(body) is not None


def split_row(line: str) -> Tuple[List[str], bool, bool]:
    """Split one table line. Returns (cells, had_leading_pipe, had_trailing_pipe)."""
    body = line.strip()
    had_leading = body.startswith("|")
    if had_leading:
        body = body[1:]
    had_trailing = body.endswith("|") and not body.endswith("\\|")
    if had_trailing:
        body = body[:-1]
    cells = [cell.replace("\\|", "|") for cell in UNESCAPED_PIPE.split(body)]
    return cells, had_leading, had_trailing


def alignment_of(delimiter_cell: str) -> str:
    """':---' -> left, '---:' -> right, ':---:' -> center, anything else -> none."""
    cell = delimiter_cell.strip()
    if not DELIMITER_CELL.match(cell):
        return "none"
    starts, ends = cell.startswith(":"), cell.endswith(":")
    if starts and ends:
        return "center"
    if starts:
        return "left"
    if ends:
        return "right"
    return "none"


def parse_markdown_table(text: str) -> ParsedTable:
    """Parse text into a ParsedTable. Never raises for odd input; a text with no table gives rows == []."""
    parsed = ParsedTable()
    previous_table_line = None
    for index, line in enumerate(text.replace("\r\n", "\n").replace("\r", "\n").split("\n")):
        line_number = index + 1
        stripped = line.strip()
        if not stripped:
            continue
        if not UNESCAPED_PIPE.search(stripped):
            parsed.ignored_lines.append((line_number, stripped))
            continue

        parsed.n_table_lines += 1
        if previous_table_line is None or line_number != previous_table_line + 1:
            parsed.n_blocks += 1
        previous_table_line = line_number

        cells, had_leading, had_trailing = split_row(line)
        source_row = SourceRow(line_number, cells, had_leading, had_trailing, line.rstrip())

        if parsed.n_table_lines == 2 and is_delimiter_line(stripped):
            parsed.delimiter = source_row
            parsed.delimiter_alignments = [alignment_of(cell) for cell in cells]
            continue
        if parsed.n_table_lines > 2 and is_delimiter_line(stripped):
            parsed.delimiter_like_data_rows.append(len(parsed.rows))
        parsed.rows.append(source_row)
    return parsed
