"""
OBSERVATIONS about the table's structure. Nothing here changes the table.
They give us the evidence needed to decide, in a later phase, whether e.g. all-empty rows/columns
are structural artefacts or legitimate parts of the statement.
"""
from collections import Counter
from typing import List

from .parser import ParsedTable


def describe_structure(parsed: ParsedTable, cleaned_rows: List[List[str]]) -> dict:
    """Describe the table after safe cell cleaning but BEFORE any padding."""
    if not cleaned_rows:
        return {"n_table_lines": parsed.n_table_lines, "n_rows": 0}

    widths = Counter(len(row) for row in cleaned_rows)
    max_width = max(widths)
    header = cleaned_rows[0]
    return {
        "n_table_lines": parsed.n_table_lines,
        "n_rows": len(cleaned_rows),                      # header + body rows, delimiter excluded
        "n_blocks": parsed.n_blocks,
        "n_ignored_lines": len(parsed.ignored_lines),
        "delimiter_in_source": parsed.delimiter is not None,
        "delimiter_like_data_rows": list(parsed.delimiter_like_data_rows),
        "row_width_counts": {str(width): count for width, count in sorted(widths.items())},
        "max_width": max_width,
        "n_short_rows": sum(1 for row in cleaned_rows if len(row) < max_width),
        "n_rows_missing_outer_pipes": sum(1 for r in parsed.rows if not (r.had_leading_pipe and r.had_trailing_pipe)),
        "integer_placeholder_header": header == [str(i) for i in range(len(header))],
        # 0-based row indexes (0 = header)
        "all_empty_rows": [i for i, row in enumerate(cleaned_rows) if all(cell == "" for cell in row)],
        "all_empty_columns": [j for j in range(max_width)
                              if all(j >= len(row) or row[j] == "" for row in cleaned_rows)],
        # index of the SECOND row of each adjacent, identical, non-empty pair (after safe cleaning)
        "adjacent_exact_duplicate_rows": [i for i in range(1, len(cleaned_rows))
                                          if cleaned_rows[i] == cleaned_rows[i - 1] and any(cleaned_rows[i])],
    }
