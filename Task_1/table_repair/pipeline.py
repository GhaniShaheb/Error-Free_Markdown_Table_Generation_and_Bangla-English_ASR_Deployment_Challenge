"""Tier A cleaning and financial invariant, followed by audited Tier B projections."""
from .structure import structure
import json
from collections import Counter
from dataclasses import dataclass
from typing import List

from .audit import AuditLog
from .cleaning import clean_cell, financial_signature
from .config import DEFAULT_CONFIG, RepairConfig
from .diagnostics import describe_structure
from .parser import coerce_to_text, parse_markdown_table
from .renderer import render_delimiter_row, render_table


@dataclass
class RepairResult:
    markdown: str          # the repaired table (or the unchanged input if nothing could be done)
    audit: List[dict]      # every change / warning, in order
    diagnostics: dict      # observations about the structure (nothing was changed because of them)
    changed: bool          # markdown != input text
    status: str            # "ok" | "no_table" | "invariant_failed"


def _rows_signature(rows) -> str:
    return "".join(financial_signature(cell) for row in rows for cell in row)


def repair_with_audit(raw_response, config: RepairConfig = DEFAULT_CONFIG) -> RepairResult:
    """Repair one table and return the result together with the audit log and diagnostics."""
    audit = AuditLog(config.audit_text_limit)
    text = coerce_to_text(raw_response)
    parsed = parse_markdown_table(text)

    # ---- No table at all: nothing to repair, return the input unchanged ----
    if not parsed.rows:
        audit.add("no_table_found", "A", "warning", "whole input",
                  note="No line contains a table pipe; the input was returned unchanged.")
        return RepairResult(text, audit.to_list(), {"n_table_lines": 0, "n_rows": 0}, False, "no_table")

    # ---- Surrounding text is not part of the table: log every removed line ----
    for line_number, line_text in parsed.ignored_lines:
        audit.add("surrounding_text_removed", "A", "removed", f"line {line_number}", before=line_text,
                  note="Non-table line (prose or code fence) outside the table.")

    # ---- Warnings about things we noticed but deliberately do NOT change in Phase 1 ----
    if parsed.n_blocks > 1:
        audit.add("multiple_table_blocks_merged", "A", "warning", "whole input",
                  note=f"{parsed.n_blocks} separate table blocks were read as ONE table (row order kept).")
    for row_index in parsed.delimiter_like_data_rows:
        source = parsed.rows[row_index]
        audit.add("delimiter_like_row_kept_as_data", "A", "warning", f"row {row_index} (line {source.line_number})",
                  before=source.raw_line,
                  note="Looks like a delimiter row but is not the 2nd table line, so it was kept as a data row.")

    # ---- Safe cell cleaning ----
    cleaned_rows: List[List[str]] = []
    rule_counts: Counter = Counter()
    for row_index, source in enumerate(parsed.rows):
        new_cells = []
        for col_index, cell in enumerate(source.cells):
            cleaned, applied = clean_cell(cell, config)
            for rule in applied:
                rule_counts[rule] += 1
            if applied and config.audit_cell_edits:
                audit.add("cell_text_cleaned", "A", "modified", f"row {row_index}, col {col_index}",
                          before=cell, after=cleaned, note=", ".join(applied))
            new_cells.append(cleaned)
        cleaned_rows.append(new_cells)
    if rule_counts:
        audit.add("cell_text_cleaned_summary", "A", "modified", "all cells",
                  note=json.dumps(dict(rule_counts), sort_keys=True) + " (counts of edited cells per rule)")

    rows_without_outer_pipes = [i for i, r in enumerate(parsed.rows) if not (r.had_leading_pipe and r.had_trailing_pipe)]
    if rows_without_outer_pipes:
        audit.add("outer_pipes_added", "A", "modified", f"{len(rows_without_outer_pipes)} row(s)",
                  note=f"Rows missing a leading/trailing pipe (first row indexes: {rows_without_outer_pipes[:10]}).")

    # ---- Observe the structure BEFORE padding (nothing is changed because of it) ----
    diagnostics = describe_structure(parsed, cleaned_rows)

    # ---- Pad short rows with EMPTY cells (never invents a value) ----
    final_width = max(len(row) for row in cleaned_rows)
    if config.pad_short_rows:
        for row_index, row in enumerate(cleaned_rows):
            missing = final_width - len(row)
            if missing > 0:
                label = "row 0 (header)" if row_index == 0 else f"row {row_index}"
                audit.add("short_row_padded", "A", "modified", f"{label} (line {parsed.rows[row_index].line_number})",
                          note=f"{len(row)} -> {final_width} cells; appended {missing} EMPTY cell(s). No value was invented.")
                row.extend([""] * missing)

    # ---- Rebuild the delimiter row at the header's width ----
    header_width = len(cleaned_rows[0])
    source_alignments = parsed.delimiter_alignments if config.keep_delimiter_alignment else []
    alignments = [source_alignments[j] if j < len(source_alignments) else "none" for j in range(header_width)]
    delimiter_text = render_delimiter_row(alignments)
    if parsed.delimiter is None:
        audit.add("delimiter_row_added", "A", "added", "after row 0", before="(no delimiter row in the source)",
                  after=delimiter_text, note="Markdown requires a delimiter row under the header.")
    elif parsed.delimiter_alignments != alignments:
        audit.add("delimiter_row_regenerated", "A", "modified", f"line {parsed.delimiter.line_number}",
                  before=parsed.delimiter.raw_line, after=delimiter_text,
                  note="Width and/or alignment markers differ from the source delimiter row.")

    # ---- Safety check: no financial character may have changed ----
    if _rows_signature(cleaned_rows) != _rows_signature([source.cells for source in parsed.rows]):
        audit.add("invariant_failed", "A", "warning", "whole input",
                  note="Digits/signs/brackets differed after cleaning. The input was returned unchanged.")
        return RepairResult(text, audit.to_list(), diagnostics, False, "invariant_failed")

    if parsed.n_blocks == 1 and not parsed.delimiter_like_data_rows and len({len(r.cells) for r in parsed.rows}) == 1:
        cleaned_rows, alignments = structure(cleaned_rows, alignments, config, audit)
    markdown = render_table(cleaned_rows, alignments)
    return RepairResult(markdown, audit.to_list(), diagnostics, markdown != text, "ok")


def correct_table(raw_response):
    """THE correction function: exactly one parameter, returns the corrected Markdown table.
    It sees only `raw_response`; it has no access to any reference answer."""
    return repair_with_audit(raw_response).markdown
