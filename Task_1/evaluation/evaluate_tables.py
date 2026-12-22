#!/usr/bin/env python3
"""
evaluate_tables.py - cell-level Jaccard evaluation of Markdown tables (Task 1).

THIS FILE ONLY MEASURES. It contains no correction logic. The reference column
('response') is used strictly as the answer key and is never used to build a prediction.

--------------------------------------------------------------------------------
METHOD IN ONE PAGE  (see README_evaluation.md for the full explanation)
--------------------------------------------------------------------------------
The assignment says: "Use Jaccard Ratio (0..1) to measure cell-level similarity. The final
score is the average similarity over all cells." It does NOT specify tokenisation, how cells
are matched, or how missing/extra cells are treated. The choices below are MY implementation
choices, NOT officially prescribed ones.

1. PARSE   A table = every line that contains an unescaped '|'. The delimiter row (|---|---|)
            is skipped only when it is the 2nd table line (the GitHub-Markdown rule). Each line
            is split into cells on unescaped pipes. Rows are NOT padded, so short rows stay short.

2. MATCH    Cells are matched BY POSITION: cell (row i, column j) of the prediction is compared
            with cell (row i, column j) of the reference. ("Corresponding cells.")

3. SCORE    For two cells that both exist:
               tokens = set of whitespace-separated words of the normalised cell text
               cell_score = |tokens_pred AND tokens_ref| / |tokens_pred OR tokens_ref|
            Both cells empty (both token sets empty)   -> 1.0  (they agree)
            Exactly one cell empty                     -> 0.0
            Cell present in the reference only (MISSING) -> 0.0
            Cell present in the prediction only (EXTRA)  -> 0.0
            The set of positions compared is the UNION of positions in both tables, so missing
            and extra cells always count against the score and are never silently dropped.

4. TABLE    table_score = sum(cell scores) / number of positions compared.

5. DATASET  Two overall numbers are reported (the wording is ambiguous, so both are shown):
              cell-weighted : (sum of all cell scores) / (all positions)   <- literal "average over all cells"
              record-mean   : mean of the per-table scores                 <- every table weighs the same

6. NORMALISATION (default = strict): trim and collapse whitespace only. Case-sensitive.
   Markdown emphasis (**bold**) is kept as part of the text. Optional flags:
   --ignore-case, --strip-emphasis.

Extra DIAGNOSTIC columns (not the main score): score excluding empty==empty matches, and an
order-independent 'bag of cells' Jaccard that shows how much of a low score is only layout.

USAGE
  python evaluate_tables.py --csv data.csv                       # baseline: raw_response vs response
  python evaluate_tables.py --csv data.csv --pred-csv my_preds.csv --pred-col repaired_response
  python evaluate_tables.py --help
"""
import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, NamedTuple, Optional

import pandas as pd

# ------------------------------------------------------------------------------
# Configuration of the evaluation (the choices that change the score)
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalConfig:
    """Switches that change how cell text is normalised before comparison."""
    ignore_case: bool = False        # True: 'Assets' == 'assets'
    strip_emphasis: bool = False     # True: '**Assets**' == 'Assets'


DEFAULT_CONFIG = EvalConfig()

UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")      # a '|' that is not written as '\|'
DELIMITER_CHARS = re.compile(r"^[\s|:\-]+$")   # only | - : and spaces
EMPHASIS_MARKERS = re.compile(r"\*\*|__")      # only DOUBLE markers: **bold** and __bold__


# ------------------------------------------------------------------------------
# 1. Parsing
# ------------------------------------------------------------------------------


class ParsedTable(NamedTuple):
    rows: List[List[str]]    # list of rows; each row is a list of raw cell strings (not padded)
    ignored_lines: int       # non-blank lines WITHOUT a pipe (e.g. 'Here is the table:'); counted, not scored


def split_cells(line: str) -> List[str]:
    """Split one table line into cells. Outer pipes are removed; '\\|' stays inside a cell."""
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    return [cell.replace("\\|", "|") for cell in UNESCAPED_PIPE.split(body)]


def is_delimiter_row(line: str) -> bool:
    """True for lines such as |---|---| or |:--|--:| (alignment colons are allowed)."""
    return "-" in line and DELIMITER_CHARS.match(line) is not None


def parse_table(text) -> ParsedTable:
    """Turn Markdown text into rows of cells. Missing/NaN text is treated as an empty string."""
    if text is None or (isinstance(text, float) and text != text):   # None or NaN
        text = ""
    rows: List[List[str]] = []
    ignored_lines = 0
    table_lines_seen = 0
    for line in str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = line.strip()
        if not stripped:
            continue                                  # blank line
        if not UNESCAPED_PIPE.search(stripped):
            ignored_lines += 1                        # surrounding text / code fence: not a table line
            continue
        table_lines_seen += 1
        if table_lines_seen == 2 and is_delimiter_row(stripped):
            continue                                  # the delimiter row is syntax, not a cell row
        rows.append(split_cells(stripped))
    return ParsedTable(rows, ignored_lines)


# ------------------------------------------------------------------------------
# 2. Cell normalisation, tokenisation and Jaccard
# ------------------------------------------------------------------------------


def normalise_cell(cell: str, config: EvalConfig = DEFAULT_CONFIG) -> str:
    """Trim, collapse whitespace; optionally drop ** / __ markers and lower-case."""
    if config.strip_emphasis:
        cell = EMPHASIS_MARKERS.sub("", cell)
    cell = " ".join(cell.split())       # str.split() also splits on non-breaking spaces and tabs
    if config.ignore_case:
        cell = cell.lower()
    return cell


def tokenise(cell: str, config: EvalConfig = DEFAULT_CONFIG) -> frozenset:
    """Set of whitespace-separated tokens. Punctuation stays attached: '(1,573)' is ONE token."""
    return frozenset(normalise_cell(cell, config).split())


def jaccard(tokens_a: frozenset, tokens_b: frozenset) -> float:
    """|A and B| / |A or B|.  Two empty sets count as identical (1.0); one empty set gives 0.0."""
    if not tokens_a and not tokens_b:
        return 1.0
    union_size = len(tokens_a | tokens_b)
    return len(tokens_a & tokens_b) / union_size


def bag_of_cells_jaccard(pred_rows, ref_rows, config: EvalConfig = DEFAULT_CONFIG) -> Optional[float]:
    """DIAGNOSTIC: order-independent Jaccard over whole non-empty cell strings (multiset version).
    = sum(min(count_pred, count_ref)) / sum(max(count_pred, count_ref)). Ignores position entirely."""
    pred_bag, ref_bag = Counter(), Counter()
    for bag, rows in ((pred_bag, pred_rows), (ref_bag, ref_rows)):
        for row in rows:
            for cell in row:
                text = normalise_cell(cell, config)
                if text:
                    bag[text] += 1
    union_size = sum((pred_bag | ref_bag).values())      # '|' keeps the larger count
    if union_size == 0:
        return None
    return sum((pred_bag & ref_bag).values()) / union_size   # '&' keeps the smaller count


# ------------------------------------------------------------------------------
# 3. Evaluating one pair of tables
# ------------------------------------------------------------------------------


def evaluate_pair(pred_text, ref_text, config: EvalConfig = DEFAULT_CONFIG) -> dict:
    """Compare ONE predicted table with ONE reference table. Returns a dict of results."""
    pred, ref = parse_table(pred_text), parse_table(ref_text)
    counts = Counter()
    score_sum = 0.0

    n_rows = max(len(pred.rows), len(ref.rows))
    for r in range(n_rows):
        pred_row = pred.rows[r] if r < len(pred.rows) else None     # None = this row does not exist
        ref_row = ref.rows[r] if r < len(ref.rows) else None
        n_cols = max(len(pred_row) if pred_row is not None else 0,
                     len(ref_row) if ref_row is not None else 0)
        for c in range(n_cols):
            pred_cell = pred_row[c] if (pred_row is not None and c < len(pred_row)) else None
            ref_cell = ref_row[c] if (ref_row is not None and c < len(ref_row)) else None

            if pred_cell is None:        # reference has a cell here, prediction does not
                counts["missing"] += 1   # contributes 0.0
                continue
            if ref_cell is None:         # prediction has a cell here, reference does not
                counts["extra"] += 1     # contributes 0.0
                continue

            pred_tokens = tokenise(pred_cell, config)
            ref_tokens = tokenise(ref_cell, config)
            cell_score = jaccard(pred_tokens, ref_tokens)
            score_sum += cell_score
            counts["both_present"] += 1
            if not pred_tokens and not ref_tokens:
                counts["both_empty"] += 1            # agreeing empty cells (score 1.0)
            elif not pred_tokens or not ref_tokens:
                counts["one_empty"] += 1             # empty vs non-empty (score 0.0)
            if cell_score == 1.0:
                counts["identical"] += 1             # includes both-empty

    n_cells = counts["both_present"] + counts["missing"] + counts["extra"]
    both_empty = counts["both_empty"]
    non_empty_cells = n_cells - both_empty

    return {
        "score": score_sum / n_cells if n_cells else None,
        "score_excluding_empty_matches": (score_sum - both_empty) / non_empty_cells if non_empty_cells else None,
        "bag_of_cells_jaccard": bag_of_cells_jaccard(pred.rows, ref.rows, config),
        "score_sum": score_sum,
        "cells_compared": n_cells,
        "ref_cells": sum(len(row) for row in ref.rows),
        "pred_cells": sum(len(row) for row in pred.rows),
        "identical_cells": counts["identical"],
        "both_empty_cells": both_empty,
        "empty_vs_nonempty_cells": counts["one_empty"],
        "missing_cells": counts["missing"],
        "extra_cells": counts["extra"],
        "ref_rows": len(ref.rows),
        "pred_rows": len(pred.rows),
        "ref_max_cols": max((len(row) for row in ref.rows), default=0),
        "pred_max_cols": max((len(row) for row in pred.rows), default=0),
        "row_count_diff": len(pred.rows) - len(ref.rows),
        "ref_ignored_lines": ref.ignored_lines,
        "pred_ignored_lines": pred.ignored_lines,
    }


# ------------------------------------------------------------------------------
# 4. Evaluating a whole dataset
# ------------------------------------------------------------------------------


def evaluate_dataset(pred_texts, ref_texts, config: EvalConfig = DEFAULT_CONFIG, row_ids=None) -> pd.DataFrame:
    """One result row per record. pred_texts[i] is compared with ref_texts[i].
    row_ids: the ORIGINAL row ids to report (used when only a subset such as 'dev' is scored)."""
    pred_texts, ref_texts = list(pred_texts), list(ref_texts)
    if len(pred_texts) != len(ref_texts):
        raise ValueError(f"Prediction and reference lengths differ: {len(pred_texts)} vs {len(ref_texts)}")
    row_ids = list(range(len(pred_texts))) if row_ids is None else list(row_ids)
    if len(row_ids) != len(pred_texts):
        raise ValueError(f"row_ids length {len(row_ids)} does not match {len(pred_texts)} records")
    records = []
    for row_id, pred_text, ref_text in zip(row_ids, pred_texts, ref_texts):
        result = evaluate_pair(pred_text, ref_text, config)
        records.append({"row_id": row_id, **result})
    return pd.DataFrame(records)


def summarise(results: pd.DataFrame) -> dict:
    """Overall numbers for one evaluation run."""
    total_cells = int(results["cells_compared"].sum())
    total_score = float(results["score_sum"].sum())
    both_empty_total = int(results["both_empty_cells"].sum())
    non_empty_total = total_cells - both_empty_total
    scored = results["score"].dropna()

    def safe_ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else None

    return {
        "records_total": int(len(results)),
        "records_scored": int(len(scored)),
        "records_without_any_cells": int(len(results) - len(scored)),   # nothing to compare on either side
        "cells_compared_total": total_cells,
        "score_cell_weighted": safe_ratio(total_score, total_cells),
        "score_record_mean": float(scored.mean()) if len(scored) else None,
        "score_record_median": float(scored.median()) if len(scored) else None,
        "score_record_min": float(scored.min()) if len(scored) else None,
        "score_record_max": float(scored.max()) if len(scored) else None,
        "score_cell_weighted_excluding_empty_matches": safe_ratio(total_score - both_empty_total, non_empty_total),
        "bag_of_cells_jaccard_record_mean": (float(results["bag_of_cells_jaccard"].mean())
                                             if results["bag_of_cells_jaccard"].notna().any() else None),
        "records_with_perfect_score": int((scored == 1.0).sum()),
        "records_same_row_count": int((results["row_count_diff"] == 0).sum()),
        "missing_cells_total": int(results["missing_cells"].sum()),
        "extra_cells_total": int(results["extra_cells"].sum()),
        "both_empty_cells_total": both_empty_total,
        "empty_vs_nonempty_cells_total": int(results["empty_vs_nonempty_cells"].sum()),
        "identical_cells_total": int(results["identical_cells"].sum()),
    }


# ------------------------------------------------------------------------------
# 5. Command-line interface
# ------------------------------------------------------------------------------


def load_csv(path: str) -> pd.DataFrame:
    """Read a CSV as text (nothing converted). The file is only read, never written."""
    csv_path = Path(path).expanduser()
    if not csv_path.is_file():
        raise SystemExit(f"File not found: {csv_path}")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(csv_path, encoding=encoding, dtype=str,
                               keep_default_na=False, na_values=[""])
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            raise SystemExit(f"The CSV is empty: {csv_path}")
        except pd.errors.ParserError as err:
            raise SystemExit(f"Could not parse {csv_path}: {err}")
    raise SystemExit(f"Could not decode {csv_path} with utf-8, cp1252 or latin-1.")


def require_column(frame: pd.DataFrame, column: str, source: str) -> None:
    if column not in frame.columns:
        raise SystemExit(f"Column '{column}' not found in {source}. Columns present: {list(frame.columns)}")


def slugify(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower() or "run"


def print_summary_table(runs) -> None:
    """Side-by-side summary: first column is always the uncorrected input."""
    names = {
        "records_total": "records",
        "records_scored": "records with cells to compare",
        "cells_compared_total": "cells compared (all records)",
        "score_cell_weighted": "SCORE cell-weighted (average over all cells)",
        "score_record_mean": "SCORE record-mean (average of table scores)",
        "score_record_median": "  record median",
        "score_record_min": "  record min",
        "score_record_max": "  record max",
        "score_cell_weighted_excluding_empty_matches": "diagnostic: cell-weighted excl. empty==empty",
        "bag_of_cells_jaccard_record_mean": "diagnostic: order-independent bag-of-cells",
        "records_with_perfect_score": "records with perfect score",
        "records_same_row_count": "records with same row count as reference",
        "missing_cells_total": "missing cells (in reference only)",
        "extra_cells_total": "extra cells (in prediction only)",
        "both_empty_cells_total": "empty==empty cells (counted as 1.0)",
        "empty_vs_nonempty_cells_total": "empty vs non-empty cells (counted as 0.0)",
    }
    def show(value):
        """Counts print as integers, scores as 4 decimals, None as '-'."""
        if value is None:
            return "-"
        return f"{value:,}" if isinstance(value, int) else f"{value:.4f}"

    table = pd.DataFrame({label: {names[key]: show(summary[key]) for key in names} for label, summary, _ in runs})
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(table.to_string())


def run_cli(argv=None):
    parser = argparse.ArgumentParser(
        description="Cell-level Jaccard evaluation of Markdown tables. Evaluates only; never corrects.")
    parser.add_argument("--csv", required=True, help="CSV with the reference table column (and raw_response).")
    parser.add_argument("--raw-col", default="raw_response", help="Uncorrected input column (the baseline).")
    parser.add_argument("--ref-col", default="response", help="Reference (answer key) column.")
    parser.add_argument("--pred-csv", help="Optional CSV holding predictions, same row order as --csv.")
    parser.add_argument("--pred-col", help="Prediction column (in --pred-csv, or in --csv if --pred-csv is omitted).")
    parser.add_argument("--label", default="prediction", help="Name of the predictions run in the report.")
    parser.add_argument("--output-dir", default="outputs/evaluation", help="Where reports are written.")
    parser.add_argument("--ignore-case", action="store_true", help="Compare case-insensitively.")
    parser.add_argument("--strip-emphasis", action="store_true", help="Remove ** and __ markers before comparing.")
    parser.add_argument("--hide-records", action="store_true", help="Do not print the per-record table.")
    parser.add_argument("--split-csv", help="Split file from make_split.py (columns row_id, split). Use with --subset.")
    parser.add_argument("--subset", choices=["dev", "heldout"],
                        help="Score only this part of the split. 'heldout' also needs --confirm-final-heldout.")
    parser.add_argument("--confirm-final-heldout", action="store_true",
                        help="Required for --subset heldout: confirms this is the FINAL, one-time held-out run.")
    args = parser.parse_args(argv)

    config = EvalConfig(ignore_case=args.ignore_case, strip_emphasis=args.strip_emphasis)
    data = load_csv(args.csv)
    require_column(data, args.raw_col, args.csv)
    require_column(data, args.ref_col, args.csv)
    reference_texts = data[args.ref_col].tolist()

    # Safety: the answer key must never be evaluated against itself.
    if args.pred_col == args.ref_col and not args.pred_csv:
        raise SystemExit("--pred-col must not be the reference column: that would score 1.0 trivially.")

    # Optional: score only the development part (or, once at the very end, the held-out part).
    selected = list(range(len(data)))
    subset_tag = ""
    if args.split_csv or args.subset:
        if not (args.split_csv and args.subset):
            raise SystemExit("--split-csv and --subset must be used together.")
        if args.subset == "heldout" and not args.confirm_final_heldout:
            raise SystemExit("Held-out scoring is blocked. Use it ONCE, after all rules and settings are frozen, "
                             "and add --confirm-final-heldout to confirm.")
        split_frame = load_csv(args.split_csv)
        require_column(split_frame, "row_id", args.split_csv)
        require_column(split_frame, "split", args.split_csv)
        if len(split_frame) != len(data):
            raise SystemExit(f"Split file has {len(split_frame)} rows but the CSV has {len(data)}: wrong split file?")
        selected = sorted(int(r) for r in split_frame.loc[split_frame["split"] == args.subset, "row_id"])
        if not selected:
            raise SystemExit(f"No rows with split == '{args.subset}' in {args.split_csv}")
        subset_tag = f" [{args.subset}]"
    reference_texts = [reference_texts[i] for i in selected]

    # Run 1 - always: the UNCORRECTED input (raw_response vs response).
    runs = []
    baseline = evaluate_dataset([data[args.raw_col].iloc[i] for i in selected], reference_texts, config,
                                row_ids=selected)
    runs.append((f"uncorrected ({args.raw_col}){subset_tag}", summarise(baseline), baseline))

    # Run 2 - optional: a prediction column produced by some method (written elsewhere).
    if args.pred_col and args.pred_col != args.raw_col:
        if args.pred_csv:
            pred_frame = load_csv(args.pred_csv)
            require_column(pred_frame, args.pred_col, args.pred_csv)
        else:
            pred_frame = data
            require_column(pred_frame, args.pred_col, args.csv)
        if len(pred_frame) != len(data):
            raise SystemExit(f"Row count mismatch: {len(pred_frame)} predictions vs {len(data)} reference rows.")
        predicted = evaluate_dataset([pred_frame[args.pred_col].iloc[i] for i in selected], reference_texts, config,
                                     row_ids=selected)
        runs.append((f"{args.label}{subset_tag}", summarise(predicted), predicted))

    # Output location: never the input file's own path.
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("EVALUATION SETTINGS (my implementation choices, not prescribed by the assignment)")
    print(f"  matching: by position | tokens: whitespace-split word sets | ignore_case={config.ignore_case} "
          f"| strip_emphasis={config.strip_emphasis}")
    print(f"  missing / extra cells score 0.0 | empty==empty scores 1.0 | delimiter row skipped")
    print(f"  records scored: {len(selected)} of {len(data)}" + (f"  (subset: {args.subset})" if args.subset else "  (all rows)") + "\n")

    for label, summary, results in runs:
        report_path = output_dir / f"evaluation_report_{slugify(label)}.csv"
        if report_path.resolve() == Path(args.csv).expanduser().resolve():
            raise SystemExit("Refusing to overwrite the input CSV.")
        results.to_csv(report_path, index=False)
        print(f"Per-record report saved: {report_path}")
        if not args.hide_records:
            shown = results[["row_id", "score", "cells_compared", "missing_cells", "extra_cells",
                             "ref_rows", "pred_rows"]]
            print(f"\nPER-RECORD SCORES - {label}")
            print(shown.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print()

    print("OVERALL SUMMARY")
    print_summary_table(runs)

    summary_path = output_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(
        {"settings": {"ignore_case": config.ignore_case, "strip_emphasis": config.strip_emphasis},
         "runs": {label: summary for label, summary, _ in runs}}, indent=2), encoding="utf-8")
    print(f"\nSummary saved: {summary_path}")
    return runs


if __name__ == "__main__":
    run_cli()
