#!/usr/bin/env python3
"""
Run the rule-based correction over a CSV and save predictions + the audit log.

IMPORTANT: this runner reads ONLY the raw_response column (pandas `usecols`). The reference
'response' column is never loaded, so the correction cannot see it. Scoring is a separate step
(evaluation/evaluate_tables.py).

Examples
  python run_corrections.py --csv data.csv
  python run_corrections.py --csv data.csv --disable pad_short_rows          # ablation: turn a rule off
  python run_corrections.py --csv data.csv --out outputs/pred.csv --audit outputs/audit.jsonl
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so `table_repair` is importable from anywhere
from table_repair import DEFAULT_CONFIG, RepairConfig, repair_with_audit  # noqa: E402


def load_raw_column(csv_path: str, raw_col: str) -> list:
    """Read ONLY the raw column. The reference column is never read into memory."""
    path = Path(csv_path).expanduser()
    if not path.is_file():
        raise SystemExit(f"File not found: {path}")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            frame = pd.read_csv(path, usecols=[raw_col], dtype=str, encoding=encoding,
                                keep_default_na=False, na_values=[""])
            return frame[raw_col].tolist()
        except UnicodeDecodeError:
            continue
        except ValueError as err:       # usecols names a column that does not exist
            raise SystemExit(f"Column '{raw_col}' not found in {path}: {err}")
    raise SystemExit(f"Could not decode {path}.")


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Rule-based Markdown table correction (reads raw_response only).")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--raw-col", default="raw_response")
    parser.add_argument("--out", default="outputs/predictions.csv", help="Predictions CSV (row_id, predicted_response).")
    parser.add_argument("--audit", default="outputs/audit.jsonl", help="One JSON line per record.")
    parser.add_argument("--collapse-rows", action="store_true", help="Opt in to repeated text row removal")
    parser.add_argument("--disable", nargs="*", default=[], metavar="RULE",
                        help="Switch names to turn OFF. Available: " + ", ".join(RepairConfig.switch_names()))
    parser.add_argument("--audit-cell-edits", action="store_true", help="Log every edited cell (large audit file).")
    args = parser.parse_args(argv)

    valid = set(RepairConfig.switch_names())
    unknown = [name for name in args.disable if name not in valid]
    if unknown:
        raise SystemExit(f"Unknown switch(es): {unknown}. Valid switches: {sorted(valid)}")
    config = DEFAULT_CONFIG.with_changes(**{name: False for name in args.disable})
    if args.collapse_rows and "collapse_rows" not in args.disable:
        config = config.with_changes(collapse_rows=True)
    if args.audit_cell_edits:
        config = config.with_changes(audit_cell_edits=True)

    out_path, audit_path = Path(args.out), Path(args.audit)
    for target in (out_path, audit_path):
        if target.resolve() == Path(args.csv).expanduser().resolve():
            raise SystemExit("Refusing to overwrite the input CSV.")
        target.parent.mkdir(parents=True, exist_ok=True)

    raw_texts = load_raw_column(args.csv, args.raw_col)
    predictions, rule_counter, status_counter = [], Counter(), Counter()
    structure_counter = Counter()
    with audit_path.open("w", encoding="utf-8") as audit_file:
        for row_id, raw_text in enumerate(raw_texts):
            result = repair_with_audit(raw_text, config)
            predictions.append(result.markdown)
            status_counter[result.status] += 1
            for entry in result.audit:
                rule_counter[entry["rule"]] += 1
            d = result.diagnostics
            structure_counter["records_with_all_empty_rows"] += bool(d.get("all_empty_rows"))
            structure_counter["records_with_all_empty_columns"] += bool(d.get("all_empty_columns"))
            structure_counter["records_with_adjacent_exact_duplicate_rows"] += bool(d.get("adjacent_exact_duplicate_rows"))
            structure_counter["records_with_integer_placeholder_header"] += bool(d.get("integer_placeholder_header"))
            structure_counter["records_with_short_rows"] += bool(d.get("n_short_rows"))
            audit_file.write(json.dumps({"row_id": row_id, "status": result.status, "changed": result.changed,
                                         "audit": result.audit, "diagnostics": d}, ensure_ascii=False) + "\n")

    pd.DataFrame({"row_id": range(len(predictions)), "predicted_response": predictions}).to_csv(out_path, index=False)

    summary = {"records": len(raw_texts), "status": dict(status_counter), "audit_rule_counts": dict(rule_counter),
               "structure_observations": dict(structure_counter), "disabled_rules": args.disable}
    print(json.dumps(summary, indent=2))
    print(f"\nPredictions saved: {out_path}\nAudit log saved : {audit_path}")
    return summary


if __name__ == "__main__":
    main()
