#!/usr/bin/env python3
"""
make_split.py - reproducible development / held-out split, grouped by identical raw_response.

WHY GROUPS?  The same raw table can appear in several rows (13 rows share 6 raw tables in this dataset).
If one copy were in development and another in the held-out set, the held-out set would no longer be
"unseen". So the unit of splitting is the GROUP of rows that have exactly the same raw_response.

HOW GROUPS ARE ASSIGNED (all from raw_response only; the reference column is never read):
  1. Rows with byte-identical raw_response text form one group.
  2. Groups that contain a row on the FORCED-DEV list go to development, together with every other
     row of the same group. (The forced list = rows a human already looked at; they must never be held out.)
  3. From the remaining groups, round(heldout_fraction x number_of_groups) groups are chosen for the
     held-out set. The choice is "random but reproducible": every group gets a rank
     SHA-256(seed + raw text); the groups with the smallest ranks are held out.
     This does not depend on row order, on the Python version, or on the response column.
  4. Everything else is development.

SAFEGUARDS
  * verify_split() checks that no raw_response text appears in both sets (and more).
  * An existing split file is NOT silently replaced by a different split (use --force); this stops
    "re-rolling" the split after seeing results.

Usage
  python make_split.py --csv data.csv                       # writes outputs/split_assignments.csv + split_summary.json
  python make_split.py --csv data.csv --seed 42 --heldout-fraction 0.2
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_corrections import load_raw_column  # noqa: E402  (reads ONLY the raw column)

DEFAULT_SEED = 42
DEFAULT_HELDOUT_FRACTION = 0.20
# Row ids that were already inspected by a human. This list is a HUMAN decision given by the project owner,
# it is not derived from the data and it is not used by the correction function.
DEFAULT_FORCED_DEV_ROWS = [0, 1, 10, 17, 23] + list(range(30, 38)) + [79, 81, 84, 87] + list(range(94, 99))
SPLIT_NAMES = ("dev", "heldout")


# ------------------------------------------------------------------ helpers
def parse_row_spec(spec: str) -> List[int]:
    """'0,1,10,30-37' -> [0, 1, 10, 30, 31, ..., 37]"""
    rows: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, high = part.split("-", 1)
            rows.extend(range(int(low), int(high) + 1))
        else:
            rows.append(int(part))
    return sorted(set(rows))


def _text(value) -> str:
    """NaN / None -> '' so missing raw values form one group instead of crashing."""
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value)


def _rank_key(seed: int, text: str) -> str:
    return hashlib.sha256(f"{seed}\x00{text}".encode("utf-8")).hexdigest()


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# ------------------------------------------------------------------ the split
def build_split(raw_texts: Sequence, seed: int = DEFAULT_SEED, heldout_fraction: float = DEFAULT_HELDOUT_FRACTION,
                forced_dev_rows: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """Return one row per record: row_id, group_id, group_size, split, forced_dev, raw_sha256."""
    if not 0 < heldout_fraction < 1:
        raise ValueError("heldout_fraction must be between 0 and 1 (exclusive).")
    texts = [_text(value) for value in raw_texts]
    n_rows = len(texts)
    forced_dev_rows = sorted(set(DEFAULT_FORCED_DEV_ROWS if forced_dev_rows is None else forced_dev_rows))
    bad = [r for r in forced_dev_rows if r < 0 or r >= n_rows]
    if bad:
        raise ValueError(f"Forced development row ids outside 0..{n_rows - 1}: {bad}")

    # 1. group rows by identical raw text; group ids follow first appearance (G000, G001, ...)
    rows_of_text: Dict[str, List[int]] = {}
    for row_id, text in enumerate(texts):
        rows_of_text.setdefault(text, []).append(row_id)
    group_id_of_text = {text: f"G{index:03d}" for index, text in enumerate(rows_of_text)}

    # 2. groups that contain a forced row stay in development
    forced_texts = {texts[row_id] for row_id in forced_dev_rows}

    # 3. choose held-out groups from the rest
    n_groups = len(rows_of_text)
    n_heldout = int(math.floor(heldout_fraction * n_groups + 0.5))
    candidates = [text for text in rows_of_text if text not in forced_texts]
    if n_heldout > len(candidates):
        raise ValueError(f"Need {n_heldout} held-out groups but only {len(candidates)} groups are free "
                         f"(the forced development rows already occupy {len(forced_texts)} groups).")
    candidates.sort(key=lambda text: _rank_key(seed, text))
    heldout_texts = set(candidates[:n_heldout])

    records = []
    for row_id, text in enumerate(texts):
        records.append({
            "row_id": row_id,
            "group_id": group_id_of_text[text],
            "group_size": len(rows_of_text[text]),
            "split": "heldout" if text in heldout_texts else "dev",
            "forced_dev": text in forced_texts,
            "raw_sha256": _short_hash(text),
        })
    return pd.DataFrame(records)


def verify_split(split: pd.DataFrame, raw_texts: Sequence, forced_dev_rows: Optional[Sequence[int]] = None,
                 heldout_fraction: float = DEFAULT_HELDOUT_FRACTION) -> Dict[str, object]:
    """Check the split. Raises ValueError on the first violated rule; returns a dict of check results."""
    texts = [_text(value) for value in raw_texts]
    forced_dev_rows = sorted(set(DEFAULT_FORCED_DEV_ROWS if forced_dev_rows is None else forced_dev_rows))
    checks: Dict[str, object] = {}

    def require(name: str, condition: bool, detail: str = "") -> None:
        checks[name] = bool(condition)
        if not condition:
            raise ValueError(f"Split verification FAILED: {name}. {detail}")

    require("every_row_assigned_exactly_once",
            sorted(split["row_id"].tolist()) == list(range(len(texts))),
            "row_id column must contain each row exactly once.")
    require("split_values_valid", set(split["split"]) <= set(SPLIT_NAMES), f"found {set(split['split'])}")

    ordered = split.sort_values("row_id")
    split_of_row = ordered["split"].tolist()
    dev_texts = {texts[i] for i, s in enumerate(split_of_row) if s == "dev"}
    heldout_texts = {texts[i] for i, s in enumerate(split_of_row) if s == "heldout"}
    overlap = dev_texts & heldout_texts
    require("no_raw_text_in_both_sets", not overlap, f"{len(overlap)} raw text(s) appear in both sets.")

    groups_with_two_splits = split.groupby("group_id")["split"].nunique()
    require("each_group_id_has_one_split", int(groups_with_two_splits.max()) == 1)
    require("rows_partitioned", split_of_row.count("dev") + split_of_row.count("heldout") == len(texts))

    wrong = [r for r in forced_dev_rows if split_of_row[r] != "dev"]
    require("forced_rows_in_dev", not wrong, f"rows {wrong} are not in development.")

    n_groups = len(dev_texts) + len(heldout_texts)
    expected_heldout = int(math.floor(heldout_fraction * n_groups + 0.5))
    require("heldout_group_count_as_expected", len(heldout_texts) == expected_heldout,
            f"expected {expected_heldout}, found {len(heldout_texts)}")

    checks.update({"groups_total": n_groups, "groups_dev": len(dev_texts), "groups_heldout": len(heldout_texts),
                   "rows_dev": split_of_row.count("dev"), "rows_heldout": split_of_row.count("heldout")})
    return checks


def summarise(split: pd.DataFrame, raw_texts: Sequence, seed: int, heldout_fraction: float,
              forced_dev_rows: Sequence[int], checks: Dict[str, object]) -> dict:
    """Counts and raw-only statistics (no reference text involved)."""
    lengths = pd.Series([len(_text(t)) for t in raw_texts])
    summary: dict = {"seed": seed, "heldout_fraction": heldout_fraction, "forced_dev_rows": list(forced_dev_rows),
                     "verification": checks, "splits": {}}
    for name in SPLIT_NAMES:
        mask = (split.sort_values("row_id")["split"] == name).to_numpy()
        part = split[split["split"] == name]
        summary["splits"][name] = {
            "rows": int(mask.sum()),
            "groups": int(part["group_id"].nunique()),
            "rows_in_duplicate_groups": int((part["group_size"] > 1).sum()),
            "raw_length_mean_chars": round(float(lengths[mask].mean()), 1) if mask.any() else None,
            "raw_length_min_chars": int(lengths[mask].min()) if mask.any() else None,
            "raw_length_max_chars": int(lengths[mask].max()) if mask.any() else None,
        }
    return summary


# ------------------------------------------------------------------ command line
def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Grouped, reproducible dev/held-out split (reads raw_response only).")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--raw-col", default="raw_response")
    parser.add_argument("--out", default="outputs/split_assignments.csv")
    parser.add_argument("--summary", default="outputs/split_summary.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--heldout-fraction", type=float, default=DEFAULT_HELDOUT_FRACTION)
    parser.add_argument("--forced-dev-rows", default=",".join(map(str, DEFAULT_FORCED_DEV_ROWS)),
                        help="Row ids (0-based) that must stay in development, e.g. '0,1,10,30-37'.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing, DIFFERENT split file.")
    args = parser.parse_args(argv)

    raw_texts = load_raw_column(args.csv, args.raw_col)          # the response column is never loaded
    forced = parse_row_spec(args.forced_dev_rows)
    try:
        split = build_split(raw_texts, args.seed, args.heldout_fraction, forced)
        checks = verify_split(split, raw_texts, forced, args.heldout_fraction)
    except ValueError as err:
        raise SystemExit(str(err))
    summary = summarise(split, raw_texts, args.seed, args.heldout_fraction, forced, checks)

    out_path, summary_path = Path(args.out), Path(args.summary)
    for target in (out_path, summary_path):
        if target.resolve() == Path(args.csv).expanduser().resolve():
            raise SystemExit("Refusing to overwrite the input CSV.")
        target.parent.mkdir(parents=True, exist_ok=True)

    new_content = split.to_csv(index=False)
    if out_path.exists() and out_path.read_text(encoding="utf-8") != new_content and not args.force:
        raise SystemExit(f"{out_path} already exists and differs from the split just computed. "
                         "Re-splitting after seeing results defeats the purpose of a held-out set. "
                         "Use --force only if you really mean it.")
    out_path.write_text(new_content, encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("SPLIT VERIFIED: all checks passed")
    for name in SPLIT_NAMES:
        part = summary["splits"][name]
        print(f"  {name:8s}: {part['rows']:>3} rows in {part['groups']:>3} groups "
              f"(raw length mean {part['raw_length_mean_chars']} chars)")
    print(f"  seed={args.seed}  held-out fraction={args.heldout_fraction}  forced-dev rows={len(forced)}")
    print(f"\nSplit saved  : {out_path}\nSummary saved: {summary_path}")
    return summary


if __name__ == "__main__":
    main()
