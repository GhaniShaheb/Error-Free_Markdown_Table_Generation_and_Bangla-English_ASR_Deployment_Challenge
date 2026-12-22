# Task 1 – Rule-based Markdown table correction (Phase 1 + dev/held-out split)

Phase 1 contains **only the parser, safe cell cleaning, canonical rendering, the audit log and the runner**.
It deliberately does **not** repair headers, columns or rows yet.
Phase 1b adds the grouped development / held-out split (`make_split.py`) and dev-only scoring in the evaluator.

## What is in this phase

| Piece | File | What it does |
|---|---|---|
| Parser | `table_repair/parser.py` | Reads a table into rows/cells without editing text; records surrounding prose, delimiter row, block count |
| Safe cleaning | `table_repair/cleaning.py` | Trims/collapses whitespace, converts Unicode spaces, removes 3 invisible characters. Never touches digits, signs, brackets |
| Renderer | `table_repair/renderer.py` | One canonical layout: `\| a \| b \|`, delimiter row `\| --- \| :--- \|`, pipes escaped |
| Pipeline | `table_repair/pipeline.py` | Runs the steps in order; pads short rows with EMPTY cells; rebuilds the delimiter row; safety check |
| Audit log | `table_repair/audit.py` | Every removal / addition / modification / warning is recorded |
| Diagnostics | `table_repair/diagnostics.py` | Observations only (empty rows/columns, adjacent duplicates, placeholder header). Nothing is changed because of them |
| Switches | `table_repair/config.py` | Each rule can be switched off by name (ablation) |
| Runner | `run_corrections.py` | Reads **only** `raw_response` (pandas `usecols`), writes predictions + audit |
| Evaluator | `evaluation/evaluate_tables.py` | The tested evaluator from the previous step (a separate tool; the correction code never imports it) |

The public function is `correct_table(raw_response)` – exactly one parameter, returns Markdown.
`repair_with_audit(raw_response, config)` returns the Markdown **plus** the audit log and diagnostics.

## Safe formatting rules (Tier A) in this phase

1. Extract the table; remove prose/code-fence lines around it (each removal is logged).
2. Trim and collapse whitespace; convert non-breaking/thin spaces to normal spaces; remove U+200B, U+FEFF, U+2060.
   U+200C/U+200D are kept (they change Bangla/Indic text).
3. Add missing outer pipes; add a missing delimiter row; keep alignment colons (`:---`) – they are valid Markdown.
4. Pad short rows (including the header) with **empty** cells so the table is rectangular. Nothing is invented; every padded row is logged.
5. Safety check: the sequence of digits, signs, brackets, `%`, `.` and `,` must be identical before and after. If not, the input is returned unchanged and `invariant_failed` is logged.

Switchable: `remove_invisible_chars`, `convert_unicode_spaces`, `collapse_whitespace`, `pad_short_rows`, `keep_delimiter_alignment`
(plus audit options `audit_cell_edits`, `audit_text_limit`).

## NOT implemented yet (planned, each will get its own switch)

Placeholder-header replacement (single best header row), header-like row removal, duplicate-column merging,
all-empty row/column removal (only after an artefact test), adjacent-exact-duplicate row collapse,
dot-thousands number normalisation. Disabled by decision: continuation-row merging, missing-comma insertion.

## Run in Google Colab

```python
# 1. Upload task1_rule_based.zip (left sidebar > Files > Upload), then:
!unzip -q -o task1_rule_based.zip
%cd task1_rule_based

# 2. Unit tests (all packages, a few seconds)
!python -m unittest discover -s tests -t . 2>&1 | tail -5

# 3. Point to your CSV (upload it too, or mount Drive first)
CSV = "/content/Task for AI_ML Position - task(in).csv"

# 4. Correct (reads ONLY raw_response) and save predictions + audit
!python run_corrections.py --csv "$CSV" --out outputs/predictions_tierA.csv --audit outputs/audit_tierA.jsonl

# 5. Score next to the uncorrected baseline
!python evaluation/evaluate_tables.py --csv "$CSV" --pred-csv outputs/predictions_tierA.csv \
    --pred-col predicted_response --label tierA_formatting --output-dir outputs/evaluation --hide-records
```

Ablation example: `!python run_corrections.py --csv "$CSV" --disable pad_short_rows --out outputs/pred_no_pad.csv --audit outputs/audit_no_pad.jsonl`

## Using the function directly

```python
from table_repair import correct_table, repair_with_audit
print(correct_table("A | B\n--- | ---\n1 |"))
result = repair_with_audit("A | B\n--- | ---\n1 |")
print(result.markdown); print(result.audit); print(result.diagnostics)
```

## Audit entry format

`{"rule", "tier", "action": removed|added|modified|warning, "location", "before", "after", "note"}`
(`warning` = something was noticed but NOT changed.)

## Design guarantees checked by tests

* `correct_table` has exactly one parameter, `raw_response`.
* The runner never reads the reference column (a test plants a marker in it and checks it never reaches any output).
* Digits/signs/brackets are preserved; output is idempotent; the output table is rectangular.
* Phase 1 does not remove empty rows/columns or duplicate rows and does not rewrite number formats.

## Dataset split (development / held-out)

`make_split.py` creates `outputs/split_assignments.csv` (columns `row_id, group_id, group_size, split, forced_dev, raw_sha256`)
and `outputs/split_summary.json`. A ready-made copy computed with seed 42 is included in `outputs/`.

* **Groups:** rows with identical `raw_response` form one group; a group is never divided between the two sets.
* **Reference column:** never read. The script loads `raw_response` only (a test proves the split is identical when the reference column is changed).
* **Size:** held-out = round(0.20 x number of groups) groups (93 groups -> 19 held-out, 74 development).
* **Forced development rows** (inspected by a human): 0, 1, 10, 17, 23, 30-37, 79, 81, 84, 87, 94-98 - and every other row that shares a raw table with them.
* **Randomness:** each remaining group is ranked by SHA-256(seed + raw text); the lowest ranks go to held-out. Reproducible, independent of row order and Python version.
* **Verification** (run on every split): every row assigned once, no raw text in both sets, one split per group, forced rows in dev, expected held-out group count.
* **Safeguard:** re-running with a different seed is refused unless `--force` is given.

```python
!python make_split.py --csv "$CSV" --out outputs/split_assignments.csv --summary outputs/split_summary.json

# Score ONLY the development rows (use this while building rules):
!python evaluation/evaluate_tables.py --csv "$CSV" --pred-csv outputs/predictions_tierA.csv --pred-col predicted_response \
    --split-csv outputs/split_assignments.csv --subset dev --label tierA --output-dir outputs/evaluation_dev --hide-records

# The held-out rows are blocked unless you add --confirm-final-heldout. Use that ONCE, at the very end:
#   ... --subset heldout --confirm-final-heldout
```

## Development protocol for the next phases

Tune and ablate only on the **dev** rows. Do not open held-out reference answers. Score held-out once, at the end, with frozen rules.
