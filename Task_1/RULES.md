# Task 1 · Tier B financial table repair

Run from the extracted tierB folder with Python 3.10+ and pandas. The dataset stays outside this package. The original split and evaluator are unchanged.

```bash
python -m unittest discover -s tests -t .
python -m unittest discover -s evaluation -p 'test_*.py'
python dev_run.py --csv "/path/to/original.csv"
```

In Colab use %cd to enter the folder and prefix each python command with !. The development runner checks the raw text fingerprints at the 81 selected row positions before producing outputs. It evaluates only those positions. Use the original file in its original order. The 19 held-out cases remain reserved.

The runner writes predictions.csv, audit.jsonl and scores.csv under outputs/tierB_dev. The included development_scores.csv is a reproducibility snapshot. Each row_id refers to the zero-based CSV record position. Only the evaluator receives development answers. The public one-argument function is available with `from table_repair import correct_table`. For detailed evidence use `repair_with_audit(raw_response)`.

## Development results

| Cumulative configuration | Pooled cell Jaccard | Mean per table | Improved / worse vs raw |
|---|---:|---:|---:|
| Raw and Tier A | 0.069643 | 0.070706 | 0 / 0 |
| B1 guarded promotion | 0.099524 | 0.114166 | 50 / 15 |
| B2 header consolidation | 0.222521 | 0.269113 | 62 / 4 |
| B3 default with column check | 0.223419 | 0.269701 | 62 / 4 |
| B4 optional text deduplication | 0.223673 | 0.269855 | 62 / 4 |

The evaluator uses strict case-sensitive whitespace-token sets at matching positions. Absent cells score zero and paired empty cells score one. See evaluation/README_evaluation.md for details. Scores use the development records used to design the rules. They cannot establish performance on unseen tables. All duplicate groups are in development.

## Rules and tradeoffs

Tier A checks the financial character sequence before structural changes. Tier B only selects existing rows and columns. The full sequence can change when metadata or a duplicated column is dropped. Amounts are never reformatted or inferred. Keep the original available for review.

The structural stage requires a single rectangular block, sequential integer headers starting at zero and a recognized metadata prefix. It stops at the first unfamiliar row. The seven-row limit is a heuristic. It skips ambiguous long blocks.

* promote_header removes the placeholder and promotes the first metadata row when consolidation does not apply. That row can still contain a unit or title.
* consolidate_header replaces a multirow prefix with one row covering all distinct detected periods, preferring more populated rows and then the last tie. Audit events record removed text, subject to the audit text limit. Units and labels can be lost. No index or synthetic label is added.
* merge_columns checks adjacent period columns after header selection. The right header must match or be blank, other header evidence must be compatible, all body cells must agree and there must be at least three distinct digit-containing values. Only one development table met this test. Even exact repeats can be intentional.
* collapse_rows is opt-in. Only adjacent identical nonempty rows without digits are eligible after confident header selection. It can remove legitimate repeated headings. Financial rows are retained.

Use RepairConfig switches with repair_with_audit to isolate rules. The CLI supports --disable followed by switch names and --collapse-rows to opt in. Disabling both header switches also prevents downstream edits because their column and row boundaries require a selected header. The generic run_corrections.py processes its full input. Use dev_run.py during development.

PHASE_A.md documents the earlier baseline only. Its formatting-only claims apply when both header switches are off. No model training or LLM predictions are included.
