# Task 1 – Evaluation of repaired Markdown tables

`evaluate_tables.py` measures how close a table is to the reference table at **cell level** using Jaccard similarity.
It contains **no correction logic**. The reference column (`response`) is used only as the answer key.

> **What the assignment says:** "Use Jaccard Ratio (between 0 and 1) to measure cell-level similarity. The final score is the average similarity over all cells."
> **What it does not say:** how text is tokenised, how cells are matched between two tables, or what happens to missing / extra cells.
> Everything below marked **[my choice]** is my own implementation decision, not an official rule.

## 1. Method

1. **Parse** – every line containing an unescaped `|` is a table line. The delimiter row (`|---|---|`, colons allowed) is skipped only when it is the **2nd** table line. Cells are split on unescaped pipes (`\|` stays inside the cell). Rows are **not padded**, so a short row stays short and its missing cells are counted. Lines without a pipe (surrounding text, code fences) are not cells; they are **counted** in `*_ignored_lines`. **[my choice]**
2. **Match by position** – cell (row *i*, column *j*) of the prediction is compared with cell (*i*, *j*) of the reference. This is my reading of "corresponding cells". **[my choice]**
3. **Cell score** – for two cells that both exist:

   ```
   tokens(cell)  = set of whitespace-separated words of the trimmed, whitespace-collapsed text
   cell_score    = |tokens_pred ∩ tokens_ref| / |tokens_pred ∪ tokens_ref|
   ```
   Punctuation stays attached to the word, so `(1,573)` is one token and is **not** equal to `1,573`. **[my choice]**
4. **Special cases** (all counted, none silently ignored):

   | Situation | Score | Report column |
   |---|---|---|
   | Both cells empty | 1.0 | `both_empty_cells` |
   | One cell empty, the other not | 0.0 | `empty_vs_nonempty_cells` |
   | Cell exists only in the reference (**missing**) | 0.0 | `missing_cells` |
   | Cell exists only in the prediction (**extra**) | 0.0 | `extra_cells` |
   | Prediction has no table / is empty | 0.0 for every reference cell | `missing_cells` |
   | Neither side has any cell | no score (excluded from averages, counted) | `records_without_any_cells` |
5. **Table score** = (sum of cell scores) / (number of positions compared).
   Positions compared = the **union** of positions in both tables, so a missing or extra cell always lowers the score.
6. **Overall score** – two versions are reported because "average over all cells" can be read two ways:
   * **cell-weighted** = (sum of all cell scores over all records) / (all positions over all records) – the literal "average over all cells".
   * **record-mean** = average of the per-table scores – every table counts equally, large tables do not dominate.

## 2. Worked example

Reference `| H1 | H2 |` / `| a | b c |`, prediction identical except the last cell is `b d`:

* last cell: `{b,c}` vs `{b,d}` → 1 / 3
* table score = (1 + 1 + 1 + 1/3) / 4 = **0.8333**

If the prediction row were `| a |` only, the position (1,1) is **missing** → score (1+1+1+0)/4 = **0.75**.

## 3. Normalisation (defaults are strict)

| Setting | Default | Flag |
|---|---|---|
| Whitespace | trimmed and collapsed (always) | – |
| Case | significant | `--ignore-case` |
| `**bold**` / `__bold__` markers | part of the text | `--strip-emphasis` |

The reference tables contain bold markers in many records and the raw tables do not, so `--strip-emphasis` can change scores noticeably. Report which setting you used.

## 4. Diagnostic columns (not the main score)

* `score_excluding_empty_matches` – same formula but agreeing empty cells are removed from both numerator and denominator. Financial tables have many empty cells, which otherwise inflate the score.
* `bag_of_cells_jaccard` – order-independent: Σ min(count) / Σ max(count) over whole non-empty cell strings. It ignores position, so comparing it with the main score shows how much of a low score is only **layout** (row/column shifts) rather than wrong content.

## 5. Known limitations of this method

* **Position matching is harsh.** One extra row near the top shifts every later row, so correct cells in the wrong row score 0. The unit test `test_row_shift_is_punished…` demonstrates this.
* **Set-Jaccard ignores repeated words and word order** inside a cell (`a a b` equals `b a`).
* A data row made only of dashes in the 2nd table line would be mistaken for a delimiter row.
* Markdown **syntax** validity (delimiter row present, outer pipes) is not scored, only cell content.
* Duplicate raw inputs with conflicting references (found in the dataset inspection) cap the achievable score on those rows.

## 6. How to run

```bash
pip install pandas

# Baseline only: the uncorrected input (raw_response) against response
python evaluate_tables.py --csv "Task for AI_ML Position - task(in).csv"

# Evaluate predictions produced by some future method (same row order as the CSV)
python evaluate_tables.py --csv data.csv --pred-csv predictions.csv --pred-col repaired --label rule_based

# Optional normalisation
python evaluate_tables.py --csv data.csv --ignore-case --strip-emphasis
```

Every run **always** includes the uncorrected-input baseline in the same summary, so any method is reported next to it.
`--pred-col` cannot be the reference column (that would score 1.0 trivially).

Outputs in `--output-dir` (default `outputs/evaluation/`):

* `evaluation_report_<label>.csv` – one row per record (score, cells compared, missing, extra, empty-cell counts, row/column counts, diagnostics)
* `evaluation_summary.json` – overall numbers for every run

The input CSV is only read; the script refuses to write to its path.

## 7. Tests

```bash
python test_evaluate_tables.py
```

30 small tests use hand-built tables with expected values computed by hand (identical tables, partial token overlap, missing / extra cells and rows, empty cells, delimiter styles, escaped pipes, surrounding text, no-table predictions, case/bold options, row shift, cell-weighted vs record-mean, and an end-to-end CLI run that checks the input CSV is untouched).
