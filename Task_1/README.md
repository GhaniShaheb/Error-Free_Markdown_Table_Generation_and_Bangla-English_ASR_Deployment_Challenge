# Task 1 · Repairing financial Markdown tables

**Main result.** On the same 19 reserved records, Qwen scored 0.319450 on pooled cell Jaccard, followed by Mistral at 0.188367, the rule-based B3 system at 0.169259 and the unchanged input at 0.081382. These scores measure positional similarity. A high score does not certify the financial values.

## What to open

- **corrected_tables.md** contains the 100 B3 tables in original CSV order. **corrected_tables.csv** provides the same outputs in machine-readable form. These are candidate repairs and still need human review.
- **LLM_comparison_v1/final/predictions.csv** contains the four outputs side by side for the 19 evaluation rows. The adjacent scores.csv and summary.csv contain individual and aggregate results. The JSON files preserve generated text, model revision, generation time, token counts and software versions.
- **table_repair/pipeline.py** exposes correct_table(raw_response). The repair function only receives raw Markdown. **table_repair/structure.py** implements the structural rules. **outputs/audit.jsonl** logs edits for each record. RULES.md describes switches and development experiments. PHASE_A.md is historical.
- **prompts/** contains the two prompts without source tables. The corresponding run scripts are in the two LLM_comparison folders. Both models were run on two pilot records per prompt. Only V1 was run on the 19 held-out records. No additional LLM predictions are implied.
- **evaluation/evaluate_tables.py** implements scoring. **verify_results.py** independently reruns the frozen correction and scoring code against the recorded predictions.

## Error analysis and data separation

The source has 100 rows with 93 distinct raw strings. All raw tables start with integer placeholders. In development, all 81 raw tables have more rows than their reference. Of these tables, 33 have more columns, seven have fewer and 41 have matching widths. Common issues include repeated reporting periods, units on separate lines, duplicated financial columns and section labels. An adjacent repeat can also represent a legitimate row.

The seed-42 split groups identical raw strings. Previously inspected rows and their groups were assigned to development. This leaves 81 development rows in 74 groups and 19 held-out rows in 19 groups. All 13 rows in six duplicate groups fall in development. Five groups have conflicting references. A deterministic function of raw text cannot reproduce multiple different exact answers to the same input. There are no duplicate groups in the held-out sample. Full-data inspection and aggregate baseline scoring preceded this split, so it is an internal evaluation, not an independent external test. Zero-based row IDs identify positions in the original file.

The B3 pipeline standardises whitespace and Markdown, then looks for a contiguous block of header metadata. It promotes an eligible row or selects one row covering the detected reporting periods. It removes a redundant adjacent column only under strict header and body checks. It leaves repeated data rows and numerical formatting alone. The optional B4 text deduplication raised development similarity by only 0.000254 and could remove valid repeated headings. B3 was frozen at 0.223419 on development before the held-out comparison. Its uncorrected development baseline was 0.069643.

## Model choice and prompt selection

[Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) was selected for its stated focus on structured data and table understanding. [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) provides an instruction-tuned comparison from a different family at a similar parameter scale. Both ran one at a time on a Tesla T4 using 4-bit NF4 weights, double quantization, FP16 computation, native chat templates, greedy decoding and a 6,144-token output cap. No reference was included in either prompt. No LLM was fine-tuned.

V1 gives concise instructions for reconstructing headers and preserving financial information. V2 adds a description-column convention, detailed constraints and a final consistency check. Pilot scores for rows 0 and 1 were as follows.

| Prompt | Unchanged | B3 | Qwen | Mistral | Mean across LLMs |
|---|---:|---:|---:|---:|---:|
| V1 | 0.022599 | 0.153374 | 0.121212 | 0.033520 | 0.077366 |
| V2 | 0.022599 | 0.153374 | 0.036364 | 0.042680 | 0.039522 |

V1 had the higher two-model mean and was selected for both models. The pilot was small and both references had an index column. The result gives limited evidence about which prompt would generalise better.

## Scoring and held-out results

For each position in either table, compare the sets of whitespace-separated tokens with Jaccard, the size of their intersection divided by the size of their union. Keep punctuation, case and emphasis. Two present empty cells score one. Missing or extra positions and empty versus non-empty pairs score zero. Include headers. Skip a recognised delimiter on the second table line. Ignore lines without an unescaped pipe. These are implementation choices. The primary score sums similarities across records and divides by all compared positions. The secondary score gives each record equal weight. Different output shapes change the cell denominator.

| Method | Positions | Cell-weighted | Record mean | Better / tied / worse than raw |
|---|---:|---:|---:|---:|
| Unchanged | 3,619 | 0.081382 | 0.076612 | — |
| B3 | 3,530 | 0.169259 | 0.186628 | 9 / 9 / 1 |
| Qwen | 3,332 | 0.319450 | 0.304898 | 17 / 0 / 2 |
| Mistral | 3,302 | 0.188367 | 0.174150 | 15 / 0 / 4 |

Qwen gained 0.238068 over raw on the primary metric. B3 outranked Mistral when tables were weighted equally. Mean generation times were 67.82 seconds for Qwen and 73.91 seconds for Mistral, excluding model loading and input tokenisation. No generation reached the output cap.

## Where the approaches failed

- **Row 9.** The reference includes a leading level_0 index. B3 retains the description and amount cells but omits this index. Qwen also gives three header cells over four-cell data rows and keeps a units row. Its score falls to 0.0172. A small shift can invalidate many positional matches.
- **Row 13.** The source splits date ranges across rows. B3 promotes a units row. Qwen reconstructs the date ranges but omits the reference index. Mistral uses line items such as revenue and gross profit as column headings, scoring 0.0053.
- **Row 45.** B3 leaves numeric placeholders above a noisy period label. Qwen scores 0.6252 yet lacks the required second-line separator. Row 46 shows a stronger Qwen result at 0.9524.
- **Row 64.** Qwen expands the three-column structure into six headings for assets, equity and totals, dropping below the raw score.

The parser found unequal row widths in three Qwen outputs and one Mistral output. Two Qwen outputs lacked a recognised second-line separator. Sixteen Mistral outputs contained ignored non-table lines, such as prose or code fences. The scoring parser can therefore give credit to malformed Markdown. No generated answer was manually repaired before scoring. Checks on shape and a dedicated review of amounts, signs, dates and units are important before financial use.

## Reproduce on CPU

Use Python 3.11 or 3.12 in this directory. Supply the original, unmodified assignment CSV separately. Its path is called input.csv below. The reference file is omitted from the archive.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t .
python -m unittest discover -s evaluation -p "test_*.py"
python verify_results.py --csv "input.csv"
```

These commands install pandas, run both test suites and reproduce the saved results from the original CSV and archived model generations. No model download is needed. Verification includes input fingerprints, B3 output equality, prompt/input keys, prediction text and every archived score. It does not authenticate the origin of model generations.

```sh
python run_corrections.py --csv "input.csv" --out outputs/recreated.csv --audit outputs/recreated.jsonl
python dev_run.py --csv "input.csv"
```

The first command regenerates all 100 corrections from raw_response. The second repeats the development comparison. The frozen assignments and split summary are in outputs. The split generator is make_split.py.

## Optional GPU regeneration

Use a separate CUDA environment with a compatible PyTorch build. The original GPU run used torch 2.14.1+cu130 and Transformers 4.57.6. Install requirements-llm.txt. For a fresh comparison from the package root, run the following commands.

```sh
python LLM_comparison_v1/run_llms.py qwen final . "input.csv" rerun_v1 --confirm-final-heldout
python LLM_comparison_v1/run_llms.py mistral final . "input.csv" rerun_v1 --confirm-final-heldout
python LLM_comparison_v1/run_llms.py compare final . "input.csv" rerun_v1 --confirm-final-heldout
```

These commands generate the two model outputs and then compare them with B3 and the original. Use pilot in place of final and omit the confirmation flag to reproduce the pilot. For V2 use LLM_comparison_v2/run_llms_v2.py and rerun_v2 for the pilot. The archived JSON files record model revisions. The generation scripts resolve model IDs at runtime, so library or checkpoint changes can affect regeneration. Use separate output directories for new runs.
