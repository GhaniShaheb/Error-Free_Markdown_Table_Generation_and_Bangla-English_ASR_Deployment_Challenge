# TechnoHaven AI/ML assessment

**Ismaeel Ghani** · 23 December 2026

## 1. Financial table repair

[Method, experiments and reproduction](Task_1/README.md) · [100 corrected Markdown tables](Task_1/corrected_tables.md) · [Held-out scores](Task_1/LLM_comparison_v1/final/summary.csv)

The B3 rule-based pipeline produced the full set of candidate corrections. On the same 19 reserved rows, pooled cell Jaccard was 0.081382 for unchanged input, 0.169259 for B3, 0.319450 for Qwen and 0.188367 for Mistral. The LLM comparison covers those 19 rows. Financial values still require review. To verify the scores, supply the original assignment CSV as described in the Task 1 README.

## 2. Bangla and English speech recognition

[Evaluation, setup and screenshots](Task_2/README.md) · [Training and evaluation notebook](Task_2/Task2_ASR.ipynb) · [Local application](Task_2/hybrid_app/README.md)

The system uses Whisper Tiny for language routing, Whisper Base with a merged LoRA adapter for Bangla, and Whisper Large V3 Turbo for English. On 60,399 test clips, English WER was 3.90% and Bangla WER was 119.49%. Bangla transcripts are unreliable even when language detection succeeds.

[Download the model checkpoint from Google Drive](https://drive.google.com/file/d/1LdFAI-kuQAxsb9BIibCKfVOB2g_03qq9/view?usp=sharing). The checkpoint and source datasets are distributed separately. Use the Windows instructions in the Task 2 README to run the app without retraining.

## Review notes

Each task has separate dependencies. The notebook includes selected outputs from the original Kaggle execution. Task 1 contains financial examples from the assessment. Keep the submission private.
