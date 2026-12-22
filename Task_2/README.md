# Bangla and English speech recognition

This project accepts audio files and microphone recordings, identifies Bangla or English, and returns a transcript and server latency. The Windows demo runs locally through FastAPI and Streamlit.

**Result.** English transcription reached 3.90% word error rate (WER). Bangla recognition remains unreliable at 119.49% WER. The microphone example below shows why a correctly detected language alone cannot establish transcript quality.

**Model checkpoint** — [Download the three-model ZIP from Google Drive](https://drive.google.com/file/d/1LdFAI-kuQAxsb9BIibCKfVOB2g_03qq9/view?usp=sharing)

## Final test

The frozen pipeline processed 60,399 recordings in 2.88 hours on two Tesla T4 GPUs using FP16 and batches of eight. Each GPU processed a disjoint half of the test manifest. The evaluation checked the combined audio paths against the manifest.

| Language | Clips | WER | CER | Word accuracy | Language accuracy | RTFx |
|---|---:|---:|---:|---:|---:|---:|
| Bangla | 31,043 | 119.49% | 85.36% | −19.49% | 87.18% | 15.26× |
| English | 29,356 | 3.90% | 1.80% | 96.10% | 99.92% | 16.37× |

Both languages had zero audio read errors. The evaluation included 51 empty Bangla predictions and one empty English prediction.

Macro WER was **61.70%**, the unweighted mean of the two language WERs. This average hides a substantial gap between languages.

- WER divides word substitutions, deletions and insertions by the number of reference words. CER uses the same calculation over characters. Both use normalized text and pool counts within each language.
- Word accuracy equals 100% minus WER. Insertions can push WER above 100%, producing a negative score.
- Language accuracy measures how often the first chunk's predicted language matched the dataset label.
- RTFx divides audio duration by processing time. Timed batches include reading, preprocessing, routing and transcription. The denominator sums batch processing times across workers. It excludes initial model loading and differs from total wall time on two concurrent GPUs.

## Data and preprocessing

The project uses only the original training material from [DL Sprint – BUET CSE Fest 2022](https://www.kaggle.com/competitions/dlsprint/data) and [Mozilla Common Voice](https://www.kaggle.com/datasets/mozillaorg/common-voice). The Bangla source uses train.csv and train_files with path and sentence. The English source uses cv-valid-train.csv and cv-valid-train with filename and text. The loader resolves file paths independently and adds a language label before combining records.

Audio is downmixed to mono and resampled to 16 kHz. Text preprocessing normalizes Unicode, whitespace and punctuation and lowercases English. Grouping by normalized transcript within language keeps repeated sentences together. This split does not guarantee speaker independence or exclude prior exposure during model pretraining.

| Language | Train | Validation | Test |
|---|---:|---:|---:|
| Bangla | 144,864 | 31,043 | 31,043 |
| English | 137,042 | 29,378 | 29,356 |
| Total | 281,906 | 60,421 | 60,399 |

## Model development

Tiny provided a lightweight baseline and Base offered a manageable fine-tuning target. Whisper Base used LoRA on query and value projections with rank 16, alpha 32 and dropout 0.05. The training design sampled 4,000 Bangla and 1,000 English clips from training only, using seed 42, batch size eight and one epoch. The adapter was merged into Base for inference. Turbo provided a larger pretrained comparison and produced the lowest English WER.

The following results use the same 64 validation clips per language. Model selection used equal weight for each language. The hybrid row reports actual audio inference.

| Model | Bangla WER | English WER | Macro WER |
|---|---:|---:|---:|
| Whisper Tiny | 278.71% | 14.55% | 146.63% |
| Whisper Base | 213.94% | 10.41% | 112.17% |
| Base with LoRA | 102.45% | 44.63% | 73.54% |
| Whisper Large V3 Turbo | 154.06% | 2.98% | 78.52% |
| Hybrid | 102.76% | 2.98% | 52.87% |

LoRA reduced Bangla insertions from 744 to 29 relative to Base, but substitutions remained frequent and English WER rose. Turbo produced mixed scripts and repetition. Supplying the known Bangla language during a separate diagnostic reduced Turbo WER to 113.63%. The deployed pipeline uses only audio to select a route.

Tiny selects between Bangla and English using decoder scores. Its two-language routing simulation tied Base on macro WER while using a smaller detector. Each 30-second chunk goes to the merged Base model for Bangla or Turbo for English. The selected model performs its own language prompt selection. The UI displays Tiny's decision for the first chunk. Longer clips and code-switching can produce inconsistent results.

### Precision experiment

The same 12 validation clips per language were timed individually on the LoRA component. These measurements isolate precision changes in that component. They do not establish a whole-pipeline speedup.

| Language | FP32 → FP16 latency | FP32 → FP16 RTFx | FP32 → FP16 WER |
|---|---:|---:|---:|
| Bangla | 703.71 → 662.28 ms | 7.42 → 7.89 | 96.69 → 99.17% |
| English | 173.22 → 158.45 ms | 24.76 → 27.06 | 25.51 → 25.51% |

FP16 reduced average latency in this sample. Bangla WER rose by 2.48 percentage points. The final GPU run used FP16. The local CPU demo uses FP32.

## Reproduction

Open [Task2_ASR.ipynb](Task2_ASR.ipynb) in a fresh Kaggle session with both inputs attached, Internet access for initial weights and two T4 GPUs. Run sections 1–5 in order for training and validation. Section 6 runs the frozen test and exports the models. The root requirements.txt covers training and deployment. The smaller hybrid_app/requirements.txt covers local inference. Keep test results separate from model selection.

### Windows inference

From the Task_2 directory in CMD with Python 3.12 installed, place the checkpoint ZIP in Downloads or pass its quoted path to prepare.py.

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
cd hybrid_app
python -m pip install -r requirements.txt
python -m unittest discover
python prepare.py
set PYTHONUTF8=1
python inference.py sample.wav
```

These commands create an environment, install deployment dependencies, run offline tests, extract the models and transcribe the included clip. Existing installations can reuse their activated environment. The Python transcribe function accepts file paths, encoded bytes or mono float arrays at 16 kHz.

### API and interface

```cmd
start.cmd
```

The launcher starts FastAPI and Streamlit. Leave both terminals open. Press Enter at the optional Streamlit email prompt. Visit http://127.0.0.1:8501 for the app and http://127.0.0.1:8000/docs for the API. To start the services separately, run `python -m uvicorn api:app --host 127.0.0.1 --port 8000` and `python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501` in two activated terminals inside hybrid_app.

```cmd
curl.exe -F "file=@sample.wav" http://127.0.0.1:8000/transcribe
```

This sends a multipart file to the same endpoint used by Streamlit through requests. The following JSON shows the response format using the observed English UI result rounded to milliseconds.

```json
{"transcription":"This is a short test of the speech recognition system, we are ready to begin.","language":"en","latency_ms":7357}
```

The server accepts WAV, MP3 and FLAC files up to 20 MiB and 0.25–60 seconds. It validates file contents, duration, channels and sample rate. Invalid uploads return a 4xx response. Model failures return 503. Server latency includes preprocessing and any model loading on that request. It excludes browser upload time.

## Local demonstration

### English file upload

The application identified English and transcribed the sample correctly in 7,357 ms on CPU. This is one observed request.

![English file upload and transcription](docs/english.webp)

### Bangla microphone recording

The detector selected Bangla and the server returned a response in 1,903 ms. The transcript was inaccurate. This example demonstrates a recognition failure even when routing succeeds.

![Bangla microphone test with inaccurate transcript](docs/bangla.webp)

## Next experiments

Evaluate a Bangla-specialized model on a leakage-checked development set, compare decoding settings for repeated output and measure performance on unseen speakers. Larger validation samples and separate cold and warm timings would improve confidence in deployment estimates. Any further tuning should use fresh evaluation data for an independent final comparison.
