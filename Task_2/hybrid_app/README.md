# Bilingual speech recognition · Windows deployment

Extract this folder under Task_2 next to the Python 3.12 .venv directory. Use CMD with that environment activated. The Kaggle checkpoint ZIP is a separate download. Leave it in Downloads or pass its full quoted path to prepare.py.

## First run

```cmd
cd hybrid_app
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover
python prepare.py
set PYTHONUTF8=1
python inference.py sample.wav
start.cmd
```

The commands install inference dependencies, check the environment, run offline tests, verify and extract the archive, transcribe the included English sample, then launch both local services. Keep the terminals open. Stop each with Ctrl+C. Existing checkpoint folders are checked and preserved. The installer checks expected file structure, architecture widths and ZIP read integrity. Actual model loading happens during transcription.

## Using the service

Open http://127.0.0.1:8501 and upload a recording or use the microphone. API documentation is at http://127.0.0.1:8000/docs. For separate launches use `python -m uvicorn api:app --host 127.0.0.1 --port 8000` and `python -m streamlit run app.py --server.address 127.0.0.1` in separate activated terminals. Test the running endpoint in CMD.

```cmd
curl.exe -F "file=@sample.wav" http://127.0.0.1:8000/transcribe
```

This sends a multipart audio upload. The response contains transcription, language (bn or en) and latency_ms. The timer covers decoding, resampling, any cold model loads, inference and lock waits. It excludes HTTP transport. Repeat requests to measure warm latency. Screenshots should show an actual result for each language.

## Design and limits

Whisper Tiny chooses between Bangla and English on each 30-second chunk. The merged Whisper Base LoRA model handles Bangla and Whisper Turbo handles English. Each specialist chooses its own decoder language exactly as in the Kaggle hybrid. The response reports the first chunk's routing decision. Mixed-language speech and unsupported languages can be misclassified. Bangla recognition remains unreliable.

The API accepts 0.25–60 seconds of mono or stereo WAV, MP3 or FLAC at 8–96 kHz up to 20 MiB. The Python transcribe function also accepts encoded bytes and mono float arrays at 16 kHz. Input is converted to 16 kHz mono. Only local model files are used. CPU FP32 is the default. With a CUDA-enabled torch installation and sufficient memory, set ASR_DEVICE=cuda:0 before launch for FP16. Local timings and outputs may differ from Kaggle batch inference. Never commit the checkpoint or evaluation audio to Git. This package covers inference and deployment. Keep the separate training notebook and evaluation code with the assignment.
