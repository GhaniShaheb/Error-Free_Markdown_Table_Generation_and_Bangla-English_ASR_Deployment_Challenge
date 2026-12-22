"""Local bilingual speech recognition. Run python inference.py sample.wav."""
import argparse
from functools import lru_cache
import io
import json
from math import gcd
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

LIMIT = 20 * 1024 * 1024
RATE = 16000
MAX_SECONDS = 60
FORMATS = {'.wav': ('WAV','WAVEX'), '.mp3': ('MP3','MPEG'), '.flac': ('FLAC',)}
MODEL = os.getenv('ASR_MODEL', str(Path(__file__).resolve().parent / 'final_hybrid_checkpoint'))
DEVICE = os.getenv('ASR_DEVICE','cpu')
LOCK = Lock()


class AudioError(ValueError):
    def __init__(self, message, code=422):
        super().__init__(message)
        self.code = code


def check_size(size):
    if size > LIMIT:
        raise AudioError("File exceeds 20 MiB.", 413)
    if not size:
        raise AudioError("The audio file is empty.")


def preprocess(source, filename=None):
    """Accept a path, encoded file bytes, or a mono float PCM array at 16 kHz."""
    if isinstance(source, np.ndarray):
        if source.ndim != 1 or not np.issubdtype(source.dtype, np.floating):
            raise AudioError("PCM must be a mono floating-point array at 16 kHz.")
        signal, sr = source, RATE
    else:
        if isinstance(source, (str, Path)):
            path = Path(source)
            check_size(path.stat().st_size)
            filename = path.name
            with path.open('rb') as f:
                source = f.read(LIMIT + 1)
        check_size(len(source))
        ext = Path(filename).suffix.lower() if filename else None
        if ext is not None and ext not in FORMATS:
            raise AudioError("Choose WAV, MP3 or FLAC.", 415)
        try:
            with sf.SoundFile(io.BytesIO(source)) as f:
                formats = FORMATS[ext] if ext else sum(FORMATS.values(), ())
                if f.format not in formats:
                    raise AudioError("File contents do not match the audio format.", 415)
                sr = f.samplerate
                if f.channels not in (1, 2) or not 8000 <= sr <= 96000:
                    raise AudioError("Use mono or stereo audio between 8 and 96 kHz.")
                signal = f.read(MAX_SECONDS * sr + 1, dtype='float32', always_2d=True).mean(axis=1)
        except (RuntimeError, OSError) as e:
            raise AudioError("Cannot decode audio. Check the file and try again.") from e
    if not 0.25 <= len(signal)/sr <= MAX_SECONDS:
        raise AudioError("Choose a clip between 0.25 and 60 seconds.")
    if not np.isfinite(signal).all() or np.max(np.abs(signal)) < 1e-6:
        raise AudioError("Audio is silent or contains invalid samples.")
    if sr != RATE:
        divisor = gcd(sr, RATE)
        signal = resample_poly(signal, RATE//divisor, sr//divisor)
    return np.ascontiguousarray(signal, dtype=np.float32)


@lru_cache(maxsize=1)
def load_model():
    from hybrid import Hybrid
    return Hybrid(MODEL,DEVICE,os.getenv("ASR_FP16","1")=="1")


def transcribe(source, filename=None):
    start = perf_counter()
    signal = preprocess(source, filename)
    with LOCK:
        model = load_model()
        text, language = model.single(signal)
        if language not in ('bn', 'en'):
            raise AudioError("Language outside the supported pair.")
    if not text:
        raise AudioError("No speech was transcribed. Try a clearer recording.")
    return dict(transcription=text, language=language,
                latency_ms=round((perf_counter()-start)*1000, 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    args = parser.parse_args()
    print(json.dumps(transcribe(args.audio), ensure_ascii=False))
