import logging
from pathlib import Path
from fastapi import FastAPI, UploadFile, HTTPException
from pydantic import BaseModel
from typing import Literal
from inference import AudioError, LIMIT, MODEL, DEVICE, transcribe, load_model

app = FastAPI(title='Bangla and English ASR', version='1.0')


class Result(BaseModel):
    transcription: str
    language: Literal['bn','en']
    latency_ms: float


@app.get('/health')
def health():
    return {'status':'online','model':Path(MODEL).name,'device':DEVICE,'loaded':bool(load_model.cache_info().currsize)}


@app.post('/transcribe', response_model=Result)
def predict(file: UploadFile):
    try:
        return transcribe(file.file.read(LIMIT+1), file.filename or 'invalid')
    except AudioError as e:
        raise HTTPException(e.code, str(e)) from e
    except Exception as e:
        logging.exception('ASR failure')
        raise HTTPException(503, 'Model unavailable. Check the API terminal and local checkpoint.') from e
