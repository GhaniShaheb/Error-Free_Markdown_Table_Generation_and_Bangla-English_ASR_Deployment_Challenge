"""Offline tests. The model is stubbed. Audio decoding and HTTP handling are real."""
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from api import app
from inference import preprocess, AudioError, check_size, LIMIT


def audio(fmt='WAV', rate=32000, length=1, silent=False):
    stream = BytesIO()
    signal=np.sin(np.arange(int(rate*length))*0.03)*(0 if silent else 0.4)
    sf.write(stream,np.stack((signal,signal),axis=1),rate,format=fmt)
    return stream.getvalue()


class Checks(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)

    def send(self,data,name='clip.wav'):
        return self.client.post('/transcribe',files={'file':(name,data)})

    def test_formats(self):
        for fmt in ('WAV','FLAC','MP3'):
            a=preprocess(audio(fmt), 'clip.'+fmt)
            self.assertEqual(a.shape,(16000,))
            self.assertEqual(a.dtype,np.float32)

    def test_pcm(self):
        self.assertEqual(len(preprocess(np.ones(16000,dtype='float32'))),16000)

    def test_bad_type(self):
        self.assertEqual(self.send(audio(),'clip.txt').status_code,415)
        self.assertEqual(self.send(audio(),'clip.mp3').status_code,415)

    def test_short_long(self):
        for n in (0.1,61):
            self.assertEqual(self.send(audio(rate=8000,length=n)).status_code,422)

    def test_invalid(self):
        for blob in (b'',b'broken',audio(silent=True)):
            self.assertEqual(self.send(blob).status_code,422)

    def test_size(self):
        with self.assertRaises(AudioError) as ctx:
            check_size(LIMIT+1)
        self.assertEqual(ctx.exception.code,413)

    @patch('inference.load_model')
    def test_contract(self,loader):
        for lang,text in [('bn','আমি ভালো আছি'),('en','Good morning')]:
            loader.return_value.single.return_value=(text,lang)
            r=self.send(audio())
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json()['language'],lang)
            self.assertEqual(r.json()['transcription'],text)
            self.assertGreater(r.json()['latency_ms'],0)

    @patch('inference.load_model')
    def test_unknown_language(self,loader):
        loader.return_value.single.return_value=('','fr')
        self.assertEqual(self.send(audio()).status_code,422)

    def test_missing(self):
        self.assertEqual(self.client.post('/transcribe').status_code,422)

    def test_health(self):
        self.assertEqual(self.client.get('/health').status_code,200)


if __name__=='__main__':
    unittest.main()
