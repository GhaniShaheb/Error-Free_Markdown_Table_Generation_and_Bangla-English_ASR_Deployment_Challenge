"""Tiny routes each chunk. Each specialist retains its own language prompt selection."""
from pathlib import Path
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

LANG = ('bn','en')
CHUNK = 30 * 16000


class Whisper:
    def __init__(self, path, device, dtype):
        self.device, self.dtype = device, dtype
        self.processor = WhisperProcessor.from_pretrained(path, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=dtype, use_safetensors=True
        ).to(device).eval()
        self.model.config.use_cache = True
        self.model.generation_config.use_cache = True
        self.ids = [self.processor.tokenizer.convert_tokens_to_ids(f'<|{lang}|>') for lang in LANG]

    @torch.inference_mode()
    def run(self, wave, detect_only=False):
        packet = self.processor.feature_extractor(
            [wave], sampling_rate=16000, padding='max_length',
            return_attention_mask=True, return_tensors='pt')
        features = packet.input_features.to(device=self.device, dtype=self.dtype)
        enc = self.model.get_encoder()(features, return_dict=True)
        start = torch.tensor([[self.model.config.decoder_start_token_id]], device=self.device)
        logits = self.model(encoder_outputs=enc, decoder_input_ids=start, use_cache=False).logits
        code = LANG[logits[0,0,self.ids].argmax().item()]
        if detect_only:
            return code
        ids = self.model.generate(input_features=features, encoder_outputs=enc,
            attention_mask=packet.attention_mask.to(self.device), language=[code],
            task='transcribe', max_new_tokens=400, do_sample=False,
            num_beams=1, return_timestamps=False)
        return self.processor.batch_decode(ids, skip_special_tokens=True,
            clean_up_tokenization_spaces=False)[0].strip()


class Hybrid:
    def __init__(self, root, device='cpu', fp16=True):
        self.root = Path(root)
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Set ASR_DEVICE=cpu.')
        self.dtype = torch.float16 if self.device.type == 'cuda' and fp16 else torch.float32
        self.detector = Whisper(self.root/'language_detector',self.device,self.dtype)
        self.models = {}

    def single(self, wave):
        languages, texts = [], []
        for offset in range(0,len(wave),CHUNK):
            chunk = wave[offset:offset+CHUNK]
            lang = self.detector.run(chunk, detect_only=True)
            languages.append(lang)
            if lang not in self.models:
                folder = {'bn':'bangla_model','en':'english_model'}[lang]
                self.models[lang] = Whisper(self.root/folder,self.device,self.dtype)
            texts.append(self.models[lang].run(chunk))
        return ' '.join(texts).strip(), languages[0]
