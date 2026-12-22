"""Verify the Kaggle export before installing its three model folders."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
TARGET = ROOT/'final_hybrid_checkpoint'
MODELS = {'language_detector':384,'bangla_model':512,'english_model':1280}


def verify(folder):
    for name, size in MODELS.items():
        path = folder/name
        config = json.loads((path/'config.json').read_text(encoding='utf8'))
        if config.get('model_type') != 'whisper' or config.get('d_model') != size:
            raise ValueError('Unexpected model in '+name)
        for file in ['model.safetensors','tokenizer.json','tokenizer_config.json','generation_config.json']:
            if not (path/file).is_file() or not (path/file).stat().st_size:
                raise ValueError(f'Missing or empty {name}/{file}')
        if not any((path/f).is_file() for f in ['processor_config.json','preprocessor_config.json']):
            raise ValueError('Missing processor in '+name)
        print(name, 'files present')


def install(source, target=TARGET):
    if target.exists():
        print('Checking existing checkpoint. No files overwritten.')
        verify(target)
        return
    if not source.is_file():
        raise FileNotFoundError(f'Wait for the download or pass the full ZIP path to prepare.py. Missing {source}')
    with zipfile.ZipFile(source) as z, tempfile.TemporaryDirectory(dir=target.parent) as temp:
        selected = []
        for item in z.infolist():
            parts = item.filename.split('/')
            if item.is_dir():
                continue
            if not (parts==['config.json'] or (len(parts)==2 and parts[0] in MODELS)):
                continue
            if any(c in item.filename for c in ('\\',':')) or parts[-1] in ('.','..',''):
                raise ValueError('Invalid filename')
            selected.append(item)
        size = sum(item.file_size for item in selected)
        if size > 5*1024**3 or shutil.disk_usage(temp).free < size:
            raise ValueError('Unexpected archive size or insufficient disk space')
        for item in selected:
            path = Path(temp)/item.filename
            path.parent.mkdir(exist_ok=True)
            with z.open(item) as src, path.open('xb') as dst:
                shutil.copyfileobj(src,dst,1024**2)
        verify(Path(temp))
        Path(temp).rename(target)


if __name__ == '__main__':
    install(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads'/'final_hybrid_checkpoint.zip')
    print('Checkpoint ready for inference test.')
