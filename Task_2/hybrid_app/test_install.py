from pathlib import Path
import tempfile, unittest, zipfile, json
import prepare


class ArchiveTests(unittest.TestCase):
    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source.zip'
            target=Path(tmp)/'models'
            with zipfile.ZipFile(source,'w') as z:
                for name,size in prepare.MODELS.items():
                    z.writestr(name+'/config.json',json.dumps(dict(model_type='whisper',d_model=size)))
                    for f in ['processor_config.json','tokenizer_config.json','tokenizer.json',
                              'model.safetensors','generation_config.json']:
                        z.writestr(name+'/'+f,b'x')
                z.writestr('../escaped',b'unsafe')
            prepare.install(source,target)
            self.assertFalse((target.parent/'escaped').exists())
            self.assertTrue((target/'english_model/model.safetensors').exists())

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'other.zip'
            target=Path(tmp)/'models'
            with zipfile.ZipFile(source,'w') as z:
                z.writestr('final_metrics.csv',b'x')
            with self.assertRaises(FileNotFoundError):
                prepare.install(source,target)
            self.assertFalse(target.exists())
