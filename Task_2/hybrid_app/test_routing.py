import unittest
from unittest.mock import patch
from hybrid import Hybrid, CHUNK


class Routing(unittest.TestCase):
    @patch('hybrid.Whisper')
    def test_both_routes(self, whisper):
        from unittest.mock import Mock
        router, bn, en = Mock(), Mock(), Mock()
        router.run.side_effect = ['bn', 'en', 'bn']
        bn.run.return_value = 'বাংলা'
        en.run.return_value = 'English'
        whisper.side_effect = [router,bn,en]
        model=Hybrid('weights')
        self.assertEqual(model.single(bytes(CHUNK+1)), ('বাংলা English','bn'))
        self.assertEqual(model.single(bytes(8000)), ('বাংলা','bn'))
        self.assertEqual(whisper.call_count,3)
        self.assertEqual(whisper.call_args_list[1].args[0].name,'bangla_model')
        self.assertEqual(whisper.call_args_list[2].args[0].name,'english_model')
