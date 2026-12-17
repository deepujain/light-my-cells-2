"""Small CPU checks using generated input. Run from work/v7."""
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from model7 import FocusModel
from scoring import norm, metrics, mock
from release.runtime import CHANNELS, tiled

class BestFocusTests(unittest.TestCase):
    def test_output(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        with torch.no_grad():
            prediction, aux = FocusModel(24).eval()(torch.rand(1,1,128,160))
        self.assertEqual(tuple(prediction.shape), (1,4,128,160))
        self.assertEqual(tuple(aux.shape), (1,4))
        self.assertTrue(((prediction >= 0) & (prediction <= 1)).all().item())

    def test_tiling(self):
        field = np.random.default_rng(7).random((289,327),dtype=np.float32)
        copies = tiled(lambda a: np.repeat(a,4,axis=1),field,tile=192,halo=32,adaptive=True,flip=True)
        for channel in copies:
            np.testing.assert_array_equal(channel,field)

    def test_normalization(self):
        field = np.random.default_rng(7).normal(size=(64,64))
        self.assertEqual(len(mock),14)
        self.assertAlmostEqual(metrics(norm(field),norm(7*field+2))['PCC'],1.)

    def test_grouping(self):
        split = json.loads(Path('split.json').read_text())
        fields, images = {}, {}
        for group, rows in split.items():
            for row in rows:
                key = (row['study'],row['field'])
                self.assertEqual(fields.setdefault(key,group),group)
                self.assertEqual(images.setdefault(row['digest'],group),group)
        self.assertTrue({r['study'] for r in split['unseen']}.isdisjoint(
            {r['study'] for r in split['train']+split['val']}))

    def test_release_config(self):
        cfg = json.loads(Path('release/bundle.json').read_text())
        spec = json.loads(Path('frozen.json').read_text())
        self.assertEqual(cfg['settings'],spec['settings'])
        self.assertEqual(cfg['channels'],CHANNELS)
        self.assertEqual(set(cfg['directories']),set(CHANNELS))

if __name__ == '__main__':
    unittest.main()
