import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.compare import compare
from evaluation.metrics import topk


class TestMetrics(unittest.TestCase):
    def test_topk_and_ties(self):
        scores = np.zeros((4, 6))
        # 同分时排名为 0..5，真值分别排在第 1、2、5、6 位。
        self.assertEqual(topk(scores, np.array([0, 1, 4, 5])), {"top1": 25, "top5": 75})

    def test_bad_inputs(self):
        for labels in ([0, 1], [0.1], [-1], [5]):
            with self.assertRaises(ValueError):
                topk(np.zeros((1, 5)), np.array(labels))
        with self.assertRaises(ValueError):
            topk(np.full((1, 5), np.nan), np.array([0]))


class TestComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref, self.test = Path(tmp.name) / "reference", Path(tmp.name) / "test"
        self.golden = dict(images=np.zeros((2, 3)), token_ids=np.arange(5),
                           image_features=np.eye(2), text_features=np.eye(5, 2))
        self.pred = dict(sample_ids=[0, 1], labels=[0, 1], prompts=list("abcde"),
                         weights_sha256="abc", logits=np.eye(2, 5))
        self.write(self.ref)

    def write(self, path):
        path.mkdir(exist_ok=True)
        np.savez(path / "golden.npz", **self.golden)
        np.savez(path / "predictions.npz", **self.pred)

    def test_delta_and_agreement(self):
        self.pred["logits"][0, 1] = 2
        self.write(self.test)
        result = compare(self.ref, self.test)
        self.assertEqual(result["delta_pp"], {"top1": -50, "top5": 0})
        self.assertEqual(result["top1_agreement_pct"], 50)
        self.assertEqual(result["logits"]["max_abs"], 2)

    def test_mismatched_runs(self):
        for key in ("sample_ids", "labels", "prompts", "weights_sha256", "images", "token_ids"):
            with self.subTest(key=key):
                source = self.golden if key in self.golden else self.pred
                previous = source[key]
                source[key] = "different"
                self.write(self.test)
                with self.assertRaisesRegex(ValueError, key):
                    compare(self.ref, self.test)
                source[key] = previous
