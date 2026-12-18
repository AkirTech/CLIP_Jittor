"""D 的数值验证测试：不需要预训练权重或任一模型框架。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from verification.compare_layers import compare_layers
from verification.golden import compare_golden
from verification.weights import fingerprint


class TestConsistency(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = Path(tmp.name) / "torch"
        self.test = Path(tmp.name) / "jittor"
        self.ref.mkdir()
        self.test.mkdir()

    def test_named_layers(self):
        a = self.ref / "intermediate.npz"
        b = self.test / "intermediate.npz"
        values = {"visual.block.00": [1., 2.], "text.block.00": [0., 1.]}
        np.savez(a, **values)
        np.savez(b, **{"text.block.00": [0., 1.], "visual.block.00": [1., 3.]})
        result = compare_layers(a, b)
        self.assertEqual(list(result), list(values))
        self.assertEqual(result["visual.block.00"], {"max_abs": 1., "mean_abs": 0.5})
        self.assertEqual(result["text.block.00"]["max_abs"], 0.)

    def test_bad_checkpoints(self):
        a = self.ref / "intermediate.npz"
        b = self.test / "intermediate.npz"
        np.savez(a, layer=[1., 2.])
        for candidate in ({}, {"layer": [1., 2.], "extra": [1.]},
                          {"layer": [[1., 2.]]}, {"layer": [np.inf, 2.]}):
            with self.subTest(candidate=candidate):
                np.savez(b, **candidate)
                with self.assertRaisesRegex(ValueError, "layer|extra"):
                    compare_layers(a, b)

    def test_fixed_batch_ignores_later_rows(self):
        for path in (self.ref, self.test):
            np.savez(path / "golden.npz", images=[[1.]], token_ids=[[1], [2]],
                     image_features=[[1., 0.]], text_features=np.eye(2))
        scores = np.eye(2)
        other = scores.copy()
        other[1] = 0
        result = compare_golden(self.ref, self.test, scores, other)
        self.assertEqual(result["logits"]["max_abs"], 0.)
        with self.assertRaisesRegex(ValueError, "数量"):
            compare_golden(self.ref, self.test, scores, other[:, :1])

    def test_source_digest_precedes_scalar_conversion(self):
        state = {"logit_scale": np.array(1., dtype=np.float32), "proj": np.eye(2)}
        digest = fingerprint(state)
        self.assertEqual(digest, fingerprint(dict(reversed(list(state.items())))))
        state["logit_scale"] = state["logit_scale"].reshape(1)
        self.assertNotEqual(digest, fingerprint(state))
