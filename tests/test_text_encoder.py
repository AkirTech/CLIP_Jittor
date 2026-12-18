import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("jittor"), "需要 Jittor 环境")
class TestTextEncoder(unittest.TestCase):
    def test_causal_mask(self):
        from jittor_clip.text_encoder import causal_mask

        expected = [[0, -np.inf, -np.inf], [0, 0, -np.inf], [0, 0, 0]]
        np.testing.assert_array_equal(causal_mask(3).numpy(), expected)
        with self.assertRaises(ValueError):
            causal_mask(0)
