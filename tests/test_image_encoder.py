import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("jittor"), "需要 Jittor 环境")
class TestImageEncoder(unittest.TestCase):
    def test_token_order(self):
        import jittor as jt
        from jittor_clip.image_encoder import build_image_tokens

        patches = jt.array(np.arange(16, dtype=np.float32).reshape(2, 2, 2, 2))
        positions = jt.array(np.arange(5, dtype=np.float32).reshape(5, 1).repeat(2, axis=1))
        tokens = build_image_tokens(patches, jt.array([-1., -2.]), positions)
        expected = [[[-1, -2], [1, 5], [3, 7], [5, 9], [7, 11]],
                    [[-1, -2], [9, 13], [11, 15], [13, 17], [15, 19]]]
        np.testing.assert_array_equal(tokens.numpy(), expected)
