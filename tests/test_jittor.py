import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("jittor"), "需要 Jittor 环境")
class TestJittorHead(unittest.TestCase):
    def test_scaled_cosine(self):
        import jittor as jt
        from jittor_clip.model import CLIP

        model = CLIP(jt.nn.Identity(), jt.nn.Identity(), jt.array([np.log(2.0)]).float32())
        images = jt.array([[2., 0.], [0., -4.]])
        texts = jt.array([[3., 0.], [0., 1.], [3., 4.]])
        np.testing.assert_allclose(model(images, texts).numpy(),
                                   [[2, 0, 1.2], [0, -2, -1.6]], atol=1e-6)

    def test_quick_gelu(self):
        import jittor as jt
        from jittor_clip.transformer import quick_gelu

        x = np.array([-1., 0., 1.], dtype=np.float32)
        np.testing.assert_allclose(quick_gelu(jt.array(x)).numpy(),
                                   x / (1 + np.exp(-1.702 * x)), atol=1e-6)
