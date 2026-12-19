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


@unittest.skipUnless(importlib.util.find_spec("jittor"), "需要 Jittor 环境")
class TestTransformer(unittest.TestCase):
    def test_shape_and_parameter_layout(self):
        import jittor as jt
        from jittor_clip.transformer import Transformer

        model = Transformer(width=8, layers=2, heads=2)
        x = np.linspace(-1, 1, 2 * 4 * 8, dtype=np.float32).reshape(2, 4, 8)
        y = model(jt.array(x))
        self.assertEqual(tuple(y.shape), (2, 4, 8))
        self.assertTrue(np.isfinite(y.numpy()).all())

        state = model.state_dict()
        expected = {
            "resblocks.0.attn.in_proj_weight": (24, 8),
            "resblocks.0.attn.in_proj_bias": (24,),
            "resblocks.0.attn.out_proj.weight": (8, 8),
            "resblocks.0.attn.out_proj.bias": (8,),
            "resblocks.0.ln_1.weight": (8,),
            "resblocks.0.ln_1.bias": (8,),
            "resblocks.0.mlp.c_fc.weight": (32, 8),
            "resblocks.0.mlp.c_fc.bias": (32,),
            "resblocks.0.mlp.c_proj.weight": (8, 32),
            "resblocks.0.mlp.c_proj.bias": (8,),
            "resblocks.0.ln_2.weight": (8,),
            "resblocks.0.ln_2.bias": (8,),
            "resblocks.1.attn.in_proj_weight": (24, 8),
        }
        self.assertEqual(len(state), 24)
        for key, shape in expected.items():
            self.assertIn(key, state)
            self.assertEqual(tuple(state[key].shape), shape)

    def test_additive_mask_blocks_future_tokens(self):
        import jittor as jt
        from jittor_clip.transformer import Transformer

        model = Transformer(width=8, layers=2, heads=2)
        rng = np.random.RandomState(0)
        x = rng.normal(size=(2, 5, 8)).astype(np.float32)
        changed = x.copy()
        # 只改一个特征维度：整行加同一常数会被 LayerNorm 减均值抵消，测不出掩码。
        changed[:, 4, 3] += 1.0
        mask = jt.array(np.triu(np.full((5, 5), -np.inf, dtype=np.float32), 1))

        masked_a = model(jt.array(x), mask).numpy()
        masked_b = model(jt.array(changed), mask).numpy()
        self.assertTrue(np.isfinite(masked_a).all())
        np.testing.assert_allclose(masked_a[:, :4], masked_b[:, :4], atol=1e-5)
        self.assertFalse(np.allclose(masked_a[:, 4], masked_b[:, 4]))

        # 无掩码对照：同一扰动应影响此前位置，证明扰动未被 LayerNorm 抵消。
        free_a = model(jt.array(x)).numpy()
        free_b = model(jt.array(changed)).numpy()
        self.assertFalse(np.allclose(free_a[:, :4], free_b[:, :4]))

    def test_rejects_bad_input(self):
        import jittor as jt
        from jittor_clip.transformer import Transformer

        with self.assertRaises(ValueError):
            Transformer(width=8, layers=1, heads=3)
        model = Transformer(width=8, layers=1, heads=2)
        with self.assertRaises(ValueError):
            model(jt.zeros((2, 4, 7)))
        with self.assertRaises(ValueError):
            model(jt.zeros((2, 4, 8)), jt.zeros((3, 3)))
