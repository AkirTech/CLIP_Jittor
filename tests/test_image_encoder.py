import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("jittor"), "需要 Jittor 环境")
class TestImageEncoder(unittest.TestCase):
    def _model(self):
        from jittor_clip.image_encoder import ImageEncoder
        return ImageEncoder(input_resolution=8, patch_size=4, width=8, layers=2,
                            heads=2, output_dim=4)

    def test_token_order(self):
        import jittor as jt
        from jittor_clip.image_encoder import build_image_tokens

        patches = jt.array(np.arange(16, dtype=np.float32).reshape(2, 2, 2, 2))
        positions = jt.array(np.arange(5, dtype=np.float32).reshape(5, 1).repeat(2, axis=1))
        tokens = build_image_tokens(patches, jt.array([-1., -2.]), positions)
        expected = [[[-1, -2], [1, 5], [3, 7], [5, 9], [7, 11]],
                    [[-1, -2], [9, 13], [11, 15], [13, 17], [15, 19]]]
        np.testing.assert_array_equal(tokens.numpy(), expected)

    def test_forward_and_checkpoint_layout(self):
        import jittor as jt

        model = self._model()
        images = np.random.RandomState(0).normal(size=(2, 3, 8, 8)).astype(np.float32)
        out = model(jt.array(images))
        self.assertEqual(tuple(out.shape), (2, 4))
        self.assertTrue(np.isfinite(out.numpy()).all())

        state = model.state_dict()
        expected = {
            "conv1.weight": (8, 3, 4, 4),
            "class_embedding": (8,),
            "positional_embedding": (5, 8),
            "ln_pre.weight": (8,),
            "ln_pre.bias": (8,),
            "transformer.resblocks.0.attn.in_proj_weight": (24, 8),
            "transformer.resblocks.1.mlp.c_proj.weight": (8, 32),
            "ln_post.weight": (8,),
            "proj": (8, 4),
        }
        self.assertEqual(len(state), 32)
        for key, shape in expected.items():
            self.assertIn(key, state)
            self.assertEqual(tuple(state[key].shape), shape)

    def test_projection_is_not_normalized(self):
        import jittor as jt

        model = self._model()
        images = np.random.RandomState(1).normal(size=(1, 3, 8, 8)).astype(np.float32)
        base = model(jt.array(images)).numpy()
        state = {k: v.numpy().copy() for k, v in model.state_dict().items()}
        state["proj"] = state["proj"] * 2
        model.load_state_dict({k: jt.array(v) for k, v in state.items()})
        scaled = model(jt.array(images)).numpy()
        np.testing.assert_allclose(scaled, base * 2, rtol=1e-5, atol=1e-5)

    def test_rejects_bad_shape(self):
        import jittor as jt
        from jittor_clip.image_encoder import ImageEncoder

        model = self._model()
        with self.assertRaises(ValueError):
            model(jt.zeros((1, 3, 7, 7)))
        with self.assertRaises(ValueError):
            model(jt.zeros((1, 1, 8, 8)))
        with self.assertRaises(ValueError):
            ImageEncoder(input_resolution=10, patch_size=4, width=8, layers=1,
                         heads=2, output_dim=4)
