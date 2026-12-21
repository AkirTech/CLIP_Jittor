"""用同架构的小模型检查固定样本重放，无须下载权重或数据集。"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("open_clip"), "需要 OpenCLIP 环境")
class TestExportFeatures(unittest.TestCase):
    def test_replay(self):
        import torch
        from open_clip.model import CLIP
        from baseline_torch.export_features import capture, export_features
        from verification.weights import fingerprint

        def small_clip():
            return CLIP(
                embed_dim=8, quick_gelu=True,
                vision_cfg=dict(image_size=8, patch_size=4, layers=3, width=16, head_width=8),
                text_cfg=dict(context_length=5, vocab_size=16, layers=3, width=16, heads=2),
            ).eval()

        model = small_clip()
        images = torch.randn(2, 3, 8, 8)
        tokens = torch.tensor([[14, 2, 15, 0, 0], [14, 3, 15, 0, 0]])
        with torch.inference_mode():
            visual = model.encode_image(images, normalize=True).numpy()
            text = model.encode_text(tokens, normalize=True).numpy()
            raw = model.encode_text(tokens, normalize=False).numpy()
        full = capture(model, images, tokens, all_layers=True)
        self.assertEqual(len(full), 8)
        self.assertFalse(any(m._forward_hooks for m in model.modules()))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = {k: v.numpy() for k, v in model.state_dict().items()}
            meta = {"config": {"model": "tiny"}, "weights_sha256": fingerprint(state)}
            (root / "metrics.json").write_text(json.dumps(meta))
            np.savez(root / "weights.npz", **state)
            np.savez(root / "golden.npz", images=images.numpy(), token_ids=tokens.numpy(),
                     image_features=visual, text_features=text)
            with patch("open_clip.create_model", return_value=small_clip()):
                path = export_features(root)
            with np.load(path) as data:
                self.assertEqual(len(data.files), 6)
                self.assertNotIn("visual.block.01", data)
                self.assertEqual(data["visual.block.00"].shape, (2, 5, 16))
                np.testing.assert_allclose(data["text.proj"], raw)
                for k in data.files:
                    np.testing.assert_allclose(data[k], full[k])
            with self.assertRaises(FileExistsError):
                export_features(root)
            with patch("open_clip.create_model", return_value=small_clip()):
                separate = export_features(root, output_dir=root / "ref", all_layers=True)
            self.assertEqual(separate, root / "ref" / "intermediate-all.npz")
            with np.load(separate, allow_pickle=False) as data:
                self.assertEqual(set(data.files), set(full))
            with self.assertRaises(FileExistsError):
                export_features(root, output_dir=root / "ref", all_layers=True)
            np.savez(root / "weights.npz", invalid=[0])
            with self.assertRaisesRegex(ValueError, "摘要"):
                export_features(root, all_layers=True)
            self.assertFalse((root / "intermediate-all.npz").exists())
