"""用随机初始化权重和合成图像测试真实 OpenCLIP 前向，不访问网络。"""

import importlib.util
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from evaluation.compare import compare


@unittest.skipUnless(importlib.util.find_spec("open_clip"), "需要 OpenCLIP 环境")
class TestBaseline(unittest.TestCase):
    def test_offline_export(self):
        import open_clip
        import torch
        from PIL import Image
        from baseline_torch.run import CONFIG, evaluate

        cfg = json.loads(CONFIG.read_text())
        cfg.update(pretrained=None, batch_size=2, golden_size=1)
        self.assertTrue(open_clip.get_pretrained_cfg(cfg["model"], "openai"))
        torch.manual_seed(0)
        model, _, preprocess = open_clip.create_model_and_transforms(cfg["model"])
        tokenizer = open_clip.get_tokenizer(cfg["model"])
        dataset = torch.utils.data.TensorDataset(
            torch.stack([preprocess(Image.new("RGB", (32, 32), c)) for c in ("red", "blue", "white")]),
            torch.tensor([0, 1, 2]),
        )
        dataset.classes = ["red_fox", "whale", "cloud", "tree", "truck"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            args = Namespace(output=path, limit=None, device="cpu", export_weights=False)
            evaluate(model, tokenizer, dataset, cfg, args)
            self.assertEqual(compare(path, path)["top1_agreement_pct"], 100)
            with np.load(path / "golden.npz") as g, np.load(path / "predictions.npz") as p:
                self.assertEqual(g["images"].shape, (1, 3, 224, 224))
                self.assertEqual(g["token_ids"].shape, (5, 77))
                self.assertEqual(p["logits"].shape, (3, 5))
                self.assertIn("red fox", p["prompts"][0])
                with torch.inference_mode():
                    expected, _ = model.get_logits(dataset.tensors[0], tokenizer(p["prompts"].tolist()))
                np.testing.assert_allclose(p["logits"], expected.numpy(), atol=1e-4)
