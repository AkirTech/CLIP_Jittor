"""D 的固定输入采集和数值验收测试，仅用合成样本。"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("jittor"), "需要 Jittor 环境")
class TestVerify(unittest.TestCase):
    def setUp(self):
        import jittor as jt
        from jittor_clip.image_encoder import ImageEncoder
        from jittor_clip.model import CLIP
        from jittor_clip.text_encoder import TextEncoder

        self.model = CLIP(
            ImageEncoder(input_resolution=224, patch_size=112, width=8, layers=3,
                         heads=2, output_dim=4),
            TextEncoder(vocab_size=16, context_length=5, width=8, layers=3,
                        heads=2, output_dim=4),
            jt.zeros(1),
        )
        self.images = np.random.default_rng(42).normal(size=(1, 3, 224, 224)).astype(np.float32)
        self.ids = np.array([[14, 2, 15, 0, 0], [14, 3, 15, 0, 0]], dtype=np.int64)

    def test_capture_positions_and_hook_cleanup(self):
        from jittor_clip.verify import capture

        layers, golden, logits = capture(self.model, self.images, self.ids)
        full, _, _ = capture(self.model, self.images, self.ids, all_layers=True)
        self.assertEqual(len(layers), 6)
        self.assertEqual(len(full), 8)
        for tower, key in (("visual", "image_features"), ("text", "text_features")):
            self.assertNotIn(f"{tower}.block.01", layers)
            self.assertIn(f"{tower}.block.01", full)
            for index in ("00", "02"):
                name = f"{tower}.block.{index}"
                np.testing.assert_allclose(layers[name], full[name], atol=1e-5)
            raw = layers[f"{tower}.proj"]
            expected = raw / np.linalg.norm(raw, axis=1, keepdims=True)
            np.testing.assert_allclose(golden[key], expected, atol=1e-5)
        np.testing.assert_allclose(logits, golden["image_features"] @ golden["text_features"].T,
                                   atol=1e-5)
        with self.assertRaises(ValueError):
            capture(self.model, self.images, self.ids[:, :-1])
        for encoder in (self.model.image_encoder, self.model.text_encoder):
            for module in (encoder, *encoder.transformer.resblocks):
                self.assertFalse(hasattr(module, "__fhook__"))

    def test_preserves_existing_hook(self):
        from jittor_clip.verify import capture

        def existing_hook(module, inputs, output):
            pass

        encoder = self.model.text_encoder
        encoder.register_forward_hook(existing_hook)
        self.addCleanup(encoder.remove_forward_hook)
        with self.assertRaisesRegex(ValueError, "text.proj 已有前向钩子"):
            capture(self.model, self.images, self.ids)
        self.assertIs(encoder.__fhook__, existing_hook)
        self.assertFalse(hasattr(self.model.image_encoder, "__fhook__"))

    def _baseline(self):
        from jittor_clip.verify import capture

        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.baseline = self.root / "baseline"
        self.baseline.mkdir()
        self.layers, self.golden, logits = capture(self.model, self.images, self.ids)
        self.digest = "a" * 64
        self.model.load_report = {"weights_sha256": self.digest}
        info = {"precision": "fp32", "weights_sha256": self.digest, "samples": 1,
                "config": {"model": "tiny", "golden_size": 8}}
        (self.baseline / "metrics.json").write_text(json.dumps(info))
        np.savez(self.baseline / "golden.npz", **self.golden)
        np.savez(self.baseline / "predictions.npz", logits=logits, prompts=["one", "two"],
                 sample_ids=[0], weights_sha256=self.digest)
        np.savez(self.root / "intermediate.npz", **self.layers)
        self.factory = self.enterContext(patch("jittor_clip.verify.create_model",
                                               return_value=self.model))
        self.tokenize = self.enterContext(patch("jittor_clip.verify.tokenize",
                                                return_value=self.ids))

    def test_verify_preserves_outputs_and_checks_tokens(self):
        from jittor_clip.verify import verify

        self._baseline()
        path = verify(self.baseline, self.root / "out", reference_dir=self.root)
        self.factory.assert_called_once_with("tiny", self.baseline / "weights.npz",
                                             expected_sha256=self.digest)
        self.assertTrue(json.loads(path.read_text())["passed"])
        with self.assertRaises(FileExistsError):
            verify(self.baseline, self.root / "out", reference_dir=self.root)
        self.tokenize.return_value = self.ids[::-1]
        with self.assertRaisesRegex(ValueError, "token_ids"):
            verify(self.baseline, self.root / "wrong", reference_dir=self.root)
        self.assertFalse((self.root / "wrong").exists())
        self.factory.assert_called_once()

    def test_reports_layer_outside_tolerance(self):
        from jittor_clip.verify import verify

        self._baseline()
        self.layers["text.proj"][0, 0] += 1
        np.savez(self.root / "intermediate.npz", **self.layers)
        with self.assertRaisesRegex(ValueError, "text.proj"):
            verify(self.baseline, self.root / "bad", reference_dir=self.root)
        report = json.loads((self.root / "bad" / "report.json").read_text())
        self.assertFalse(report["passed"])
        self.assertEqual(report["checks"]["text.proj"]["exceeded"], 1)

    def test_top1_disagreement_within_tolerance(self):
        from jittor_clip.verify import verify

        self._baseline()
        np.savez(self.baseline / "predictions.npz", logits=[[0., 0.]], prompts=["one", "two"],
                 sample_ids=[0], weights_sha256=self.digest)
        changed = self.layers, self.golden, np.array([[0., 1e-6]])
        with patch("jittor_clip.verify.capture", return_value=changed):
            with self.assertRaisesRegex(ValueError, "Top-1"):
                verify(self.baseline, self.root / "tie", reference_dir=self.root)
        tie = json.loads((self.root / "tie" / "report.json").read_text())
        self.assertEqual(tie["top1_disagreements"], [0])
        self.assertEqual(tie["checks"]["logits"]["exceeded"], 0)
