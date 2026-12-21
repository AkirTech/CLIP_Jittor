"""用小型双塔测试 NPZ 加载与错误分支，无需下载权重。"""

import importlib.util
import json
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from verification.weights import fingerprint


@unittest.skipUnless(importlib.util.find_spec("jittor"), "需要 Jittor 环境")
class TestWeights(unittest.TestCase):
    def setUp(self):
        import jittor as jt
        from jittor_clip.model import CLIP

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "weights.npz"
        self.model = CLIP(jt.nn.Linear(2, 1), jt.nn.Linear(3, 1), jt.zeros(1))
        self.state = {
            "visual.weight": np.array([[1, 2]], dtype=np.float32),
            "visual.bias": np.array([3], dtype=np.float32),
            "weight": np.array([[4, 5, 6]], dtype=np.float32),
            "bias": np.array([7], dtype=np.float32),
            "logit_scale": np.array(np.log(2), dtype=np.float32),
        }
        np.savez(self.path, **self.state)

    def test_factory_loads_source_keys_and_raw_scale(self):
        from jittor_clip.model import create_model

        digest = fingerprint(self.state)
        with patch("jittor_clip.model.ImageEncoder", return_value=self.model.image_encoder), \
                patch("jittor_clip.model.TextEncoder", return_value=self.model.text_encoder):
            model = create_model("ViT-B-32-quickgelu", self.path, expected_sha256=digest)
        self.assertFalse(model.is_training())
        report = json.loads(json.dumps(model.load_report))
        self.assertEqual(report["weights_sha256"], digest)
        self.assertEqual((report["total"], report["readback_matches"]), (5, 5))
        self.assertEqual(len(model.state_dict()), 5)
        np.testing.assert_array_equal(model.image_encoder.weight.numpy(), self.state["visual.weight"])
        np.testing.assert_array_equal(model.text_encoder.weight.numpy(), self.state["weight"])
        np.testing.assert_array_equal(model.logit_scale.numpy(), self.state["logit_scale"].reshape(1))
        entry = next(e for e in report["parameters"] if e["target"] == "logit_scale")
        self.assertEqual((entry["source_shape"], entry["target_shape"]), ([], [1]))
        with self.assertRaisesRegex(ValueError, "不支持的模型"):
            create_model("ViT-B-32", self.path)

    def test_bad_source_never_partially_loaded(self):
        from jittor_clip.weights import load_weights

        initial = {k: v.numpy().copy() for k, v in self.model.state_dict().items()}
        missing = self.state.copy()
        del missing["visual.bias"]
        cases = [
            (missing, "缺失.*visual.bias"),
            (dict(self.state, unused=np.ones(1)), "多余.*unused"),
            (dict(self.state, weight=self.state["weight"].T), "weight 形状"),
            (dict(self.state, bias=np.array(1, np.float32)), "bias 形状"),
            (dict(self.state, logit_scale=np.ones((1, 1), np.float32)), "logit_scale 形状"),
            (dict(self.state, bias=np.zeros(1, dtype=np.float64)), "FP32"),
            (dict(self.state, bias=np.array([np.nan], np.float32)), "NaN"),
            (dict(self.state, logit_scale=np.array(np.inf, np.float32)), "Inf"),
            (dict(self.state, bias=np.array([None], dtype=object)), "allow_pickle"),
        ]
        for state, error in cases:
            with self.subTest(error=error):
                np.savez(self.path, **state)
                with self.assertRaisesRegex(ValueError, error):
                    load_weights(self.model, self.path)
                for key, param in self.model.state_dict().items():
                    np.testing.assert_array_equal(param.numpy(), initial[key])

    def test_duplicate_archive_key(self):
        from jittor_clip.weights import load_weights

        with zipfile.ZipFile(self.path, "a") as archive, warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Duplicate name")
            archive.writestr("bias.npy", archive.read("bias.npy"))
        with self.assertRaisesRegex(ValueError, "NPZ 键重复.*bias"):
            load_weights(self.model, self.path)

    def test_rejects_wrong_digest_and_duplicate_mapping(self):
        from jittor_clip.weights import load_weights

        with self.assertRaisesRegex(ValueError, "摘要"):
            load_weights(self.model, self.path, expected_sha256="0" * 64)
        with patch("jittor_clip.weights._source_name", return_value="weight"):
            with self.assertRaisesRegex(ValueError, "映射重复"):
                load_weights(self.model, self.path)

    def test_detects_failed_write(self):
        import jittor as jt
        from jittor_clip.weights import load_weights

        # 模拟设备写入后数值丢失，形状和键名仍正确。
        array = jt.array
        with patch("jittor_clip.weights.jt.array", side_effect=lambda x: array(np.zeros_like(x))):
            with self.assertRaisesRegex(ValueError, "回读"):
                load_weights(self.model, self.path)
