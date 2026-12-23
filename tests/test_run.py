"""E 的测试：数据管道与产物落盘在纯 NumPy 环境即可验证，端到端推理需要 Jittor。"""

import argparse
import importlib.util
import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.data import CIFAR100Test, build_prompts, load_cifar100_test, preprocess
from evaluation.report import save_run
from jittor_clip.run import (add_short_text_argument, parse_short_text, prompt_length,
                             raw_logit_scale, source_digest)
from verification.weights import fingerprint


def write_fake_cifar100(root, count=6, classes=8, seed=0):
    """写一份与 cifar-100-python 同结构的假数据，标签故意打乱以检查原序。"""
    rng = np.random.RandomState(seed)
    folder = root / "cifar-100-python"
    folder.mkdir(parents=True)
    data = rng.randint(0, 256, size=(count, 3 * 32 * 32), dtype=np.uint8)
    labels = [(index * 3) % classes for index in range(count)]
    names = [f"class_{index}" for index in range(classes)]
    with (folder / "test").open("wb") as handle:
        pickle.dump({"data": data, "fine_labels": labels,
                     "coarse_labels": [0] * count, "filenames": []}, handle)
    with (folder / "meta").open("wb") as handle:
        pickle.dump({"fine_label_names": [name.encode() for name in names],
                     "coarse_label_names": [b"coarse"]}, handle)
    return data, labels, names


class TestCIFAR100(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_load_keeps_original_order(self):
        data, labels, names = write_fake_cifar100(self.root)
        dataset = load_cifar100_test(self.root)
        self.assertEqual(len(dataset), len(data))
        self.assertEqual(dataset.classes, names)
        self.assertEqual(dataset.labels.tolist(), labels)
        np.testing.assert_array_equal(dataset.data, data)

    def test_missing_files_raise(self):
        with self.assertRaises(FileNotFoundError):
            load_cifar100_test(self.root)

    def test_preprocess_shape_and_range(self):
        data, _, _ = write_fake_cifar100(self.root)
        images = preprocess(data[:3])
        self.assertEqual(images.shape, (3, 3, 224, 224))
        self.assertEqual(images.dtype, np.float32)
        self.assertTrue(np.isfinite(images).all())
        # 归一化后应大致落在 [-2.5, 2.5]，出现极端值说明通道或均值方差用错。
        self.assertLess(np.abs(images).max(), 3.0)

    def test_rejects_bad_labels(self):
        with self.assertRaises(ValueError):
            CIFAR100Test(np.zeros((2, 3072), np.uint8), [0, 9], [f"c{i}" for i in range(8)])

    def test_images_slice_bounds(self):
        data, _, names = write_fake_cifar100(self.root)
        dataset = CIFAR100Test(data, [0] * len(data), names)
        with self.assertRaises(ValueError):
            dataset.images(2, 99)


class TestPrompts(unittest.TestCase):
    def test_short_text_option(self):
        parser = argparse.ArgumentParser()
        add_short_text_argument(parser)
        self.assertIsNone(parser.parse_args([]).short_text)
        self.assertEqual(parser.parse_args(["--short-text"]).short_text, "auto")
        self.assertEqual(parser.parse_args(["--short-text", "10"]).short_text, 10)
        for invalid in ("1", "-2", "78", "3.5", "ten"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_short_text(invalid)
        tokens = np.zeros((2, 77), np.int32)
        tokens[0, 9] = tokens[1, 7] = 49407
        self.assertEqual(prompt_length(tokens, None), 77)
        self.assertEqual(prompt_length(tokens, "auto"), 10)
        self.assertEqual(prompt_length(tokens, 12), 12)
        with self.assertRaisesRegex(ValueError, "至少需要 10"):
            prompt_length(tokens, 9)

    def test_template_and_underscore(self):
        prompts = build_prompts(["apple", "road_side"], "a photo of a {class_name}.")
        self.assertEqual(prompts, ["a photo of a apple.", "a photo of a road side."])

    def test_missing_placeholder(self):
        with self.assertRaises(ValueError):
            build_prompts(["apple"], "a photo.")


class TestSaveRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "run"
        # 验证用合法输入：特征按行 L2 归一化，logits 有限，且与特征、logit_scale 自洽。
        # image_features 两行是 e0、e1；text_features 五行是 e0..e3、-e0；
        # logit_scale = ln(10) 时 logits = [[10, 0, 0, 0, -10], [0, 10, 0, 0, 0]]。
        image_features = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        text_features = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0],
                                  [0, 0, 0, 1], [-1, 0, 0, 0]], dtype=np.float32)
        logits = np.array([[10.0, 0, 0, 0, -10], [0, 10, 0, 0, 0]], dtype=np.float32)
        self.kwargs = dict(
            logits=logits,
            labels=np.array([0, 2]),
            prompts=[f"p{i}" for i in range(5)],
            sample_ids=np.array([0, 1]),
            weights_sha256="abc",
            images=np.zeros((2, 3, 224, 224), np.float32),
            token_ids=np.zeros((5, 77), np.int32),
            image_features=image_features,
            text_features=text_features,
            logit_scale=np.log(10.0),
            framework="jittor test",
            runtime={"device": "cpu"},
            config={"model": "ViT-B-32-quickgelu"},
        )

    def test_writes_required_files(self):
        summary = save_run(self.output, **self.kwargs)
        for name in ("golden.npz", "predictions.npz", "metrics.json"):
            self.assertTrue((self.output / name).is_file(), name)
        self.assertEqual(summary["accuracy_pct"], {"top1": 50.0, "top5": 100.0})
        # metrics 字段与 A 的命名保持一致，便于统一读取。
        self.assertEqual((summary["dataset"], summary["split"]), ("CIFAR100", "test"))
        self.assertEqual(summary["device"], "cpu")
        with np.load(self.output / "predictions.npz") as archive:
            self.assertEqual(sorted(archive.files),
                             ["labels", "logits", "prompts", "sample_ids", "weights_sha256"])
            self.assertEqual(archive["prompts"].tolist(), self.kwargs["prompts"])
        with np.load(self.output / "golden.npz") as archive:
            self.assertEqual(archive["logit_scale"].shape, ())
            # 存的是未取指数的标量，复算应还原 logits。
            restored = (np.exp(archive["logit_scale"].item())
                        * archive["image_features"]) @ archive["text_features"].T
            np.testing.assert_allclose(restored, self.kwargs["logits"][:, :5], atol=1e-5)
        saved = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["samples"], 2)
        self.assertEqual(saved["weights_sha256"], "abc")

    def test_refuses_existing_directory(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            save_run(self.output, **self.kwargs)

    def test_refuses_mismatched_shapes(self):
        broken = dict(self.kwargs, labels=np.array([0, 1, 2]))
        with self.assertRaises(ValueError):
            save_run(self.output, **broken)

    def test_refuses_unnormalized_features_and_nan(self):
        # check_full.py 会检查特征行范数为 1、logits 无 NaN，落盘前就应拦住。
        broken = dict(self.kwargs, image_features=np.zeros((2, 4), np.float32))
        with self.assertRaises(ValueError):
            save_run(self.output, **broken)
        nan_logits = self.kwargs["logits"].copy()
        nan_logits[0, 0] = np.nan
        with self.assertRaises(ValueError):
            save_run(self.output, **dict(self.kwargs, logits=nan_logits))
        self.assertFalse(self.output.exists())


class TestDigest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_digest_streams_and_matches_shared_fingerprint(self):
        path = self.root / "weights.npz"
        # 故意乱序写入，fingerprint 应按名称排序后计算，和键的写入顺序无关。
        state = {"z_proj": np.arange(6, dtype=np.float32).reshape(2, 3),
                 "logit_scale": np.array(np.log(100.0), dtype=np.float32),
                 "a_norm": np.ones((4,), dtype=np.int64)}
        np.savez(path, **state)
        expected = fingerprint(state)
        self.assertEqual(source_digest(path, None), expected)
        # 权重不是 .npz 时由 --source-npz 显式指定源参数文件。
        self.assertEqual(source_digest(Path("model.safetensors"), path), expected)

    def test_requires_source_npz(self):
        with self.assertRaises(ValueError):
            source_digest(Path("model.safetensors"), None)
        with self.assertRaises(FileNotFoundError):
            source_digest(self.root / "missing.npz", None)


class TestLogitScale(unittest.TestCase):
    class TensorLike:
        def __init__(self, value):
            self.value = value

        def numpy(self):
            return self.value

    def test_scalar_and_length_one_tensor(self):
        expected = float(np.log(100.0))
        for value in (np.array(np.log(100.0), np.float32),
                      np.array([np.log(100.0)], np.float32)):
            model = type("M", (), {"logit_scale": self.TensorLike(value)})()
            self.assertAlmostEqual(raw_logit_scale(model), expected, places=6)

    def test_rejects_non_scalar(self):
        model = type("M", (), {"logit_scale": self.TensorLike(np.ones((2,), np.float32))})()
        with self.assertRaises(ValueError):
            raw_logit_scale(model)


@unittest.skipUnless(importlib.util.find_spec("jittor"), "需要 Jittor 环境")
class TestEvaluate(unittest.TestCase):
    """用固定特征的桩模型验证批循环、金标样本和产物落盘。"""

    def test_end_to_end_with_stub_model(self):
        import jittor as jt

        from jittor_clip import run as run_module

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        data, _, names = write_fake_cifar100(root / "data")
        dataset = CIFAR100Test(data, [0] * len(data), names)

        class Stub:
            def __init__(self):
                self.logit_scale = jt.array([np.log(100.0)]).float32()

            def eval(self):
                return self

            def encode_text(self, token_ids, *, short_text=None):
                self.text_length = short_text
                return jt.ones((token_ids.shape[0], 4)).float32() / 2.0

            def encode_image(self, images):
                return jt.ones((images.shape[0], 4)).float32() / 2.0

            def compute_logits(self, image_features, text_features):
                return jt.matmul(image_features, text_features.transpose(0, 1))

        originals = (run_module.load_tokenizer, run_module.load_model)
        tokens = np.zeros((len(names), 77), dtype=np.int32)
        tokens[:, 0] = 49406
        tokens[:, 9] = 49407
        run_module.load_tokenizer = lambda: lambda prompts, context_length: tokens
        run_module.load_model = lambda config, weights: Stub()
        self.addCleanup(lambda: setattr(run_module, "load_tokenizer", originals[0]))
        self.addCleanup(lambda: setattr(run_module, "load_model", originals[1]))

        args = type("Args", (), {"limit": 4, "output": root / "run", "device": "cpu"})()
        config = {"model": "ViT-B-32-quickgelu", "prompt": "a photo of a {class_name}.",
                  "batch_size": 2, "golden_size": 1}
        model = Stub()
        summary = run_module.evaluate(model, dataset, config, args, "digest")
        self.assertIsNone(model.text_length)
        self.assertEqual(summary["runtime"]["text_length"], 77)
        self.assertEqual(summary["samples"], 4)
        with np.load(root / "run" / "golden.npz") as archive:
            self.assertEqual(archive["images"].shape, (1, 3, 224, 224))
            self.assertEqual(archive["image_features"].shape, (1, 4))
            self.assertEqual(archive["token_ids"].shape, (8, 77))

        for mode, length in (("auto", 10), (12, 12)):
            args.short_text = mode
            args.output = root / f"short-{mode}"
            summary = run_module.evaluate(model, dataset, config, args, "digest")
            self.assertEqual(model.text_length, length)
            self.assertEqual(summary["runtime"]["text_length"], length)
            with np.load(args.output / "golden.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["token_ids"], tokens)
