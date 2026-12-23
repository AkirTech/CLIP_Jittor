import gzip
import importlib.util
import os
import tempfile
import unittest
from unittest import mock

import numpy as np


# 小型配置：足够覆盖结构、因果性与池化，又能在 CPU 上快速跑完。
SMALL_KWARGS = dict(vocab_size=128, width=32, layers=2, heads=4,
                    context_length=8, output_dim=16)
SOT = 1
EOT = SMALL_KWARGS["vocab_size"] - 1


@unittest.skipUnless(importlib.util.find_spec("jittor"), "需要 Jittor 环境")
class TestTextEncoder(unittest.TestCase):
    def test_causal_mask(self):
        from jittor_clip.text_encoder import causal_mask

        expected = [[0, -np.inf, -np.inf], [0, 0, -np.inf], [0, 0, 0]]
        np.testing.assert_array_equal(causal_mask(3).numpy(), expected)
        with self.assertRaises(ValueError):
            causal_mask(0)

    def test_small_output_shape_and_dtype(self):
        import jittor as jt
        from jittor_clip.text_encoder import TextEncoder

        enc = TextEncoder(**SMALL_KWARGS)
        ids = np.zeros((3, 8), dtype=np.int64)
        ids[:, 0] = SOT
        ids[:, 1:4] = np.array([[5, 6, EOT], [7, EOT, 0], [EOT, 0, 0]])
        y = enc(jt.array(ids))
        self.assertEqual(tuple(y.shape), (3, 16))
        self.assertEqual(str(y.dtype), "float32")
        yn = y.numpy()
        self.assertTrue(np.isfinite(yn).all())
        # 对外输出未做 L2 归一化：范数不应恰好为 1。
        norms = np.linalg.norm(yn, axis=1)
        self.assertFalse(np.allclose(norms, 1.0, atol=1e-4))

    def test_default_vit_b32_spec(self):
        """默认文本塔 149 个参数，整模另持有唯一的 logit_scale。"""
        import jittor as jt
        from jittor_clip.image_encoder import ImageEncoder
        from jittor_clip.model import CLIP
        from jittor_clip.text_encoder import TextEncoder

        enc = TextEncoder()
        self.assertEqual(enc.heads, 8)
        state = enc.state_dict()
        model = CLIP(ImageEncoder(), enc, jt.ones(1))
        full_state = model.state_dict()
        self.assertEqual(len(full_state), 302)
        self.assertEqual([k for k in full_state if k.endswith("logit_scale")], ["logit_scale"])

        expected_shapes = {
            "token_embedding.weight": (49408, 512),
            "positional_embedding": (77, 512),
            "ln_final.weight": (512,),
            "ln_final.bias": (512,),
            "text_projection": (512, 512),
        }
        for i in range(12):
            p = f"transformer.resblocks.{i}."
            expected_shapes.update({
                p + "ln_1.weight": (512,), p + "ln_1.bias": (512,),
                p + "attn.in_proj_weight": (1536, 512),
                p + "attn.in_proj_bias": (1536,),
                p + "attn.out_proj.weight": (512, 512),
                p + "attn.out_proj.bias": (512,),
                p + "ln_2.weight": (512,), p + "ln_2.bias": (512,),
                p + "mlp.c_fc.weight": (2048, 512),
                p + "mlp.c_fc.bias": (2048,),
                p + "mlp.c_proj.weight": (512, 2048),
                p + "mlp.c_proj.bias": (512,),
            })
        self.assertEqual(set(state), set(expected_shapes))
        for key, shape in expected_shapes.items():
            self.assertEqual(tuple(state[key].shape), shape, key)

        ids = np.zeros((2, 77), dtype=np.int64)
        ids[:, 0] = 49406
        ids[:, 1:4] = [[100, 200, 300], [400, 500, 600]]
        ids[:, 4] = 49407
        y = enc(jt.array(ids))
        self.assertEqual(tuple(y.shape), (2, 512))
        self.assertEqual(str(y.dtype), "float32")
        self.assertTrue(np.isfinite(y.numpy()).all())

    def test_causality_future_tokens_do_not_affect_earlier_positions(self):
        import jittor as jt
        from jittor_clip.text_encoder import TextEncoder

        enc = TextEncoder(**SMALL_KWARGS)
        rng = np.random.RandomState(0)
        ids = rng.randint(2, 50, size=(2, 8)).astype(np.int64)
        ids[:, 0] = SOT
        ids[:, 5] = EOT
        changed = ids.copy()
        changed[:, 7] = 99  # 只改最后一个（未来）位置

        h_a = enc._encode_sequence(jt.array(ids)).numpy()
        h_b = enc._encode_sequence(jt.array(changed)).numpy()
        self.assertTrue(np.isfinite(h_a).all())
        # 位置 0..6 不受位置 7 影响，位置 7 自身改变。
        np.testing.assert_allclose(h_a[:, :7], h_b[:, :7], atol=1e-5)
        self.assertFalse(np.allclose(h_a[:, 7], h_b[:, 7], atol=1e-6))

    def test_tokens_after_eot_do_not_change_output(self):
        """因果掩码应阻止 EOT 之后的 token 影响池化结果。"""
        import jittor as jt
        from jittor_clip.text_encoder import TextEncoder

        enc = TextEncoder(**SMALL_KWARGS)
        ids = np.array([[SOT, 5, 9, EOT, 0, 0, 0, 0],
                        [SOT, 7, EOT, 0, 0, 0, 0, 0]], dtype=np.int64)
        changed = ids.copy()
        changed[0, 4:] = [11, 12, 13, 14]
        changed[1, 3:] = [21, 22, 23, 24, 25]
        y_a = enc(jt.array(ids)).numpy()
        y_b = enc(jt.array(changed)).numpy()
        np.testing.assert_allclose(y_a, y_b, atol=1e-5)

    def test_causal_mask_is_actually_applied(self):
        import jittor as jt
        import jittor_clip.text_encoder as te

        enc = te.TextEncoder(**SMALL_KWARGS)
        rng = np.random.RandomState(1)
        ids = rng.randint(2, 50, size=(2, 8)).astype(np.int64)
        ids[:, 0] = SOT
        ids[:, 4] = EOT

        masked = enc(jt.array(ids)).numpy()
        # 把掩码替换成全零（无掩码），输出应当变化。
        with mock.patch.object(te, "causal_mask",
                               lambda length: jt.zeros((length, length), dtype=jt.float32)):
            unmasked = enc(jt.array(ids)).numpy()
        self.assertFalse(np.allclose(masked, unmasked, atol=1e-4))

        # 无掩码时，扰动末端 token 会泄漏到前面所有位置。
        changed = ids.copy()
        changed[:, 7] = 77
        with mock.patch.object(te, "causal_mask",
                               lambda length: jt.zeros((length, length), dtype=jt.float32)):
            h_free_a = enc._encode_sequence(jt.array(ids)).numpy()
            h_free_b = enc._encode_sequence(jt.array(changed)).numpy()
        self.assertFalse(np.allclose(h_free_a[:, :7], h_free_b[:, :7], atol=1e-6))

    def test_eot_argmax_pooling(self):
        import jittor as jt
        from jittor_clip.text_encoder import TextEncoder

        enc = TextEncoder(**SMALL_KWARGS)
        # 最大 id 出现在第 3 位，而不是最后一位，验证取的是 argmax 位置。
        ids = np.array([[SOT, 5, 6, EOT, 2, 3, 4, 1],
                        [SOT, EOT, 5, 6, 7, 8, 9, 10]], dtype=np.int64)
        hidden = enc._encode_sequence(jt.array(ids)).numpy()
        y = enc(jt.array(ids)).numpy()
        expected = np.stack([
            hidden[0, 3] @ enc.text_projection.numpy(),
            hidden[1, 1] @ enc.text_projection.numpy(),
        ])
        np.testing.assert_allclose(y, expected, atol=1e-5)

        # 修改池化位置之前的 token 会改变输出；修改之后的不改变（已由因果性保证）。
        changed_before = ids.copy()
        changed_before[0, 1] = 60
        self.assertFalse(np.allclose(enc(jt.array(changed_before)).numpy()[0], y[0], atol=1e-5))

    def test_deterministic_forward(self):
        import jittor as jt
        from jittor_clip.text_encoder import TextEncoder

        enc = TextEncoder(**SMALL_KWARGS)
        rng = np.random.RandomState(2)
        ids = rng.randint(2, 50, size=(3, 8)).astype(np.int64)
        ids[:, 0] = SOT
        ids[:, 5] = EOT
        ids[:, 6:] = 0
        y1 = enc(jt.array(ids)).numpy()
        y2 = enc(jt.array(ids)).numpy()
        np.testing.assert_array_equal(y1, y2)

    def test_rejects_bad_input(self):
        import jittor as jt
        from jittor_clip.text_encoder import TextEncoder

        enc = TextEncoder(**SMALL_KWARGS)
        with self.assertRaises(ValueError):
            enc(jt.zeros((8,), dtype=jt.int32))
        with self.assertRaises(ValueError):
            enc(jt.zeros((2, 7), dtype=jt.int32))
        with self.assertRaises(TypeError):
            enc(jt.zeros((2, 8), dtype=jt.float32))
        with self.assertRaises(ValueError):
            TextEncoder(vocab_size=10, width=8, layers=1, heads=3,
                        context_length=4, output_dim=4)
        with self.assertRaises(ValueError):
            TextEncoder(vocab_size=0, width=8, layers=1, heads=2,
                        context_length=4, output_dim=4)

    def test_short_text_preserves_eot_and_weights(self):
        import jittor as jt
        import jittor_clip.text_encoder as te

        enc = te.TextEncoder(**SMALL_KWARGS).eval()
        # 0 也可能是正文 Token。第二句的 EOT 在第 5 位。
        ids = jt.array([[SOT, EOT, 0, 0, 0, 0, 0, 0],
                        [SOT, 0, 5, 7, EOT, 0, 0, 0]])
        with mock.patch.object(te, "causal_mask", wraps=te.causal_mask) as mask:
            reference = enc(ids).numpy().copy()
            mask.assert_called_with(8)
            for requested, actual in (("auto", 5), (5, 5), (6, 6), (8, 8)):
                with self.subTest(requested=requested):
                    out = enc(ids, short_text=requested).numpy()
                    mask.assert_called_with(actual)
                    np.testing.assert_allclose(out, reference, atol=1e-5, rtol=1e-5)
            self.assertEqual(tuple(enc.positional_embedding.shape), (8, 32))
            full = jt.array([[SOT, 2, 3, 4, 5, 6, 7, EOT]])
            enc(full, short_text="auto")
            mask.assert_called_with(8)
            enc(ids)
            mask.assert_called_with(8)

    def test_short_text_refuses_truncation(self):
        import jittor as jt
        from jittor_clip.text_encoder import TextEncoder

        enc = TextEncoder(**SMALL_KWARGS)
        ids = jt.array([[SOT, 0, 3, EOT, 0, 0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "至少需要 4"):
            enc(ids, short_text=3)
        for invalid in (0, 1, 9, 4.5, True, "other"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                enc(ids, short_text=invalid)

    def test_projection_weight_layout(self):
        """非方阵能检出投影方向错误，同时验证加载后仍未归一化。"""
        import jittor as jt
        from jittor_clip.text_encoder import TextEncoder

        enc = TextEncoder(**SMALL_KWARGS)
        ids = jt.array([[SOT, 5, EOT, 0, 0, 0, 0, 0]]).int32()
        expected = enc(ids).numpy()
        state = {k: v.numpy().copy() for k, v in enc.state_dict().items()}
        self.assertEqual(state["text_projection"].shape, (32, 16))
        state["text_projection"] *= 2
        other = TextEncoder(**SMALL_KWARGS)
        other.load_state_dict({k: jt.array(v) for k, v in state.items()})
        np.testing.assert_allclose(other(ids).numpy(), 2 * expected, atol=1e-5)


def _write_tiny_bpe(path):
    """写一个极小的 BPE 词表（格式与原版 bpe_simple_vocab_16e6.txt.gz 相同）。"""
    lines = ["#version: 0.2", "h i</w>", "h e", "he l", "hel l"]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


class TestTokenizer(unittest.TestCase):
    """纯 Python 分词器测试：不需要 jittor，也不需要 OpenAI 的词表文件。"""

    @classmethod
    def setUpClass(cls):
        # 测试词表仅含四条规则，正式词表仍严格检查全部 48,894 条。
        cls.enterClassContext(mock.patch("jittor_clip.tokenizer._NUM_MERGES", 4))
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmpdir.cleanup)
        cls.bpe_path = os.path.join(cls.tmpdir.name, "bpe_simple_vocab_16e6.txt.gz")
        _write_tiny_bpe(cls.bpe_path)

    def _tokenizer(self):
        from jittor_clip.tokenizer import SimpleTokenizer
        return SimpleTokenizer(self.bpe_path)

    def test_bytes_to_unicode_roundtrip(self):
        from jittor_clip.tokenizer import bytes_to_unicode

        table = bytes_to_unicode()
        self.assertEqual(len(table), 256)
        self.assertEqual(len(set(table.values())), 256)
        self.assertEqual(table[ord("a")], "a")
        self.assertEqual(table[ord(" ")], "Ġ")

    def test_vocab_layout_and_special_tokens(self):
        tok = self._tokenizer()
        self.assertEqual(len(tok.encoder), 256 * 2 + 4 + 2)
        self.assertEqual(tok.sot_token, 256 * 2 + 4)
        self.assertEqual(tok.eot_token, tok.sot_token + 1)
        self.assertEqual(tok.decoder[tok.encoder["<|endoftext|>"]], "<|endoftext|>")

    def test_bpe_merge_and_case_folding(self):
        tok = self._tokenizer()
        merged_id = tok.encoder["hi</w>"]
        # 小写化 + 合并规则 "h i</w>" 使 "Hi" 成为单个 token。
        self.assertEqual(tok.encode("Hi"), [merged_id])
        self.assertEqual(tok.encode("  hi   HI "), [merged_id, merged_id])
        # 单字符在词表中直接以 "</w>" 形式存在。
        self.assertEqual(tok.encode("a"), [tok.encoder["a</w>"]])

    def test_html_unescape_and_decode(self):
        tok = self._tokenizer()
        self.assertEqual(tok.encode("a &amp; b"),
                         [tok.encoder["a</w>"], tok.encoder["&</w>"], tok.encoder["b</w>"]])
        self.assertEqual(tok.decode(tok.encode("hi")).strip(), "hi")

    def test_stdlib_regex_preserves_underscore(self):
        import re

        with mock.patch("jittor_clip.tokenizer.re", re):
            tok = self._tokenizer()
            self.assertEqual(tok.encode("x_y"), [tok.encoder[c + "</w>"] for c in "x_y"])

    def test_rejects_incomplete_bpe(self):
        from jittor_clip.tokenizer import SimpleTokenizer

        path = os.path.join(self.tmpdir.name, "incomplete.gz")
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write("#version: 0.2\nh i</w>\n")
        with self.assertRaises(ValueError):
            SimpleTokenizer(path)

    def test_tokenize_pads_truncates_and_rejects_long(self):
        tok = self._tokenizer()
        hi = tok.encoder["hi</w>"]
        out = tok.tokenize("hi", context_length=6)
        self.assertEqual(out.shape, (1, 6))
        self.assertEqual(out.dtype, np.int64)
        np.testing.assert_array_equal(out[0], [tok.sot_token, hi, tok.eot_token, 0, 0, 0])

        out2 = tok.tokenize(["hi hi", ""], context_length=6)
        self.assertEqual(out2.shape, (2, 6))
        np.testing.assert_array_equal(out2[0], [tok.sot_token, hi, hi, tok.eot_token, 0, 0])
        np.testing.assert_array_equal(out2[1], [tok.sot_token, tok.eot_token, 0, 0, 0, 0])

        long_text = "hi hi hi"  # [SOT, hi, hi, hi, EOT] 共 5 个 token
        with self.assertRaises(RuntimeError):
            tok.tokenize(long_text, context_length=4)
        trunc = tok.tokenize(long_text, context_length=4, truncate=True)
        np.testing.assert_array_equal(trunc[0], [tok.sot_token, hi, hi, tok.eot_token])

    def test_tokenize_with_injected_vocab_bpe(self):
        """模拟 CLIP 默认词表位置：通过环境变量 CLIP_BPE_PATH 注入路径。"""
        from jittor_clip.tokenizer import tokenize

        with mock.patch.dict(os.environ, {"CLIP_BPE_PATH": self.bpe_path}):
            out = tokenize("hi", context_length=4)
        self.assertEqual(out.shape, (1, 4))
        self.assertEqual(out[0, 0], 256 * 2 + 4)  # sot_token


@unittest.skipUnless(os.environ.get("CLIP_BPE_PATH"), "需要设置 CLIP_BPE_PATH 指向原版词表")
class TestCLIPVocabulary(unittest.TestCase):
    def test_openclip_prompt_ids(self):
        """用 OpenCLIP 3.2.0 离线核对的样例检查真实词表、提示词及补零。"""
        from jittor_clip.tokenizer import tokenize

        prompts = ["a photo of a apple.", "a photo of a aquarium fish.", "red_fox"]
        expected = np.zeros((3, 77), dtype=np.int64)
        expected[0, :8] = [49406, 320, 1125, 539, 320, 3055, 269, 49407]
        expected[1, :9] = [49406, 320, 1125, 539, 320, 16814, 2759, 269, 49407]
        expected[2, :5] = [49406, 736, 318, 3240, 49407]
        np.testing.assert_array_equal(tokenize(prompts), expected)


if __name__ == "__main__":
    unittest.main()
