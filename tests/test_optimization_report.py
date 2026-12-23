import tempfile
import unittest
from pathlib import Path

from evaluation.optimization_report import (
    build_optimization_view,
    load_optimization_summary,
)

SUMMARY_DIR = Path(__file__).resolve().parents[1] / "docs/optimization/three_methods_cmp_full"


class TestOptimizationReport(unittest.TestCase):
    def test_load_and_build_summary(self):
        summary, path = load_optimization_summary(SUMMARY_DIR)
        self.assertEqual(path.name, "summary.json")
        view = build_optimization_view(summary)

        self.assertEqual(view["best"]["key"], "grouped")
        self.assertAlmostEqual(view["best"]["text_speedup"], 7.968433519977696)
        self.assertAlmostEqual(view["best"]["pipeline_saved_pct"], 1.099908342372613)
        self.assertTrue(view["all_same"])
        self.assertEqual([m["positions"] for m in view["modes"]], [7700, 1000, 819])
        self.assertEqual([m["padding"] for m in view["modes"]], [6881, 181, 0])
        self.assertIn("7.97×", view["headline"])
        self.assertIn("1.10%", view["headline"])

        rows = dict(view["rows"])
        self.assertEqual(rows["文本编码耗时中位数"],
                         ["1,916.42 ms", "259.59 ms", "240.50 ms"])
        self.assertEqual(rows["文本编码加速比"], ["1.00×", "7.38×", "7.97×"])
        self.assertEqual(rows["10,000 张端到端中位数"],
                         ["255.15 s", "253.38 s", "252.34 s"])
        self.assertEqual(rows["端到端加速比 / 耗时减少"],
                         ["1.000× / —", "1.007× / 0.69%", "1.011× / 1.10%"])
        self.assertEqual(rows["Top-1 / Top-5 变化图片数"], ["0 / 0"] * 3)

    def test_missing_or_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_optimization_summary(Path(tmp) / "missing")
            bad = Path(tmp) / "summary.json"
            bad.write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_optimization_summary(bad)
            with self.assertRaises(ValueError):
                build_optimization_view({})


if __name__ == "__main__":
    unittest.main()