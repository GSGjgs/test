"""Unit tests for the green-list watermark primitives (no model download needed)."""
import unittest

import numpy as np

from src.detectors.watermark import detect_z, green_mask, theoretical_z


class DummyTok:
    vocab_size = 2000

    def __call__(self, text, add_special_tokens=False):
        # map characters to token ids deterministically
        return {"input_ids": [ord(c) % self.vocab_size for c in text]}


class TestWatermark(unittest.TestCase):
    def test_green_fraction(self):
        m = green_mask([12, 34], 20000, 0.25, seed=123)
        self.assertAlmostEqual(float(m.mean()), 0.25, delta=0.02)

    def test_mask_depends_on_context(self):
        a = green_mask([1], 5000, 0.25, seed=1)
        b = green_mask([2], 5000, 0.25, seed=1)
        self.assertLess(float((a == b).mean()), 0.7)

    def test_z_null_is_small(self):
        tok = DummyTok()
        text = "这是一段普通的中文文本，用来检验水印检测器在无水印时不会胡乱报警。"
        r = detect_z(text, tok, gamma=0.25, seed=20240601)
        self.assertLess(abs(r["z"]), 4.0)
        self.assertGreater(r["n_tokens"], 10)

    def test_theoretical_decay(self):
        self.assertAlmostEqual(theoretical_z(0.5, 100, orig_z=8.0), 4.0)


if __name__ == "__main__":
    unittest.main()
