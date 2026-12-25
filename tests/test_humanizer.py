"""Unit tests for the rule-based humanizer and diagnostics."""
import unittest

from src.humanizer import analyze, humanize


class TestHumanizer(unittest.TestCase):
    def setUp(self):
        self.text = (
            "随着人工智能技术的快速发展，AI写作工具在教育领域的应用日益广泛。"
            "首先，它能够帮助学生快速生成文章框架；其次，它可以提供丰富的素材和案例；"
            "此外，AI写作还可以提升写作效率。然而，过度依赖AI写作也会带来一系列问题。"
            "值得注意的是，学生可能失去独立思考的能力。综上所述，我们应该理性看待AI写作，"
            "既要充分利用其优势，也要警惕其潜在风险，从而更好地促进教育的发展。"
        )

    def test_deterministic(self):
        a = humanize(self.text, "medium", seed=42)
        b = humanize(self.text, "medium", seed=42)
        self.assertEqual(a.text, b.text)
        c = humanize(self.text, "medium", seed=7)
        self.assertNotEqual(a.text, c.text)

    def test_edits_recorded(self):
        r = humanize(self.text, "medium", seed=42)
        self.assertGreater(r.n_edits, 3)
        self.assertTrue(all(e.op and e.before is not None for e in r.edits))

    def test_template_phrases_removed(self):
        r = humanize(self.text, "strong", seed=42)
        for bad in ("首先", "其次", "综上所述", "值得注意的是"):
            self.assertNotIn(bad, r.text)

    def test_content_preserved(self):
        r = humanize(self.text, "medium", seed=42)
        for kw in ("人工智能", "AI写作", "独立思考", "教育"):
            self.assertIn(kw, r.text)

    def test_analyze_flags(self):
        rep = analyze(self.text)
        self.assertGreaterEqual(rep["pattern_counts"]["模板连接词"], 3)
        self.assertTrue(len(rep["suggestions"]) >= 1)
        self.assertEqual(rep["n_chars"], len(self.text))


if __name__ == "__main__":
    unittest.main()
