"""Unit tests for the multi-source adjudication rules (guardrails)."""
import unittest

from src.adjudication import TIER_ORDER, triage

THR = {"stylometric": 0.88, "likelihood": 0.43, "neural": 0.50}
ALL_HIGH = {"stylometric": 0.97, "likelihood": 0.93, "neural": 0.99}


class TestAdjudication(unittest.TestCase):
    def test_detectors_alone_never_exceed_yellow(self):
        r = triage(detector_scores=ALL_HIGH, detector_thresholds=THR).to_dict()
        self.assertEqual(r["tier"], "YELLOW")
        self.assertLessEqual(r["risk_score"], 24)
        self.assertEqual(r["verdict"], "not_a_verdict")

    def test_full_evidence_reaches_red(self):
        r = triage(
            detector_scores=ALL_HIGH,
            detector_thresholds=THR,
            watermark={"applicable": True, "z": 8.1, "threshold": 4.0, "enforced": True},
            process={"draft_history": True, "timeline_consistent": False, "paste_or_export_evidence": True},
            interview={"explains_content": False, "reproduces_key_points": False, "inconsistent_claims": True},
            context={"prior_style_match": False},
        ).to_dict()
        self.assertEqual(r["tier"], "RED")

    def test_counter_evidence_downgrades(self):
        r = triage(
            detector_scores=ALL_HIGH,
            detector_thresholds=THR,
            process={"draft_history": True, "timeline_consistent": True},
            interview={"explains_content": True, "reproduces_key_points": True},
        ).to_dict()
        self.assertEqual(r["tier"], "GREEN")

    def test_watermark_without_process_stays_finite(self):
        r = triage(
            detector_scores=ALL_HIGH,
            detector_thresholds=THR,
            watermark={"applicable": True, "z": 7.4, "threshold": 4.0, "enforced": True},
            process={"draft_history": False},
        ).to_dict()
        self.assertEqual(r["tier"], "ORANGE")
        self.assertTrue(0 <= r["risk_score"] <= 100)

    def test_paste_record_alone_triggers_orange(self):
        r = triage(
            detector_scores={"stylometric": 0.1, "likelihood": 0.1, "neural": 0.02},
            detector_thresholds=THR,
            process={"paste_or_export_evidence": True, "draft_history": True, "timeline_consistent": False},
        ).to_dict()
        self.assertEqual(r["tier"], "ORANGE")

    def test_language_learner_mitigation(self):
        base = triage(detector_scores=ALL_HIGH, detector_thresholds=THR).to_dict()
        mit = triage(detector_scores=ALL_HIGH, detector_thresholds=THR, context={"language_learner": True}).to_dict()
        self.assertLess(mit["risk_score"], base["risk_score"])
        self.assertEqual(mit["tier"], "YELLOW")

    def test_tiers_ordered(self):
        self.assertEqual(TIER_ORDER, ["GREEN", "YELLOW", "ORANGE", "RED"])


if __name__ == "__main__":
    unittest.main()
