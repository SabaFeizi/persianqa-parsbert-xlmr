"""Regression tests for the PersianQA protocol; no model downloads required."""
import unittest

from experiment import decode
from protocol import calibrate, clean_pool, evaluate, normalize, scores


class ProtocolTest(unittest.TestCase):
    def test_pool_cleaning_preserves_the_official_test(self):
        test = [dict(id="t", title="علي", context="A held-out passage.",
                     question="Who?", answers=[])]
        valid = dict(id="1", title="Train", context="A training passage.",
                     question="What?", answers=[])
        pool = [valid, dict(valid, id="2"), dict(valid, id="3", title="علی"),
                dict(valid, id="4", question="؟")]
        cleaned, removed = clean_pool(pool, test)
        self.assertEqual(cleaned, [valid])
        self.assertEqual(removed, {"blank_after_normalization": ["4"],
                                   "official_test_overlap": ["3"],
                                   "identical_qa_duplicate": ["2"]})
        self.assertEqual(test[0]["id"], "t")

    def test_persian_normalization(self):
        self.assertEqual(normalize("علي، كتابِ ۱۲\u200cنسخه"), "علی کتاب 12 نسخه")

    def test_multi_reference_and_abstention(self):
        self.assertEqual(scores("تهران", ["شهر تهران", "تهران"]), (1, 1))
        self.assertEqual(scores("شهر تهران", ["تهران"]), (0, 2 / 3))
        self.assertEqual(scores("", []), (1, 1))
        self.assertEqual(scores("", ["تهران"]), (0, 0))

    def test_calibration_tied_margins_and_decoding(self):
        rows = [dict(id="1", title="A", question="q", answers=[{"text": "تهران"}]),
                dict(id="2", title="B", question="q", answers=[]),
                dict(id="3", title="C", question="q", answers=[])]
        candidates = [("تهران", -3), ("تهران", 2), ("کرج", 2)]
        threshold = calibrate(rows, candidates)
        self.assertEqual(threshold, -3)
        metrics, _ = evaluate(rows, candidates, threshold)
        self.assertEqual(metrics["overall"]["f1"], 100)
        self.assertLess(calibrate(rows, [("کرج", 0)] * 3), 0)

    def test_span_cannot_select_question_or_invert(self):
        starts = [0, 50, 5, 1]
        ends = [0, 50, 1, 6]
        self.assertEqual(decode(starts, ends, [None, None, (2, 4), (5, 8)], 0),
                         ((11, 2, 8), 0))


if __name__ == "__main__":
    unittest.main()
