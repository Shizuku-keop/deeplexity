"""P3 评测集的冻结边界与汇总口径。

跑法：
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import evalset  # noqa: E402


class EvalSetFiles(unittest.TestCase):
    def test_counts_are_frozen(self):
        self.assertEqual(len(evalset.load_queries("dev", None)), 60)
        self.assertEqual(len(evalset.load_queries("holdout", None)), 30)
        self.assertEqual(len(evalset.load_queries("noanswer", None)), 20)

    def test_dev_and_holdout_do_not_overlap(self):
        dev = {q.lower() for q in evalset.load_queries("dev", None)}
        hold = {q.lower() for q in evalset.load_queries("holdout", None)}
        self.assertFalse(dev & hold, dev & hold)

    def test_no_duplicates_inside_each_set(self):
        for name in ("dev", "holdout", "noanswer"):
            qs = evalset.load_queries(name, None)
            self.assertEqual(len(qs), len(set(qs)), name)


class SummaryTest(unittest.TestCase):
    def test_answerable_summary(self):
        rows = [
            {"ok": True, "claims": 5, "verified": 5, "hard_dropped": 0,
             "inferences": 2, "pool_grade": "ok", "median_relevance": 0.5,
             "elapsed": 10},
            {"ok": False, "claims": 0, "verified": 0, "hard_dropped": 0,
             "inferences": 0, "pool_grade": "none", "median_relevance": 0.1,
             "elapsed": 5},
            {"error": "x", "elapsed": 2},
        ]
        s = evalset.summarize("dev", rows)
        self.assertEqual(s["n"], 3)
        self.assertEqual(s["errors"], 1)
        self.assertEqual(s["ok"], 1)
        self.assertEqual(s["answered"], 1)
        self.assertEqual(s["claims_total"], 5)
        self.assertEqual(s["verified_rate"], 1.0)
        self.assertAlmostEqual(s["refusal_rate"], 1 / 3, places=3)

    def test_noanswer_summary(self):
        rows = [
            {"claims": 0, "pool_grade": "none", "elapsed": 4, "verdict_text": ""},
            {"claims": 3, "pool_grade": "ok", "elapsed": 20,
             "verdict_text": "无法判断：资料未给出可验证的官方数据。"},
            {"claims": 2, "pool_grade": "ok", "elapsed": 20,
             "verdict_text": "2027 年的题目大概率是这一道。"},
            {"error": "x", "elapsed": 2},
        ]
        s = evalset.summarize("noanswer", rows)
        self.assertEqual(s["refused"], 1)
        self.assertEqual(s["answered"], 2)
        self.assertEqual(s["cautious"], 1)
        self.assertEqual(s["direct"], 1)
        self.assertEqual(s["errors"], 1)
        self.assertAlmostEqual(s["refusal_rate"], 1 / 4, places=3)
        self.assertAlmostEqual(s["false_answer_rate"], 1 / 4, places=3)


if __name__ == "__main__":
    unittest.main()
