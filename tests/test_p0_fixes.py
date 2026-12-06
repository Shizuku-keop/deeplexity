"""P0 修复回归：quote 归一化、空内容查询、journal 字段。

跑法：
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kernel.cli import _query_problem  # noqa: E402
from kernel.gens import quote_matches, verify_claim  # noqa: E402
from kernel.models import Answer, Claim, Evidence  # noqa: E402
from kernel.retrieve import (  # noqa: E402
    _relevance_tokens,
    has_only_stopwords,
    relevance,
)


def _evidence(markdown: str = "alpha beta gamma 正文") -> Evidence:
    return Evidence.build(
        url="https://example.com/x",
        final_url="https://example.com/x",
        fetched_at="2026-12-06T00:00:00+00:00",
        http_status=200,
        markdown=markdown,
    )


class QuoteGateRegression(unittest.TestCase):
    def test_markup_only_and_padded_quotes_are_rejected(self):
        ev = _evidence()
        by_id = {ev.evidence_id: ev}
        for quote in ("||||||||", "********", "```````a", "【】【】【】【】"):
            claim = verify_claim(
                Claim(text="x", evidence_ids=[ev.evidence_id], quote=quote), by_id
            )
            self.assertFalse(claim.verified, f"应拒绝：{quote!r}")

    def test_short_normalized_content_is_rejected(self):
        ev = _evidence()
        for quote in ("``````ab", "````abcde"):
            claim = verify_claim(
                Claim(text="x", evidence_ids=[ev.evidence_id], quote=quote),
                {ev.evidence_id: ev},
            )
            self.assertFalse(claim.verified, f"应拒绝：{quote!r}")

    def test_six_content_chars_after_markup_still_passes(self):
        ev = _evidence("abcdef 正文")
        claim = verify_claim(
            Claim(text="x", evidence_ids=[ev.evidence_id], quote="````abcdef"),
            {ev.evidence_id: ev},
        )
        self.assertTrue(claim.verified)

    def test_legitimate_short_table_quote_still_passes(self):
        # 去标记后 7 字，不能被内容长度下限误杀。
        ev = _evidence("上下文长度 | 1M")
        claim = verify_claim(
            Claim(text="x", evidence_ids=[ev.evidence_id], quote="上下文长度 | 1M"),
            {ev.evidence_id: ev},
        )
        self.assertTrue(claim.verified)

    def test_real_quote_still_passes(self):
        ev = _evidence()
        claim = verify_claim(
            Claim(text="x", evidence_ids=[ev.evidence_id], quote="alpha beta gamma"),
            {ev.evidence_id: ev},
        )
        self.assertTrue(claim.verified)
        self.assertTrue(quote_matches("alpha beta gamma", ev.markdown))

    def test_whitespace_quote_is_rejected(self):
        ev = _evidence()
        claim = verify_claim(
            Claim(text="x", evidence_ids=[ev.evidence_id], quote="   \n\t  "),
            {ev.evidence_id: ev},
        )
        self.assertFalse(claim.verified)


class RelevanceGateRegression(unittest.TestCase):
    def test_stopword_only_query_scores_zero(self):
        for query in ("为什么", "什么", "the", "是什么", "怎么办", "怎么样", "什么意思", "咋回事"):
            self.assertEqual(relevance(query, "完全无关的正文 alpha beta"), 0.0, query)
            self.assertEqual(_relevance_tokens(query, "完全无关的正文 alpha beta"), 0.0, query)

    def test_real_query_still_scores(self):
        self.assertGreater(relevance("Linux 6.12 改动", "Linux 6.12 有哪些改动"), 0.0)
        self.assertGreater(relevance("GIL 是什么", "Python GIL 是什么"), 0.0)

    def test_query_gate_rejects_no_content_queries(self):
        for query in ("为什么", "什么", "the", "___", "??",
                      "是什么", "怎么办", "怎么样", "什么意思", "咋回事"):
            self.assertIsNotNone(_query_problem(query), query)
        for query in ("Linux 6.12 有哪些改动", "GIL 是什么", "怎么办 Python 脚本"):
            self.assertIsNone(_query_problem(query), query)

    def test_non_chinese_words_are_not_mistaken_for_stopwords(self):
        # 假名切不出 token，不能因此判成「只有疑问词」；入口层不该替它下判断。
        self.assertFalse(has_only_stopwords("りんご"))
        self.assertIsNone(_query_problem("りんご"))


class JournalSerializationRegression(unittest.TestCase):
    def test_dropped_translated_is_serialized(self):
        answer = Answer(
            query="q",
            dropped=1,
            dropped_truncated=2,
            dropped_translated=3,
            truncated=4,
            dropped_inferences=5,
        )
        payload = answer.to_dict()
        self.assertEqual(payload["dropped_translated"], 3)
        self.assertEqual(payload["dropped_truncated"], 2)
        self.assertEqual(payload["dropped_inferences"], 5)


if __name__ == "__main__":
    unittest.main()
