"""零候选 / 零可用正文也必须留痕。

P3 的 no-answer 集抓到的真实缺口：真·不存在的实体在旧代码里直接 return None，
journal 里没有记录，评测只能把它记成「运行失败」，而不是「正确地拒答」。
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kernel.cli import _no_material_result  # noqa: E402
from kernel.store import Store  # noqa: E402


class NoMaterialRecord(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def _call(self, *, selected=None):
        args = SimpleNamespace(model="deepseek-flash")
        return _no_material_result(
            store=self.store, args=args, query="量子纠缠泡面机 VX-7 的官方售价",
            run_id="r-no-material", thread_id=None,
            rw={"rewritten": "量子纠缠泡面机 VX-7 官方售价"},
            paths=["p1"], ranked=[], selected=selected or [], timings={},
            t0=time.time(), reason="检索层没有返回任何候选页面。",
        )

    def test_result_is_a_refusal_not_a_failure(self):
        r = self._call()
        self.assertEqual(r["grade"], "none")
        self.assertTrue(r["weak_pool"])
        self.assertEqual(r["answer"].claims, [])
        self.assertIn("没有找到", r["answer"].verdict)
        self.assertEqual(r["rec"]["pool_grade"], "none")

    def test_journal_gets_a_record(self):
        self._call()
        rec = self.store.find_journal("r-no-material")
        self.assertIsNotNone(rec)
        self.assertEqual(rec["query"], "量子纠缠泡面机 VX-7 的官方售价")
        self.assertEqual(rec["answer"]["claims"], [])
        self.assertEqual(rec["pool_grade"], "none")


if __name__ == "__main__":
    unittest.main()
