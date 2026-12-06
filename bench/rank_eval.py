#!/usr/bin/env python3
"""排序 A/B：同一批候选上跑新旧两套打分公式。

为什么不是拿新结果去比 journal 里存的旧结果：搜索 API 的结果每天都在漂，
那样比出来的是「今天的搜索比昨天好/差」，不是「公式改得对不对」。

做法：对每个 dev 问题召回一次候选，然后 deepcopy 两份，
分别用 scoring="v1" 和 "v2" 走同一条 merge_and_score → pick_diverse，
比三件事：
  · 选中的 6 篇平均相关性（闸门是否把弱相关的挤出去）
  · 选中集合的重合度（改动到底动了多少）
  · 第一名是不是仍然被「字面沾边但不对题」的页面占着

用法：
    python3 bench/rank_eval.py                 # bench/queries.txt 全部
    python3 bench/rank_eval.py -n 3
    python3 bench/rank_eval.py --query "Linux 内核 6.12 有哪些值得注意的改动"
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))

from kernel.retrieve import (  # noqa: E402
    build_paths,
    merge_and_score,
    pick_diverse,
    recall,
    relevance,
    summarize_scores,
)


def load_queries(n: int | None) -> list[str]:
    p = ROOT / "bench" / "queries.txt"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out[:n] if n else out


def load_journal_paths() -> dict[str, dict]:
    """问题 → 最近一次的 paths / rewritten。

    复用历史记录里的检索路径，而不是重新改写 —— 改写要调模型，而且会引入
    第二个变量。这里只测排序，别的都固定住。
    """
    out: dict[str, dict] = {}
    if not (DATA / "journal.jsonl").exists():
        return out
    for line in (DATA / "journal.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        q = rec.get("query")
        if q:
            out[q] = {"paths": rec.get("paths") or [], "rewritten": rec.get("rewritten") or q}
    return out


def site(url: str) -> str:
    from urllib.parse import urlparse

    h = urlparse(url or "").netloc.lower()
    return h[4:] if h.startswith("www.") else h


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="排序公式 A/B")
    ap.add_argument("-n", type=int, default=None, help="只跑前 N 条")
    ap.add_argument("--query", default=None, help="单独跑一条")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--pick", type=int, default=6)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    queries = [args.query] if args.query else load_queries(args.n)
    hist = load_journal_paths()

    rows = []
    for q in queries:
        h = hist.get(q)
        if not h or not h["paths"]:
            print(f"跳过（journal 里没有这条的检索路径）：{q}")
            continue
        paths = h["paths"]
        rw = h["rewritten"]
        cands, diag = recall(paths, count=args.count, workers=4)
        if not cands:
            print(f"跳过（召回为空）：{q}")
            continue

        old = merge_and_score(copy.deepcopy(cands), query=rw, scoring="v1")
        new = merge_and_score(copy.deepcopy(cands), query=rw, scoring="v2")
        old_pick = pick_diverse(old, args.pick)
        new_pick = pick_diverse(new, args.pick)

        def mean_rel(picks):
            return sum(c.relevance for c in picks) / len(picks) if picks else 0.0

        old_urls = {c.url.split("#")[0] for c in old_pick}
        new_urls = {c.url.split("#")[0] for c in new_pick}
        overlap = len(old_urls & new_urls) / max(len(old_urls | new_urls), 1)

        rows.append({
            "query": q,
            "n_candidates": len(cands),
            "old_mean_rel": round(mean_rel(old_pick), 3),
            "new_mean_rel": round(mean_rel(new_pick), 3),
            "overlap": round(overlap, 2),
            "old_top1": old[0].url if old else "",
            "new_top1": new[0].url if new else "",
            "old_top1_rel": round(old[0].relevance, 2) if old else 0,
            "new_top1_rel": round(new[0].relevance, 2) if new else 0,
            "old_summary": summarize_scores(old),
            "new_summary": summarize_scores(new),
        })
        if args.json:
            continue

        print(f"\n{q}")
        print(f"  候选 {len(cands)}  路径 {len(paths)}")
        print(f"  {'':10}{'选中均值':>9}{'第一名相关性':>12}")
        print(f"  {'v1 旧':10}{rows[-1]['old_mean_rel']:>9.3f}{rows[-1]['old_top1_rel']:>12.2f}")
        print(f"  {'v2 新':10}{rows[-1]['new_mean_rel']:>9.3f}{rows[-1]['new_top1_rel']:>12.2f}")
        print(f"  重合度 {overlap:.0%}")
        print(f"  v1 top1  {site(rows[-1]['old_top1'])}  {rows[-1]['old_top1'][:88]}")
        print(f"  v2 top1  {site(rows[-1]['new_top1'])}  {rows[-1]['new_top1'][:88]}")

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return 0

    if rows:
        n = len(rows)
        o = sum(r["old_mean_rel"] for r in rows) / n
        w = sum(r["new_mean_rel"] for r in rows) / n
        ov = sum(r["overlap"] for r in rows) / n
        flipped = [r for r in rows if r["old_top1"] != r["new_top1"]]
        print("\n" + "=" * 60)
        print(f"{n} 条 dev  ·  选中集合平均重合度 {ov:.0%}")
        print(f"第一名变化 {len(flipped)}/{n} 条")
        for r in flipped:
            print(f"  {r['query'][:26]:<28} {site(r['old_top1'])} → {site(r['new_top1'])}")
        print(f"相关性均值 v1 {o:.3f} → v2 {w:.3f}")
        print("  ⚠ 相关性口径也从「token 比例」改成了「字符覆盖」，绝对值不可直接横比；")
        print("     能比的是排序有没有动、动得对不对（看上面第一名变化）。")
        print("这只测排序，不测答案质量。答案质量要等 P3 的评测集冻结后才有数。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
