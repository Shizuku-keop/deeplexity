#!/usr/bin/env python3
"""检索质量探针：用 DeepSeek Search API 打真实中文 query，看信号分布。

这个脚本存在的意义：在写任何排序逻辑之前，先量清楚 API 到底给了什么。
它复现了 v0.1 设计文档里的那张边界表——summary 时有时无、authority 是常量、
rerank_score 尾部是位置先验。

用法：
    python3 probe/probe_run.py                    # 用默认 21 条 query
    DEEPSEEK_API_KEY=sk-... python3 probe/probe_run.py
    python3 probe/probe_run.py --out result.json

key 解析顺序见 kernel/config.py（环境变量 → .env → ~/.config/deeplexity/key → 交互输入）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

# 允许直接 python3 probe/probe_run.py 跑，不必先安装成包
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kernel.config import BASE_URL, resolve_api_key  # noqa: E402

H: dict[str, str] = {}

QUERIES = [
    ("fact",    "DeepSeek V4 模型参数量"),
    ("fact",    "Python GIL 是什么"),
    ("fact",    "Rust 所有权规则"),
    ("fact",    "btrfs 和 ext4 的区别"),
    ("fact",    "KDE Plasma 6 新特性"),
    ("fresh",   "2026年12月 AI 新闻"),
    ("fresh",   "DeepSeek 最新模型"),
    ("fresh",   "Python 3.14 新特性"),
    ("fresh",   "Linux 内核 6.12 变更"),
    ("fresh",   "今年 AI 创业方向"),
    ("multi",   "DeepSeek 和 OpenAI 谁的 MoE 论文更早"),
    ("multi",   "Manjaro 和 Arch Linux 的关系"),
    ("multi",   "Claude Code 怎么接 DeepSeek"),
    ("multi",   "bge-small-zh 和 m3e 哪个更适合中文检索"),
    ("multi",   "Perplexity Search API 返回哪些字段"),
    ("compare", "Rust 还是 Go 适合写 CLI 工具"),
    ("compare", "btrfs 和 zfs 哪个好"),
    ("compare", "本地大模型还是云端 API"),
    ("compare", "Neovim 和 VSCode 对比"),
    ("compare", "Wayland 和 X11 现在该用哪个"),
    ("short",   "DeepSeek 收费"),
]

CJK = re.compile(r"[\u4e00-\u9fff]")


def search(q: str, need_content: bool = False, count: int = 20):
    t0 = time.time()
    try:
        r = requests.post(
            f"{BASE_URL}/v1/tools/search",
            headers=H,
            timeout=40,
            json={"query": q[:128], "count": count, "need_content": need_content},
        )
        dt = time.time() - t0
        if r.status_code != 200:
            return q, None, dt, f"HTTP {r.status_code}: {r.text[:200]}"
        return q, r.json().get("results", []), dt, None
    except Exception as e:
        return q, None, time.time() - t0, repr(e)[:200]


def fetch(url: str):
    t0 = time.time()
    try:
        r = requests.post(f"{BASE_URL}/v1/tools/fetch", headers=H, timeout=40, json={"url": url})
        return url, r.status_code, (r.json() if r.status_code == 200 else r.text[:200]), time.time() - t0
    except Exception as e:
        return url, -1, repr(e)[:200], time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description="DeepSeek Search API 信号分布探针")
    ap.add_argument("--out", default="", help="结果 JSON 路径（默认 probe/search_probe.json）")
    ap.add_argument("--count", type=int, default=20, help="每条 query 取多少结果")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    global H
    H = {
        "Authorization": f"Bearer {resolve_api_key()}",
        "Content-Type": "application/json",
    }

    out: dict = {
        "meta": {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "n_queries": len(QUERIES)},
        "rows": [], "content_probe": [], "fetch_probe": [],
    }

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(search, q, False, args.count) for _, q in QUERIES]
        results = [f.result() for f in futs]
    by_q = {q: (res, dt, err) for q, res, dt, err in results}

    for cat, q in QUERIES:
        res, dt, err = by_q[q]
        row: dict = {"cat": cat, "query": q, "latency_s": round(dt, 2), "error": err}
        if res is not None:
            rr = [x.get("rerank_score") for x in res]
            au = [x.get("authority") for x in res]
            sm = [len(x.get("summary") or "") for x in res]
            dates = [x.get("date") for x in res]
            row.update({
                "n": len(res),
                "rerank_min": min(rr) if rr else None,
                "rerank_med": round(statistics.median(rr), 2) if rr else None,
                "rerank_max": max(rr) if rr else None,
                "rerank_ge15": sum(1 for v in rr if v is not None and v >= 1.5),
                "rerank_lt10": sum(1 for v in rr if v is not None and v < 1.0),
                "auth_dist": {str(k): au.count(k) for k in [-1, 0, 1, 2, 3, 4]},
                "auth_ge3": sum(1 for v in au if v is not None and v >= 3),
                "summary_len_med": int(statistics.median(sm)) if sm else 0,
                "summary_len_min": min(sm) if sm else 0,
                "date_null": sum(1 for d in dates if not d),
                "cn_titles": sum(1 for x in res if CJK.search(x.get("title") or "")),
                "top5": [
                    {"t": (x.get("title") or "")[:60], "u": x.get("url"),
                     "rr": x.get("rerank_score"), "au": x.get("authority"),
                     "date": (x.get("date") or "")[:10]}
                    for x in res[:5]
                ],
            })
        out["rows"].append(row)

    # need_content 探针
    for q in ["btrfs 和 ext4 的区别", "DeepSeek V4 模型参数量", "2026年12月 AI 新闻"]:
        qq, res, dt, err = search(q, need_content=True, count=5)
        lens = [len(x.get("content") or "") for x in (res or [])]
        out["content_probe"].append({
            "query": q, "latency_s": round(dt, 2), "err": err,
            "content_lens": lens, "n_nonempty": sum(1 for ln in lens if ln > 0),
        })

    # fetch 探针：取第一条高 rerank 结果的 url
    urls: list[str] = []
    for row in out["rows"]:
        for t in (row.get("top5") or [])[:2]:
            if (t.get("rr") or 0) >= 1.5 and t.get("u"):
                urls.append(t["u"])
        if len(urls) >= 2:
            break
    with ThreadPoolExecutor(max_workers=2) as ex:
        fr = [f.result() for f in [ex.submit(fetch, u) for u in urls[:2]]]
    for u, code, body, dt in fr:
        if isinstance(body, dict):
            out["fetch_probe"].append({
                "url": u, "code": code, "latency_s": round(dt, 2),
                "title": (body.get("title") or "")[:80],
                "content_len": len(body.get("content") or ""),
            })
        else:
            out["fetch_probe"].append({"url": u, "code": code, "latency_s": round(dt, 2), "err": str(body)[:150]})

    p = Path(args.out) if args.out else Path(__file__).resolve().parent / "search_probe.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{'cat':8} {'n':>2} {'rr_med':>6} {'rr_max':>6} {'>=1.5':>5} {'<1.0':>4} "
          f"{'au>=3':>5} {'sum_len':>7} {'dtnull':>6} {'cn':>2}  query")
    for r in out["rows"]:
        if r.get("error"):
            print(f"{r['cat']:8} ERR {r['error'][:60]}  {r['query']}")
            continue
        print(f"{r['cat']:8} {r['n']:>2} {r['rerank_med']:>6} {r['rerank_max']:>6} "
              f"{r['rerank_ge15']:>5} {r['rerank_lt10']:>4} {r['auth_ge3']:>5} "
              f"{r['summary_len_med']:>7} {r['date_null']:>6} {r['cn_titles']:>2}  {r['query']}")

    print("\n--- content_probe (need_content=true) ---")
    for c in out["content_probe"]:
        print(c)
    print("\n--- fetch_probe ---")
    for c in out["fetch_probe"]:
        print(c)
    print("\nJSON ->", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
