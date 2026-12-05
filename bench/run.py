#!/usr/bin/env python3
"""验收跑批。

自动检查前两条验收标准：
  1. 每条 claim 的 quote 能回到证据正文      → verified / total
  2. 资料里没写、模型自己补的句子数 = 0        → dropped 与 gaps 是否合理

第三条（「和手动搜索差不多」）只能人判断，脚本不替你做。

用法：
    python3 bench/run.py               # 跑 queries.txt 全部
    python3 bench/run.py -n 3          # 只跑前 3 条
    python3 bench/run.py --keep-going  # 单条失败继续
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DP = ROOT / "dp"
DATA = ROOT / "data"


def load_queries(limit: int | None) -> list[str]:
    p = Path(__file__).resolve().parent / "queries.txt"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out[:limit] if limit else out


def last_journal() -> dict | None:
    p = DATA / "journal.jsonl"
    if not p.exists():
        return None
    last = None
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                last = json.loads(line)
            except ValueError:
                continue
    return last


def run_one(q: str, extra: list[str]) -> dict:
    before = last_journal()
    before_id = before.get("run_id") if before else None

    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, str(DP), "ask", q, *extra],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    elapsed = round(time.time() - t0, 1)

    rec = last_journal()
    if not rec or rec.get("run_id") == before_id:
        return {
            "query": q,
            "ok": False,
            "reason": "没有产生新的 journal 记录",
            "stderr": (proc.stderr or "")[-500:],
            "elapsed": elapsed,
        }

    ans = rec.get("answer") or {}
    claims = ans.get("claims") or []
    verified = sum(1 for c in claims if c.get("verified"))
    return {
        "query": q,
        "ok": proc.returncode == 0 and len(claims) > 0 and verified == len(claims),
        "run_id": rec.get("run_id"),
        "claims": len(claims),
        "verified": verified,
        "dropped": ans.get("dropped", 0),
        "dropped_truncated": ans.get("dropped_truncated", 0),
        "truncated": ans.get("truncated", 0),
        "inferences": len(ans.get("inferences") or []),
        "dropped_inf": ans.get("dropped_inferences", 0),
        "gaps": len(ans.get("gaps") or []),
        "cands": rec.get("n_candidates", 0),
        "elapsed": elapsed,
        "stderr": "",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--num", type=int, default=None)
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--pass-args", default="", help="透传给 dp ask 的参数，如 '--pick 8'")
    args = ap.parse_args()

    queries = load_queries(args.num)
    extra = args.pass_args.split() if args.pass_args else []

    print(f"跑 {len(queries)} 条查询\n" + "=" * 78)
    rows = []
    for i, q in enumerate(queries, 1):
        print(f"[{i}/{len(queries)}] {q}", flush=True)
        r = run_one(q, extra)
        rows.append(r)
        if r["ok"]:
            note = f" 截断{r['truncated']}" if r.get("truncated") else ""
            print(f"    ✓ 事实 {r['verified']}/{r['claims']} 可倒查  "
                  f"推论 {r.get('inferences',0)} 成立/{r.get('dropped_inf',0)} 失效  "
                  f"幻觉嫌疑 {r['dropped']}{note}  gaps {r['gaps']}  {r['elapsed']}s")
        else:
            reason = r.get("reason") or f"{r.get('verified')}/{r.get('claims')} 断言通过"
            print(f"    ✗ {reason}")
            if r.get("stderr"):
                print("      " + r["stderr"].replace("\n", "\n      "))
            if not args.keep_going:
                break

    print("=" * 78)
    ok = sum(1 for r in rows if r["ok"])
    total_claims = sum(r.get("claims", 0) for r in rows)
    total_verified = sum(r.get("verified", 0) for r in rows)
    total_dropped = sum(r.get("dropped", 0) for r in rows)
    print(f"通过 {ok}/{len(rows)} 条查询")
    if total_claims:
        total_trunc = sum(r.get("truncated", 0) for r in rows)
    total_inf = sum(r.get("inferences", 0) for r in rows)
    total_dropped_inf = sum(r.get("dropped_inf", 0) for r in rows)
    print(f"事实 {total_verified}/{total_claims} 可倒查")
    print(f"推论 {total_inf} 条成立，{total_dropped_inf} 条因前提失效被丢弃")
    total_cut = sum(r.get("dropped_truncated", 0) for r in rows)
    print(f"幻觉嫌疑 {total_dropped - total_cut} 条（quote 对不上原文）"
          f"，证据截断致丢 {total_cut} 条，超上限截断 {total_trunc} 条")

    out = DATA / "bench-last.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"明细写到 {out}")
    print("\n剩下那条只能你自己判：这些答案，和你手动搜一遍比，值不值得用？")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
