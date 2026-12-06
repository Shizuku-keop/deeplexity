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
        "dropped_translated": ans.get("dropped_translated", 0),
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
    ap.add_argument("-r", "--repeat", type=int, default=1,
                    help="同一条查询跑几遍。>1 时报告取中位数（见下方说明）")
    args = ap.parse_args()

    queries = load_queries(args.num)
    extra = args.pass_args.split() if args.pass_args else []

    rep = max(1, args.repeat)
    note = f"（每条跑 {rep} 遍，报告取中位数）" if rep > 1 else ""
    print(f"跑 {len(queries)} 条查询{note}\n" + "=" * 78)

    # 为什么需要 --repeat：
    # 同一条查询连跑两次，事实 76 vs 77、推论失效 7 vs 4、幻觉 0 vs 2。
    # 全部来自模型输出的随机性，不是代码差异。单次跑分看不出改动效果，
    # 只跑一遍就下结论，等于在噪声上做优化。
    def median(vals: list[float]) -> float:
        v = sorted(vals)
        n = len(v)
        m = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
        return int(m) if float(m).is_integer() else m

    rows = []
    for i, q in enumerate(queries, 1):
        print(f"[{i}/{len(queries)}] {q}", flush=True)
        runs = []
        for k in range(rep):
            if rep > 1:
                print(f"    第 {k + 1}/{rep} 遍…", flush=True)
            runs.append(run_one(q, extra))

        if rep == 1:
            r = runs[0]
        else:
            ok_runs = [x for x in runs if x.get("ok")]
            r = dict(ok_runs[0] if ok_runs else runs[0])
            for k in ("claims", "verified", "dropped", "dropped_truncated",
                      "truncated", "inferences", "dropped_inf", "gaps",
                      "cands", "elapsed"):
                vals = [x.get(k, 0) for x in runs if x.get("ok")]
                if vals:
                    r[k] = median(vals)
            r["spread"] = {k: [x.get(k, 0) for x in runs] for k in
                           ("claims", "dropped", "dropped_inf")}
            r["ok"] = len(ok_runs) == rep
        rows.append(r)
        if r["ok"]:
            note = f" 截断{r['truncated']}" if r.get("truncated") else ""
            print(f"    ✓ 事实 {r['verified']}/{r['claims']} 可倒查  "
                  f"推论 {r.get('inferences',0)} 成立/{r.get('dropped_inf',0)} 失效  "
                  f"幻觉嫌疑 {r['dropped']}{note}  gaps {r['gaps']}  {r['elapsed']}s")
            sp = r.get("spread")
            if sp:
                print(f"      离散：事实 {sp['claims']} · 幻觉 {sp['dropped']} · "
                      f"推论失效 {sp['dropped_inf']}")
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
    def fmt(x):
        return int(x) if float(x).is_integer() else x

    print(f"事实 {fmt(total_verified)}/{fmt(total_claims)} 可倒查")
    print(f"推论 {fmt(total_inf)} 条成立，{fmt(total_dropped_inf)} 条因前提失效被丢弃")
    total_cut = sum(r.get("dropped_truncated", 0) for r in rows)
    total_tr = sum(r.get("dropped_translated", 0) for r in rows)
    print(f"幻觉嫌疑 {fmt(total_dropped - total_cut - total_tr)} 条（quote 对不上原文）"
          f"，翻译当 quote {fmt(total_tr)} 条，证据截断致丢 {fmt(total_cut)} 条，"
          f"超上限截断 {fmt(total_trunc)} 条")
    if rep > 1:
        print(f"（每条跑 {rep} 遍取中位数；离散度见上方每条的「离散」行）")

    out = DATA / "bench-last.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"明细写到 {out}")
    print("\n剩下那条只能你自己判：这些答案，和你手动搜一遍比，值不值得用？")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
