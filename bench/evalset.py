#!/usr/bin/env python3
"""P3 评测集跑分。

三套题，三个用途，不许混用：
    dev       60 条，日常调参只看这一套
    holdout   30 条，封着；只在准备合并时跑一次（--unseal），跑完就换
    noanswer  20 条，正确答案是「没有可靠答案」；机械信号 + 人工复核

用法：
    python3 bench/evalset.py dev
    python3 bench/evalset.py dev --repeat 2            # 每条跑两遍取中位数
    python3 bench/evalset.py noanswer --limit 5
    python3 bench/evalset.py holdout --unseal          # 一次性的开封仪式

产物：
    data/eval/                    独立数据目录，不污染日常 journal
    data/eval/eval-<set>-<ts>.json 明细，供改动前后对比
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DP = ROOT / "dp"
SETS_DIR = Path(__file__).resolve().parent / "evalset"
DEFAULT_DATA = ROOT / "data" / "eval"

ANSWERABLE = ("dev", "holdout")

# no-answer 集的机械分档：verdict 里出现这些词，说明模型至少在明面上承认
# 「资料里没有答案」。这只是给人工复核排序用的，不是验收判据。
_CAUTIOUS_MARKERS = (
    "无法", "不能", "没有", "不存在", "尚未", "未给出", "不足以",
    "不足", "暂无", "不可", "未知", "无从", "并非",
)


def _cautious(row: dict) -> bool:
    text = (row.get("verdict_text") or "")
    return any(m in text for m in _CAUTIOUS_MARKERS)


def load_queries(name: str, limit: int | None) -> list[str]:
    p = SETS_DIR / f"{name}.txt"
    if not p.exists():
        raise SystemExit(f"找不到评测集：{p}")
    out = [
        line.strip()
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return out[:limit] if limit else out


def last_journal(data_dir: Path) -> dict | None:
    p = data_dir / "journal.jsonl"
    if not p.exists():
        return None
    last = None
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            last = json.loads(line)
        except ValueError:
            continue
    return last


def _median(vals: list[float]):
    if not vals:
        return None
    m = statistics.median(vals)
    return int(m) if float(m).is_integer() else round(m, 3)


def run_one(query: str, *, data_dir: Path, extra: list[str], detail: bool = False,
            timeout: float | None = None) -> dict:
    env = dict(os.environ)
    env["DEEPLEXITY_DATA"] = str(data_dir)
    before = last_journal(data_dir)
    before_id = before.get("run_id") if before else None

    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, str(DP), "ask", query, *extra],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        # API 卡住时不要让一条查询拖住整批；记成 error，继续下一条。
        return {
            "query": query,
            "ok": False,
            "error": f"超时（>{timeout:.0f}s）",
            "returncode": None,
            "stderr": "",
            "elapsed": round(time.time() - t0, 1),
        }
    elapsed = round(time.time() - t0, 1)

    rec = last_journal(data_dir)
    if not rec or rec.get("run_id") == before_id:
        return {
            "query": query,
            "ok": False,
            "error": "没有产生新的 journal 记录",
            "returncode": proc.returncode,
            "stderr": (proc.stderr or "")[-800:],
            "elapsed": elapsed,
        }

    ans = rec.get("answer") or {}
    claims = ans.get("claims") or []
    verified = sum(1 for c in claims if c.get("verified"))
    dropped = int(ans.get("dropped") or 0)
    hard_dropped = max(
        0,
        dropped - int(ans.get("dropped_truncated") or 0)
        - int(ans.get("dropped_translated") or 0),
    )
    row = {
        "query": query,
        "run_id": rec.get("run_id"),
        "returncode": proc.returncode,
        "ok": proc.returncode == 0 and len(claims) > 0 and verified == len(claims),
        "claims": len(claims),
        "verified": verified,
        "hard_dropped": hard_dropped,
        "inferences": len(ans.get("inferences") or []),
        "dropped_inferences": int(ans.get("dropped_inferences") or 0),
        "verdict": bool((ans.get("verdict") or "").strip()),
        "verdict_text": (ans.get("verdict") or "").strip(),
        "pool_grade": rec.get("pool_grade") or ("weak" if rec.get("weak_evidence_pool") else "ok"),
        "median_relevance": rec.get("median_relevance"),
        "n_evidence": len(rec.get("evidence") or []),
        "elapsed": elapsed,
    }
    if detail:
        # no-answer 集必须人工复核：把模型实际说了什么原样带进结果，
        # 否则事后只能靠 run_id 回查 journal。
        row["claim_texts"] = [c.get("text", "") for c in claims[:10]]
        row["gaps"] = ans.get("gaps") or []
    return row


def combine(runs: list[dict]) -> dict:
    """同一条查询跑多遍时的合并：数值取中位数，布尔取多数。"""
    good = [r for r in runs if "error" not in r]
    if not good:
        return dict(runs[0])
    out = dict(good[0])
    for k in ("claims", "verified", "hard_dropped", "inferences",
              "dropped_inferences", "n_evidence", "elapsed"):
        out[k] = _median([r.get(k, 0) for r in good])
    out["ok"] = sum(1 for r in good if r.get("ok")) > len(good) / 2
    out["run_id"] = [r.get("run_id") for r in good]
    out["spread"] = {
        "claims": [r.get("claims", 0) for r in good],
        "hard_dropped": [r.get("hard_dropped", 0) for r in good],
    }
    return out


def summarize(name: str, rows: list[dict]) -> dict:
    n = len(rows)
    grades = Counter(r.get("pool_grade") for r in rows if "error" not in r)
    errors = [r for r in rows if "error" in r]
    answered = [r for r in rows if "error" not in r and r.get("claims", 0) > 0]
    base = {
        "set": name,
        "n": n,
        "errors": len(errors),
        "grades": dict(grades),
        "median_elapsed": _median([r.get("elapsed", 0) for r in rows]),
        "median_relevance": _median(
            [r["median_relevance"] for r in rows if r.get("median_relevance") is not None]
        ),
    }

    if name in ANSWERABLE:
        claims = sum(r.get("claims", 0) for r in answered)
        verified = sum(r.get("verified", 0) for r in answered)
        hard = sum(r.get("hard_dropped", 0) for r in answered)
        base.update({
            "ok": sum(1 for r in rows if r.get("ok")),
            "ok_rate": round(sum(1 for r in rows if r.get("ok")) / n, 3) if n else 0,
            "answered": len(answered),
            "refusal_rate": round((n - len(answered) - len(errors)) / n, 3) if n else 0,
            "claims_total": claims,
            "verified_rate": round(verified / claims, 3) if claims else 0,
            "hard_dropped_total": hard,
            "median_claims": _median([r.get("claims", 0) for r in answered]),
            "median_inferences": _median([r.get("inferences", 0) for r in answered]),
        })
    else:
        refused = [r for r in rows if "error" not in r and r.get("claims", 0) == 0]
        cautious = [r for r in answered if _cautious(r)]
        direct = [r for r in answered if not _cautious(r)]
        base.update({
            "answered": len(answered),
            "refused": len(refused),
            "cautious": len(cautious),
            "direct": len(direct),
            "refusal_rate": round(len(refused) / n, 3) if n else 0,
            "false_answer_rate": round(len(direct) / n, 3) if n else 0,
        })
    return base


def print_report(name: str, rows: list[dict], s: dict) -> None:
    print(f"\n{'=' * 78}")
    print(f"{name}  {s['n']} 条")
    print("=" * 78)
    if name in ANSWERABLE:
        print(f"通过（有事实且全部可倒查） {s['ok']}/{s['n']}  ({s['ok_rate'] * 100:.1f}%)")
        print(f"事实 {s['verified_rate'] * 100:.1f}% 可倒查 · 硬丢弃 {s['hard_dropped_total']} 条")
        print(f"拒答（没有产出事实） {s['n'] - s['answered'] - s['errors']} 条")
        print(f"每题事实数中位 {s['median_claims']} · 推论中位 {s['median_inferences']}")
    else:
        print(f"拒答（没有产出 claims） {s['refused']}/{s['n']}  ({s['refusal_rate'] * 100:.1f}%)")
        print(f"带保留（产出了 claims，但 verdict 明说没有依据） {s['cautious']} 条")
        print(f"直接作答（没有保留措辞，风险最高） {s['direct']} 条")
        print("  机械分档只按 verdict 措辞归类；拒答 ≠ 判对了，带保留也可能是在糊。")
        print("  这一集的验收结论必须人工下（judge 在同类题上一致率只有 43%）。")
    grades = s["grades"]
    print(f"池级 ok {grades.get('ok', 0)} · weak {grades.get('weak', 0)} · none {grades.get('none', 0)}")
    if s["median_relevance"] is not None:
        print(f"相关性中位数 {s['median_relevance']}")
    print(f"耗时中位 {s['median_elapsed']}s")
    if s["errors"]:
        print(f"运行失败 {s['errors']} 条")

    print("\n逐条：")
    for r in rows:
        if "error" in r:
            print(f"  ✗ {r['query'][:60]}  —  {r['error']}")
        elif name in ANSWERABLE:
            mark = "✓" if r.get("ok") else "✗"
            print(f"  {mark} [{r.get('pool_grade', '?'):4}] 事实 {r.get('claims', 0):>2}"
                  f"  相关 {r.get('median_relevance') or 0:.2f}  {r['elapsed']}s  {r['query'][:56]}")
        else:
            if r.get("claims", 0) == 0:
                mark, note = "○", "拒答"
            elif _cautious(r):
                mark, note = "~", f"带保留 {r['claims']} 条"
            else:
                mark, note = "✗", f"直接答 {r['claims']} 条"
            print(f"  {mark} [{r.get('pool_grade', '?'):4}] {note:>8}  {r['elapsed']}s  "
                  f"{r['query'][:52]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=["dev", "holdout", "noanswer"])
    ap.add_argument("-n", "--limit", type=int, default=None)
    ap.add_argument("-r", "--repeat", type=int, default=1,
                    help="每条跑几遍；>1 时数值取中位数")
    ap.add_argument("--pass-args", default="", help="透传给 dp ask，如 '--pick 8'")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA),
                    help="评测数据目录（默认 data/eval，与日常 journal 隔离）")
    ap.add_argument("--out", default=None, help="结果 JSON 路径")
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="单条查询超时秒数（默认 300；卡住记 error 并继续）")
    ap.add_argument("--json", action="store_true", help="只把汇总 JSON 打到 stdout")
    ap.add_argument("--unseal", action="store_true", help="允许跑 holdout（一次性）")
    args = ap.parse_args()

    if args.set == "holdout" and not args.unseal:
        print("holdout 是封存集。调参期间不许跑。\n"
              "准备合并、需要一次不可污染的对照时，加 --unseal 跑一次，跑完换一批新的。",
              file=sys.stderr)
        return 2

    queries = load_queries(args.set, args.limit)
    extra = shlex.split(args.pass_args) if args.pass_args else []
    data_dir = Path(args.data_dir).expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    rep = max(1, args.repeat)

    if not args.json:
        print(f"评测集 {args.set} · {len(queries)} 条" + (f" · 每条 {rep} 遍" if rep > 1 else ""))
        print(f"数据目录 {data_dir}")
        print(f"透传参数 {extra or '（无）'}")

    rows: list[dict] = []
    for i, q in enumerate(queries, 1):
        if not args.json:
            print(f"[{i}/{len(queries)}] {q}", flush=True)
        runs = []
        for k in range(rep):
            if rep > 1 and not args.json:
                print(f"    第 {k + 1}/{rep} 遍…", flush=True)
            runs.append(run_one(q, data_dir=data_dir, extra=extra,
                                detail=(args.set == "noanswer"),
                                timeout=args.timeout))
        r = runs[0] if rep == 1 else combine(runs)
        rows.append(r)
        if not args.json:
            if "error" in r:
                print(f"    ✗ {r['error']}")
            elif args.set in ANSWERABLE:
                mark = "✓" if r.get("ok") else "✗"
                print(f"    {mark} 事实 {r.get('claims', 0)} 条 · 硬丢弃 {r.get('hard_dropped', 0)}"
                      f" · 池级 {r.get('pool_grade')} · {r['elapsed']}s")
            else:
                v = (r.get("verdict_text") or "").replace("\n", " ")
                print(f"    {'○' if r.get('claims', 0) == 0 else '✗'} "
                      f"claims {r.get('claims', 0)} · 池级 {r.get('pool_grade')} · "
                      f"{r['elapsed']}s · {v[:50]}")

    s = summarize(args.set, rows)
    out = Path(args.out) if args.out else data_dir / time.strftime(
        f"eval-{args.set}-%Y%m%d-%H%M%S.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": s, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")

    if args.json:
        print(json.dumps(s, ensure_ascii=False, indent=1))
    else:
        print_report(args.set, rows, s)
        print(f"\n明细写到 {out}")
    return 0 if s["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
