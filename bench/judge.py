#!/usr/bin/env python3
"""回答性判分：这个答案有没有回答问题。

为什么必须单独判：
run `20261206-085812` 的真相是 —— 12 条事实全 verified，0 丢弃，看起来完全成功，
但 gaps 里自己写着「文件系统、网络、安全、架构支持等方面的改动，资料完全未涉及」。
问的是「有哪些值得注意的改动」，答的是「零散挑几个 + 一大串没覆盖」。

忠实度（quote 对得上）和回答性（答没答到）是两件事，前者已饱和（负样本 0% 漏检），
失败在后者身上长得完全像成功。

只判回答性，不判事实正确性 —— 后者没法靠自评解决。

self-preference 偏差：生成用 flash，judge 用 pro，再拿 flash 判一遍做对照。
两个模型都同族，绝对值不可信；**只看趋势和分歧**——
分歧样本才是最该人看的部分。

用法：
    python3 bench/judge.py -n 20              # 抽 20 条历史答案
    python3 bench/judge.py --run 20261206-085812-9ad53d
    python3 bench/judge.py -n 40 --only-gaps  # 只判 gaps 多的那次
    python3 bench/judge.py -n 20 --save       # 写进 data/judge.jsonl

结果可以重跑：同一 run 会追加一条，按 judge_model 分开统计。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))

from kernel.gens import _chat  # noqa: E402

GRADES = ("直接回答", "部分回答", "回避")

JUDGE_SYS = """你是答案质量评审。只判断一件事：这个答案有没有回答用户提出的问题。

不要判断事实对不对（那需要查证），不要评价文风，不要要求它更长。

三档：
- 直接回答：答案给出了问题要的那个东西（数字、机制、判断、结论、是否）
- 部分回答：只答了一部分，或者答的是相邻的问题（问 A 答 B 的一部分）
- 回避：没有回答问题，只是罗列材料里相关的事实

判断方法：假设材料还没读，只看问题。这个答案能不能让人不再问同一个问题？
不能，就不是「直接回答」。

**注意一种容易误判的情况**：有些问题在公开资料里本来就没有答案
（某本作业本第几题的答案、某场考试会考什么、某公司的内部数据）。
这时候**明确说出「资料里没有、为什么没有」就是对这类问题的正确答案**，
要判「直接回答」，不要判「回避」。回避指的是含糊带过、假装答了，
或者丢一堆相邻信息让人自己去猜。

区分标准：读完这个答案，用户是否清楚地知道「这个信息在现有资料里不存在」？
知道 → 直接回答。仍然不清楚有没有、只是看到一堆相关材料 → 回避。

只输出 JSON：{"grade": "直接回答|部分回答|回避", "why": "不超过 25 字，指出具体缺什么"}
"""


def answer_text(rec: dict, *, max_claims: int = 40) -> str:
    """把一次 journal 记录压成评审用文本。不带证据正文，只看答案本身。"""
    ans = rec.get("answer") or {}
    lines: list[str] = []
    v = (ans.get("verdict") or "").strip()
    if v:
        lines.append(f"判定：{v}")
    claims = ans.get("claims") or []
    if claims:
        lines.append(f"事实 {len(claims)} 条：")
        for i, c in enumerate(claims[:max_claims], 1):
            lines.append(f"  [{i}] {c.get('text', '')}")
        if len(claims) > max_claims:
            lines.append(f"  …另有 {len(claims) - max_claims} 条")
    else:
        lines.append("事实：无")
    infs = ans.get("inferences") or []
    if infs:
        lines.append(f"推论 {len(infs)} 条：")
        for i in infs[:12]:
            lines.append(f"  ~ {i.get('text', '')}")
    gaps = ans.get("gaps") or []
    if gaps:
        lines.append(f"资料未覆盖 {len(gaps)} 项，前几项：")
        for g in gaps[:6]:
            lines.append(f"  ? {g}")
    return "\n".join(lines)


def judge_one(query: str, rec: dict, *, model: str) -> dict:
    user = f"问题：{query}\n\n答案：\n{answer_text(rec)}\n\n只输出规定的 JSON。"
    raw = _chat(
        [{"role": "system", "content": JUDGE_SYS},
         {"role": "user", "content": user}],
        model=model, timeout=90.0, thinking=False,
    )
    txt = (raw or "").strip()
    if txt.startswith("```"):
        import re

        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
    try:
        obj = json.loads(txt)
    except ValueError:
        # 偶尔会包一层解释，抓第一个 {...}
        import re

        m = re.search(r"\{.*\}", txt, re.S)
        obj = json.loads(m.group(0)) if m else {}
    grade = str(obj.get("grade") or "").strip()
    if grade not in GRADES:
        # 模型自由发挥时按最保守的解释落档，并留痕
        for g in GRADES:
            if g in grade:
                break
        else:
            g = "?"
        grade = g
    return {"grade": grade, "why": str(obj.get("why") or "").strip()[:60], "model": model}


def load_records(limit: int | None, seed: int, only_gaps: bool,
                 match: str | None = None) -> list[dict]:
    if not (DATA / "journal.jsonl").exists():
        return []
    recs = []
    for line in (DATA / "journal.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        ans = rec.get("answer") or {}
        if not (ans.get("claims") or ans.get("verdict")):
            continue
        recs.append(rec)
    if only_gaps:
        recs = [r for r in recs if len((r.get("answer") or {}).get("gaps") or []) >= 3]
    if match:
        recs = [r for r in recs if match in (r.get("query") or "")]
    random.Random(seed).shuffle(recs)
    return recs[:limit] if limit else recs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="回答性判分")
    ap.add_argument("-n", type=int, default=20, help="判多少条（默认 20，全量很贵）")
    ap.add_argument("--run", default=None, help="只判某一次运行")
    ap.add_argument("--judge-model", default="deepseek-v4-pro",
                    help="主判模型（默认 pro，与生成用的 flash 分开）")
    ap.add_argument("--cross-model", default="deepseek-flash",
                    help="对照判模型；给空字符串则跳过")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--only-gaps", action="store_true", dest="only_gaps",
                    help="只判 gaps ≥ 3 的答案（最可能失败的那批）")
    ap.add_argument("--match", default=None,
                    help="只判问题里含这个词的（测「该说不知道」那批用，例如 学考）")
    ap.add_argument("--save", action="store_true", help="写进 data/judge.jsonl")
    ap.add_argument("--examples", type=int, default=3, help="打印几个分歧样本")
    args = ap.parse_args(argv)

    if args.run:
        recs = [r for r in load_records(None, args.seed, False)
                if r.get("run_id") == args.run]
    else:
        recs = load_records(args.n, args.seed, args.only_gaps, args.match)
    if not recs:
        print("没有可判的答案 —— 先跑几次 dp ask")
        return 1

    print(f"判 {len(recs)} 条答案")
    print(f"主判 {args.judge_model}" + (f"  ·  对照 {args.cross_model}" if args.cross_model else ""))
    print("=" * 68)

    rows: list[dict] = []
    dist_primary: Counter[str] = Counter()
    dist_cross: Counter[str] = Counter()
    agree = 0
    disagreements: list[dict] = []
    out = (DATA / "judge.jsonl").open("a", encoding="utf-8") if args.save else None

    try:
        for n, rec in enumerate(recs, 1):
            q = rec.get("query") or ""
            run_id = rec.get("run_id") or ""
            try:
                primary = judge_one(q, rec, model=args.judge_model)
            except Exception as e:
                print(f"  [{n}/{len(recs)}] {run_id}  主判失败：{type(e).__name__}: {e}")
                continue
            cross = None
            if args.cross_model:
                try:
                    cross = judge_one(q, rec, model=args.cross_model)
                except Exception as e:
                    print(f"  [{n}/{len(recs)}] 对照判失败：{type(e).__name__}: {e}")

            dist_primary[primary["grade"]] += 1
            if cross:
                dist_cross[cross["grade"]] += 1
                if cross["grade"] == primary["grade"]:
                    agree += 1
                else:
                    disagreements.append({"run_id": run_id, "query": q,
                                          "a": primary, "b": cross})

            rows.append({"run_id": run_id, "query": q, "primary": primary, "cross": cross})
            n_c = len((rec.get("answer") or {}).get("claims") or [])
            n_g = len((rec.get("answer") or {}).get("gaps") or [])
            mark = "" if not cross or cross["grade"] == primary["grade"] else "  ≠"
            print(f"  [{n}/{len(recs)}] {primary['grade']:<5} 事实{n_c:>2} 未覆盖{n_g:>2}  "
                  f"{q[:44]}{mark}")
            print(f"        {primary['why']}")

            if out is not None:
                out.write(json.dumps({
                    "run_id": run_id, "query": q,
                    "judge_model": args.judge_model, "grade": primary["grade"],
                    "why": primary["why"],
                    "cross_model": args.cross_model or "",
                    "cross_grade": (cross or {}).get("grade", ""),
                }, ensure_ascii=False) + "\n")
    finally:
        if out is not None:
            out.close()

    total = sum(dist_primary.values())
    print("\n" + "=" * 68)
    print(f"{'档位':<10}{args.judge_model:>20}"
          + (f"{args.cross_model:>18}" if args.cross_model else ""))
    for g in GRADES + ("?",):
        if not dist_primary[g] and not dist_cross[g]:
            continue
        line = f"{g:<10}{dist_primary[g]:>14} ({dist_primary[g] / total:>4.0%})"
        if args.cross_model:
            cross_total = sum(dist_cross.values()) or 1
            line += f"{dist_cross[g]:>12} ({dist_cross[g] / cross_total:>4.0%})"
        print(line)

    if args.cross_model and total:
        print(f"\n两个判模型一致 {agree}/{total}（{agree / total:.0%}）")
        print("同族模型，绝对值不可信；一致率高说明这个判法稳定，")
        print("不一致的样本才是需要人看的地方。")

    if disagreements and args.examples:
        print(f"\n── 分歧样本（{len(disagreements)} 条，前 {args.examples}）")
        for d in disagreements[: args.examples]:
            print(f"  {d['run_id']}  {d['query'][:56]}")
            print(f"    {args.judge_model:<18} {d['a']['grade']:<5} {d['a']['why']}")
            print(f"    {args.cross_model:<18} {d['b']['grade']:<5} {d['b']['why']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
