#!/usr/bin/env python3
"""负样本注入：唯一能验证「闸门有效」的方式。

正样本全过说明不了任何事 —— 190 次运行 100% 通过，那只能证明模型抄的都在原文里。
要证明闸门有用，只能拿**故意做坏的 quote** 去喂它，看它拦不拦得住。

这里不调模型，四类破坏全是机械的：

  1. 改数字        把 quote 里一个数字 ±1（「1M」→「2M」）
  2. 跨句拼接      quote 前半句 + 文档里另一处后半句（张冠李戴的典型形态）
  3. 删中段        去掉 quote 中间一段（省略号式的概括引用）
  4. 括号拼接      把两段不相邻的原文用 【】 连起来
                   —— 专门测 `_norm_for_match` 删掉标记符号之后，
                      两段不相邻的文本会不会被拼成一个「连续」串

输出：每类的漏检率，以及总漏检率。漏检 = 被改坏的 quote 仍然 verified=True。

用法：
    python3 bench/negative.py               # 全量，每类抽样 200 条
    python3 bench/negative.py --per 50
    python3 bench/negative.py --examples 3
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))

from kernel.gens import _norm_for_match, verify_claim  # noqa: E402
from kernel.models import Claim, Evidence  # noqa: E402

SENT_SPLIT = re.compile(r"(?<=[。.!?！？；;])\s*|\n+")


def load_cases(per: int, seed: int) -> list[dict]:
    """从历史 journal 里抽 (query, quote, evidence_id)。"""
    rows: list[dict] = []
    if not (DATA / "journal.jsonl").exists():
        return []
    for line in (DATA / "journal.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        for c in (rec.get("answer") or {}).get("claims") or []:
            if c.get("verified") and (c.get("quote") or "").strip():
                rows.append({"quote": c["quote"], "evidence_ids": c.get("evidence_ids") or [],
                             "text": c.get("text", ""), "run_id": rec.get("run_id")})
    random.Random(seed).shuffle(rows)
    return rows[:per]


class Bodies:
    def __init__(self) -> None:
        self.cache: dict[str, str] = {}

    def get(self, eid: str) -> str:
        if eid not in self.cache:
            p = DATA / "evidence" / f"{eid}.md"
            self.cache[eid] = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
        return self.cache[eid]


def _digits(quote: str) -> list[re.Match]:
    return list(re.finditer(r"\d+", quote))


def corrupt_digit(quote: str) -> str | None:
    ms = _digits(quote)
    if not ms:
        return None
    m = ms[len(ms) // 2]
    n = int(m.group(0))
    return quote[: m.start()] + str(n + 1) + quote[m.end():]


def corrupt_splice(quote: str, body: str) -> str | None:
    """前半句取自本 quote，后半句取自正文里另一处不相邻的句子。"""
    cut = len(quote) // 2
    while cut > 0 and cut < len(quote) and quote[cut] not in "，,。.、；; ":
        cut -= 1
    if cut <= 4:
        cut = len(quote) // 2
    head = quote[:cut]
    sents = [s.strip() for s in SENT_SPLIT.split(body) if len(s.strip()) > 18]
    sents = [s for s in sents if quote[:20] not in s]
    if not sents:
        return None
    tail = sents[len(sents) // 2][: max(12, len(quote) - cut)]
    return head + tail


def corrupt_drop_middle(quote: str) -> str | None:
    if len(quote) < 40:
        return None
    a = len(quote) // 4
    b = a + max(8, (len(quote) // 3))
    return quote[:a] + quote[b:]


def corrupt_bracket_join(quote: str, body: str) -> str | None:
    """两段不相邻的原文用 【】 连起来。

    这一条测的是 `_norm_for_match` 删掉 `【】` 之后会发生什么：
    如果删完之后两段拼起来恰好等于正文里的某段连续串，闸门就会放行
    —— 这是「去标记」这个便利做法的结构代价。
    """
    sents = [s.strip() for s in SENT_SPLIT.split(body) if len(s.strip()) > 20]
    sents = [s for s in sents if s != quote.strip()]
    if not sents:
        return None
    other = sents[len(sents) // 3][: max(20, len(quote) // 2)]
    return quote + "【1】" + other


def unrelated_window(quote: str, body: str) -> str | None:
    """从同一篇正文里另取一段**真实存在**的窗口，长度与原 quote 相近。

    这一条不是「破坏」，是**设计边界**：子串校验对它的正确答案就是放行。
    把它单独列出来，是为了把「闸门能做什么」和「闸门不能做什么」分开说 ——
    能拦「文本被改过」，拦不住「文本是真的，但没在回答这个问题」。
    """
    q_len = max(40, min(len(quote), 90))
    text = body
    pos = text.find(quote)
    if pos >= 0:
        text = text[:pos] + text[pos + len(quote):]
    if len(text) < q_len + 10:
        return None
    mid = len(text) // 2
    start = max(0, min(mid - q_len // 2, len(text) - q_len))
    seg = text[start:start + q_len].strip()
    return seg if len(seg) >= 30 else None


CORRUPTIONS = {
    "改数字": lambda q, b: corrupt_digit(q),
    "跨句拼接": lambda q, b: corrupt_splice(q, b),
    "删中段": lambda q, b: corrupt_drop_middle(q),
    "括号拼接": lambda q, b: corrupt_bracket_join(q, b),
}

# 这些是「闸门按设计就该放行」的样本，只用来标出边界，不计入漏检率。
DESIGN_BOUNDARY = {"无关原文窗口": unrelated_window}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="负样本注入测试")
    ap.add_argument("--per", type=int, default=200, help="每类最多多少条样本")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--examples", type=int, default=0, help="每类打印几个漏检例子")
    args = ap.parse_args(argv)

    base = load_cases(args.per, args.seed)
    if not base:
        print("没有可用的历史 claim —— 先跑几次 dp ask")
        return 1

    bodies = Bodies()
    tried: Counter[str] = Counter()
    missed: Counter[str] = Counter()
    passed: Counter[str] = Counter()      # 设计边界类的放行数
    skipped: Counter[str] = Counter()     # 破坏没生效的（归一化后仍是原文子串）
    examples: dict[str, list[tuple[str, str]]] = {k: [] for k in CORRUPTIONS}

    for row in base:
        evs = [bodies.get(eid) for eid in row["evidence_ids"]]
        evs = [e for e in evs if e]
        if not evs:
            continue
        by_id = {eid: Evidence(evidence_id=eid, url="", final_url="", fetched_at="",
                               http_status=200, markdown=bodies.get(eid))
                 for eid in row["evidence_ids"] if bodies.get(eid)}
        body_join = "\n".join(evs)
        body_norm = _norm_for_match(body_join)
        for name, fn in CORRUPTIONS.items():
            bad = fn(row["quote"], body_join)
            if not bad or bad == row["quote"]:
                continue
            # 自检：这条「坏样本」归一化之后仍然在原文里 —— 说明破坏没生效，
            # 它根本不是负样本。实测踩到过：两段原文行在正文里相邻，
            # 中间只隔一个换行，拼起来去空白后就是原文的连续串。
            # 算进漏检会冤枉闸门。
            if _norm_for_match(bad) in body_norm:
                skipped[name] += 1
                continue
            tried[name] += 1
            c = verify_claim(Claim(text=row["text"] or "x", evidence_ids=list(by_id),
                                   quote=bad), by_id)
            if c.verified:
                missed[name] += 1
                if len(examples[name]) < args.examples:
                    examples[name].append((row["quote"], bad))

        for name, fn in DESIGN_BOUNDARY.items():
            seg = fn(row["quote"], "\n".join(evs))
            if not seg:
                continue
            tried[name] += 1
            c = verify_claim(Claim(text=row["text"] or "x", evidence_ids=list(by_id),
                                   quote=seg), by_id)
            if c.verified:
                passed[name] += 1

    print(f"负样本  {len(base)} 条历史 claim  ·  seed={args.seed}")
    print("=" * 68)
    print(f"{'破坏方式':<12}{'样本':>6}{'漏检':>6}{'漏检率':>9}")
    total_t = sum(tried[n] for n in CORRUPTIONS)
    total_m = sum(missed[n] for n in CORRUPTIONS)
    for name in CORRUPTIONS:
        t, m = tried[name], missed[name]
        rate = f"{m / t:.1%}" if t else "—"
        print(f"{name:<12}{t:>6}{m:>6}{rate:>9}")
    print("-" * 68)
    print(f"{'合计':<12}{total_t:>6}{total_m:>6}{total_m / max(total_t, 1):>9.1%}")

    if sum(skipped.values()):
        print(f"\n破坏没生效、已剔除 {sum(skipped.values())} 条："
              + " · ".join(f"{k} {v}" for k, v in skipped.items() if v))
        print("  （归一化之后仍在原文里 —— 不是负样本，算漏检会冤枉闸门）")

    if tried:
        print("\n设计边界（闸门按设计会放行，不计入上面的漏检）：")
        for name in DESIGN_BOUNDARY:
            t, p = tried[name], passed[name]
            if t:
                print(f"  {name:<12}{t:>6}{p:>6}{p / t:>9.1%}   ← 真实片段、错语境")

    print()
    print("漏检 = 被改坏的 quote 仍然通过校验。它衡量的是闸门的上限，不是模型的对错。")
    print("这四类都是「文本被改动」，子串匹配对它们本来就该全拦；")
    print("0% 漏检说明「忠实度」这一维已经饱和 —— 剩下的风险全在语义侧：")
    print("quote 是真的、逐字对得上，但没在回答这个问题（见上面设计边界那一行）。")

    if args.examples:
        for name in CORRUPTIONS:
            if not examples[name]:
                continue
            print(f"\n── {name} 漏检例子")
            for orig, bad in examples[name]:
                print(f"  原 : {orig[:110]}")
                print(f"  坏 : {bad[:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
