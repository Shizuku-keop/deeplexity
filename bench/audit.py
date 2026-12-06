#!/usr/bin/env python3
"""零成本证据审计：不调模型，在历史 journal 上跑机械判据。

为什么需要它：`verify_claim` 的子串匹配在 190 次运行里通过率 100%。
一个永远 100% 的指标不是质量好，是它已经不携带信息了 —— 它只能证明
「这句话抄自原文」，证明不了「抄的这句回答了问题」。

这里补的四条判据全都不花一分钱、不联网：

  1. 数字一致性   claim.text 里的每个数字，都必须在 quote 里出现
  2. 专名一致性   claim.text 里的专名，必须在 quote 或同证据正文里出现
  3. 过度概括     len(text) / len(quote) > 3 且 quote 很短 → 是概括，不是引用
  4. 否定一致性   claim 带否定而 quote 不带 → 可能把「不会」写成了「会」

它们不是判「对不对」的，是判「这条 claim 到底是不是这句话的原意」。
违规率高不代表都是幻觉，代表这道闸没拦住的疑点有多少。

用法：
    python3 bench/audit.py                 # 全量
    python3 bench/audit.py --examples 3    # 每类给 3 个例子
    python3 bench/audit.py --json          # 机器可读
    python3 bench/audit.py --run 20261206-085812-9ad53d
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

sys.path.insert(0, str(ROOT))

# 审计只看 quote 与 text 的形状，所以复用校验层的归一口径，
# 避免出现「审计说不在、verify 说在」这种两套标准。
from kernel.gens import _norm_for_match  # noqa: E402

# 数字：不把标识符里的数字当数量。DeepSeek-V4 的 4、Python 3.14 的 3.14
# 都是名字的一部分，出现在 quote 里才该算数 —— 但它们通常不会逐字出现在
# 引用的那句原文里，误报会淹没真问题。
# 允许 1M / 3G / 5% 这类数量后缀，但 V4 这种「字母+数字」不算。
NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:[.,]\d+)*(?![A-Za-z0-9_])")
# 「不仅 / 不但」不是否定；「无限 / 非官方 / 非常」里的 无、非 也不是。
# 否定只看多字标记，宁可漏检，也不用一堆假阳性把这条指标做废。
NEG_ZH = ("不", "没", "未", "无法", "无需", "尚未", "从未", "并非", "排除", "拒绝")
NEG_EN = ("not", "never", "cannot", "without", "n't", "avoid", "refuse", "deny", "exclude")
NEG_EXCEPTION = re.compile(r"不仅|不但|不只|不外乎|不断|不同")
# 引用编号不是世界的事实。「资料 2 与资料 5 都称」里的 2、5 不该参与比对。
CITE_NOISE = re.compile(r"(?:资料|来源|证据|原文)\s*[\[【(]?\d+[\]】)]?|\[\d+\]")
# 「资料未说明 / 原文没有提到」是对证据覆盖范围的说明，不是对世界的否定判断。
# 不剔掉这些从句，否定一致性会把「资料未覆盖 X」判成「把不会写成了会」。
META_CLAUSE = re.compile(r"(?:资料|原文|文档|文中|来源)[^，。；,;]*")
ASCII_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[.+#_-][A-Za-z0-9]+)*")
# 中文机构名不做自动抽取：实测「[2-6]字 + 公司」会把「即日重任公司」这种
# 普通短语整段抓成专名，31 条里一半是它自己造的假阳性。宁可只查拉丁专名。


# 英文功能词不算专名。中文句子里嵌的英文术语几乎都是专名，所以只排这些。
_EN_STOP = {
    "the", "and", "for", "with", "that", "this", "these", "those", "from",
    "into", "about", "than", "then", "there", "their", "they", "have", "has",
    "had", "was", "were", "are", "is", "be", "been", "being", "will", "would",
    "can", "could", "should", "may", "might", "must", "not", "but", "also",
    "more", "most", "less", "least", "very", "only", "just", "such", "which",
    "what", "when", "where", "who", "how", "why", "all", "any", "some", "each",
    "other", "same", "new", "old", "use", "used", "using", "one", "two",
}


def norm_num(s: str) -> str:
    """数字归一：全角转半角、去千分位逗号、去前导零、去空白。"""
    s = unicodedata.normalize("NFKC", s or "")
    out = []
    for m in NUM_RE.finditer(s):
        tok = m.group(0).replace(",", "")
        if "." in tok:
            # 版本号保留原样；小数去掉尾随零（1.50 → 1.5）
            tok = tok.rstrip("0").rstrip(".") or "0"
        else:
            tok = tok.lstrip("0") or "0"
        out.append(tok)
    return "\x00".join(out)


def numbers(s: str, *, drop_cite_markers: bool = False) -> set[str]:
    if drop_cite_markers:
        s = CITE_NOISE.sub("", s or "")
    n = norm_num(s)
    return {x for x in n.split("\x00") if x}


def entities(text: str) -> set[str]:
    """专名候选：拉丁字母术语（含大写/数字/较长词）。"""
    out: set[str] = set()
    for tok in ASCII_TOKEN.findall(text):
        low = tok.lower()
        if low in _EN_STOP:
            continue
        if any(ch.isupper() for ch in tok) or any(ch.isdigit() for ch in tok) or len(tok) >= 5:
            out.add(low)
    return out


def has_neg(text: str) -> bool:
    low = NEG_EXCEPTION.sub("", (text or "").lower())
    if any(m in low for m in NEG_ZH):
        return True
    return any(m in low for m in NEG_EN)


def cjk_ratio(text: str) -> float:
    t = "".join(ch for ch in (text or "") if not ch.isspace())
    if not t:
        return 0.0
    return sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff") / len(t)


def audit_claim(claim: dict, body: str, query: str = "") -> dict[str, bool]:
    text = claim.get("text") or ""
    quote = claim.get("quote") or ""
    nq = _norm_for_match(quote)
    nb = _norm_for_match(body)
    nql, nbl = nq.lower(), nb.lower()
    # 问题里已经给了的数字（「Python 3.14 有什么变化」的 3.14）不算编造。
    q_nums = numbers(query, drop_cite_markers=True)

    bad_numbers = sorted(
        n for n in numbers(text, drop_cite_markers=True)
        if n not in nq and n not in q_nums
    )
    # 引文里没有、但同一条证据正文里有 —— 是引用片段太窄，不是编造。
    numbers_body_only = sorted(n for n in bad_numbers if n in nb)
    # 专名比较也要走同一套归一 + 忽略大小写：下划线、引号会被删掉，
    # 直接比字符串会把 auto_detect / DeepSeek-V4-Pro 全判成「不在证据里」。
    bad_entities = sorted(
        e for e in entities(text)
        if _norm_for_match(e).lower() not in nql and _norm_for_match(e).lower() not in nbl
    )
    ratio = len(text) / max(len(quote), 1)
    over = ratio > 3 and len(quote) < 120
    # 中文 claim 引外文原句时，否定无法逐字对照（「不会」vs「not」），
    # 这一类直接跳过 —— 否则每条翻译引用都会被记成否定不一致。
    same_language = cjk_ratio(text) <= 0.3 or cjk_ratio(quote) >= 0.05
    neg = same_language and has_neg(META_CLAUSE.sub("", text)) and not has_neg(quote)
    return {
        "number": bool(bad_numbers),
        "entity": bool(bad_entities),
        "over_summary": over,
        "negation": neg,
        "_bad_numbers": bad_numbers,
        "_bad_entities": bad_entities,
        "_numbers_body_only": numbers_body_only,
        "_ratio": round(ratio, 2),
    }


def load_claims(run_filter: str | None) -> tuple[list[dict], int]:
    rows: list[dict] = []
    runs = 0
    if not (DATA / "journal.jsonl").exists():
        return [], 0
    for line in (DATA / "journal.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if run_filter and rec.get("run_id") != run_filter:
            continue
        runs += 1
        ans = rec.get("answer") or {}
        for i, c in enumerate(ans.get("claims") or [], 1):
            rows.append({"run_id": rec.get("run_id"), "i": i, "query": rec.get("query"),
                         "claim": c})
    return rows, runs


class BodyCache:
    def __init__(self) -> None:
        self.cache: dict[str, str] = {}

    def get(self, evidence_id: str) -> str:
        if evidence_id not in self.cache:
            p = DATA / "evidence" / f"{evidence_id}.md"
            self.cache[evidence_id] = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
        return self.cache[evidence_id]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="零成本证据审计")
    ap.add_argument("--run", default=None, help="只审某一次运行")
    ap.add_argument("--examples", type=int, default=0, help="每类打印几个例子")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    rows, runs = load_claims(args.run)
    if not rows:
        print("没有可审计的 claim —— 先跑几次 dp ask")
        return 1

    bodies = BodyCache()
    counter: Counter[str] = Counter()
    examples: dict[str, list[dict]] = {"number": [], "entity": [], "over_summary": [], "negation": []}
    any_bad = 0
    numbers_body_only = 0   # 引文里没有、正文里也没有：这才是数字层面的硬伤

    for row in rows:
        c = row["claim"]
        body = "\n".join(bodies.get(eid) for eid in (c.get("evidence_ids") or []))
        r = audit_claim(c, body, row.get("query") or "")
        if r["number"] and not r["_numbers_body_only"]:
            numbers_body_only += 1
        hit = False
        for key in ("number", "entity", "over_summary", "negation"):
            if r[key]:
                counter[key] += 1
                hit = True
                if len(examples[key]) < 200:
                    examples[key].append({**row, **{k: v for k, v in r.items() if k.startswith("_")}})
        if hit:
            any_bad += 1

    total = len(rows)
    label = {
        "number": "数字不一致",
        "entity": "专名不在证据",
        "over_summary": "过度概括",
        "negation": "否定不一致",
    }

    if args.json:
        print(json.dumps({
            "runs": runs, "claims": total,
            "violations": {k: counter[k] for k in label},
            "any": any_bad,
        }, ensure_ascii=False, indent=1))
        return 0

    print(f"审计范围  {runs} 次运行 / {total} 条 claim（journal 里全部 verified=true）")
    print("=" * 68)
    print(f"{'检查项':<14}{'违规':>6}{'占比':>9}")
    for k, name in label.items():
        print(f"{name:<14}{counter[k]:>6}{counter[k] / total:>8.1%}")
    print("-" * 68)
    print(f"{'任一违规':<14}{any_bad:>6}{any_bad / total:>8.1%}")
    print(f"  其中「数字在引文和正文里都没有」：{numbers_body_only} 条 "
          f"（{numbers_body_only / total:.1%}）—— 这部分才是数字层面的硬伤，")
    print("  其余是引用片段太窄（正文里有）或数字本来就来自问题。")
    print()
    print("说明：这些是「疑点率」，不是幻觉率。数字/专名对不上说明这条 claim")
    print("      讲的内容超出了它自己引的那句原文；过度概括说明它是总结而非引用。")

    if args.examples:
        for k, name in label.items():
            ex = examples[k][: args.examples]
            if not ex:
                continue
            print(f"\n── {name}（{counter[k]} 条）")
            for e in ex:
                print(f"  {e['run_id']} #{e['i']}  {e['query'][:40]}")
                print(f"    text : {(e['claim'].get('text') or '')[:110]}")
                print(f"    quote: {(e['claim'].get('quote') or '')[:110]}")
                extra = ""
                if k == "number":
                    extra = "  缺 " + ", ".join(e["_bad_numbers"][:6])
                elif k == "entity":
                    extra = "  缺 " + ", ".join(e["_bad_entities"][:6])
                elif k == "over_summary":
                    extra = f"  text/quote = {e['_ratio']}"
                if extra:
                    print(f"    {extra.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
