"""检索层：多路召回 + 自算共识分。

为什么自己算分：
  实测 420 条结果，authority 恒为 3/4（常量不是信号），rerank_score 尾部是
  等差补位（20 条只有 13 个唯一值）。这两个官方信号都不能当排序依据。

取而代之的是共识：一个 URL 被几条不同的检索路径同时召回，比它在任何单一路径
里排第几都更可信。
"""

from __future__ import annotations

import statistics
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Iterable
from urllib.parse import urlparse

import requests

from .config import BASE_URL, resolve_api_key
from .models import Candidate

SEARCH_EPOCH = datetime.now(timezone.utc)  # 仅用于「新鲜度」相对计算

# 一手源白名单。指望引擎自己认得一手源不现实；写死一份域名清单比任何加权都直接，
# 而且它长在代码里，可见、可改、可争论。
PRIMARY_DOMAINS = {
    "github.com",
    "gitlab.com",
    "python.org",
    "kernel.org",
    "rust-lang.org",
    "go.dev",
    "nodejs.org",
    "developer.mozilla.org",
    "w3.org",
    "ietf.org",
    "arxiv.org",
    "huggingface.co",
    "pytorch.org",
    "tensorflow.org",
    "openai.com",
    "deepseek.com",
    "api-docs.deepseek.com",
    "platform.openai.com",
    "docs.anthropic.com",
    "anthropic.com",
    "postgresql.org",
    "sqlite.org",
    "redis.io",
    "docker.com",
    "kubernetes.io",
}

# 聚合/转载站：不是不能用，但同样条件下让位给一手源
# 非文档类目标：翻译模板、补丁、锁文件。实测搜 whatsnew 会命中 python-docs-ko 的
# .po 翻译文件，正文全是标记残留，对阅读毫无价值。
JUNK_SUFFIXES = (
    ".po", ".pot", ".diff", ".patch", ".lock", ".csv", ".tsv",
    ".map", ".min.js", ".pyc", ".whl", ".tar.gz", ".zip",
)

AGGREGATOR_HINTS = (
    "perplexity.ai/page/",
    "csdn.net",
    "jianshu.com",
    "cnblogs.com/",
    "zhihu.com/question",
    "51cto.com",
    "juejin.cn",
)


def is_primary_source(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    if host.endswith(".edu") or host.endswith(".gov") or host.endswith(".edu.cn"):
        return True
    if host in PRIMARY_DOMAINS:
        return True
    # docs.python.org / docs.rs / api-docs.xxx 这类
    if host.startswith("docs.") or host.startswith("api-docs.") or host.startswith("developer."):
        return True
    return False


def is_aggregator(url: str) -> bool:
    u = url.lower()
    return any(h in u for h in AGGREGATOR_HINTS)


def is_junk_target(url: str) -> bool:
    path = urlparse(url).path.lower()
    return any(path.endswith(sfx) for sfx in JUNK_SUFFIXES)


# 中文用户读不了、也不该占名额的文字系统。
# 实测踩到：搜 MiniMax M4 时，一个保加利亚语页面
# （"Мощният изкуствен интелект …"）分数 6.80，跟中文页面并列，
# 被多样性选取拉进来，占了 1/6 的取材名额。
# 纯分数的排序看不见「语种可达性」这件事——它得单独判。
_UNREADABLE_RANGES = (
    (0x0400, 0x04FF),  # 西里尔（俄语/保加利亚/乌克兰）
    (0x0370, 0x03FF),  # 希腊
    (0x0600, 0x06FF),  # 阿拉伯
    (0x0590, 0x05FF),  # 希伯来
    (0x0E00, 0x0E7F),  # 泰
    (0xAC00, 0xD7AF),  # 韩文音节
    (0x1100, 0x11FF),  # 韩文字母
)

_CJK = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF))


def _has_cjk(s: str) -> bool:
    return any(a <= ord(ch) <= b for ch in s for a, b in _CJK)


def unreadable_for_cjk(s: str) -> bool:
    """文本里有明显的中文用户读不了的文字，且没有中文。

    只要出现一个中文，就认为作者照顾了中文读者，不罚。
    纯拉丁字母（英文/德文/法文）不罚——技术内容多为英文一手源，
    中文用户读得懂，而且罚掉它们会把官方仓库一起罚掉。
    """
    if not s:
        return False
    if _has_cjk(s):
        return False
    hits = sum(
        1
        for ch in s
        if any(a <= ord(ch) <= b for a, b in _UNREADABLE_RANGES)
    )
    # 少量字符可能是品牌名/符号，达到一定密度才算真的整页是那个语种
    return hits >= 8


def recency_bonus(date: str | None) -> float:
    """0..1。null 记 0——date 实测每 20 条有 0–9 条为空，不能当硬过滤用。"""
    if not date:
        return 0.0
    try:
        dt = datetime.fromisoformat(date.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    days = (SEARCH_EPOCH - dt).total_seconds() / 86400
    if days < 0:
        return 1.0
    if days <= 30:
        return 1.0
    if days <= 180:
        return 0.6
    if days <= 365:
        return 0.3
    return 0.1


def api_search(
    query: str,
    *,
    count: int = 20,
    ori_question: str | None = None,
    timeout: float = 30.0,
    session: requests.Session | None = None,
) -> list[Candidate]:
    """单路检索。返回的 Candidate.raw 是原始 JSON，一个字段都不改。"""
    key = resolve_api_key()
    payload: dict[str, Any] = {
        "query": query[:128],
        "count": min(max(int(count), 1), 50),
        "need_content": False,
    }
    if ori_question:
        payload["ori_question"] = ori_question[:128]

    http = session or requests
    resp = http.post(
        f"{BASE_URL}/v1/tools/search",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    results = resp.json().get("results") or []

    out: list[Candidate] = []
    for i, item in enumerate(results):
        out.append(
            Candidate(
                url=item.get("url") or "",
                title=item.get("title") or "",
                snippet=item.get("snippet") or "",
                rank=i,
                date=item.get("date"),
                raw=item,  # 原样保留
                path=query,
            )
        )
    return out


def build_paths(query: str, *, rewritten: str | None = None, time_intent: bool = False,
                code_intent: bool = False) -> list[str]:
    """构造多路检索式。每一路都是一个独立的召回通道。"""
    paths = [query[:128]]
    if rewritten and rewritten[:128] != query[:128]:
        paths.append(rewritten[:128])
    if code_intent:
        paths.append(f"{query[:96]} site:github.com OR site:docs.python.org OR site:developer.mozilla.org")
    if time_intent:
        year = datetime.now().year
        paths.append(f"{query[:110]} after:{year - 1}")
    return paths


def recall(paths: Iterable[str], *, count: int = 20, workers: int = 4,
           session: requests.Session | None = None) -> tuple[list[Candidate], list[dict]]:
    """并发多路召回，返回 (合并后的候选, 每路诊断信息)。"""
    paths = list(dict.fromkeys(p for p in paths if p.strip()))
    merged: list[Candidate] = []
    diag: list[dict] = []

    def run(p: str) -> tuple[str, list[Candidate], str | None]:
        try:
            return p, api_search(p, count=count, session=session), None
        except Exception as e:  # 单路失败不拖垮整体
            return p, [], f"{type(e).__name__}: {e}"[:200]

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(paths)))) as ex:
        for p, cands, err in ex.map(run, paths):
            diag.append({"path": p, "n": len(cands), "error": err})
            merged.extend(cands)
    return merged, diag


def merge_and_score(candidates: list[Candidate], *, per_site_cap: int = 2) -> list[Candidate]:
    """按 URL 合并、算共识分、同域限流。

    score = 3.0 * hits           被几路召回（主导项）
          + 1.5 * is_primary     一手源白名单
          + 0.8 * recency        软性，null 记 0
          - 1.0 * is_aggregator  聚合站点位
          - 2.5 * is_junk        翻译模板/补丁/锁文件
          - 3.0 * unreadable     中文用户读不了的文字系统
          - 2.0 * site_overflow  同域超 per_site_cap 条后惩罚
    """
    by_url: dict[str, Candidate] = {}
    for c in candidates:
        if not c.url:
            continue
        key = c.url.split("#", 1)[0]  # 页内锚点会重复出现，按页去重
        if key in by_url:
            prev = by_url[key]
            if c.path and c.path not in prev.paths_hit:
                prev.paths_hit.append(c.path)
            # 保留更短更干净的标题
            if c.title and (not prev.title or len(c.title) < len(prev.title)):
                prev.title = c.title
        else:
            c.paths_hit = [c.path] if c.path else []
            by_url[key] = c

    merged = list(by_url.values())
    for c in merged:
        c.score = (
            3.0 * len(c.paths_hit)
            + (1.5 if is_primary_source(c.url) else 0.0)
            + 0.8 * recency_bonus(c.date)
            - (1.0 if is_aggregator(c.url) else 0.0)
            - (2.5 if is_junk_target(c.url) else 0.0)
            - (3.0 if unreadable_for_cjk(f"{c.title} {c.snippet}") else 0.0)
        )

    # 同域限流：先按基础分排，落在同域第 3 条之后的扣分
    merged.sort(key=lambda x: (-x.score, x.rank))
    seen: dict[str, int] = {}
    for c in merged:
        n = seen.get(c.site, 0)
        seen[c.site] = n + 1
        if n >= per_site_cap:
            c.score -= 2.0

    merged.sort(key=lambda x: (-x.score, -len(x.paths_hit), x.rank))
    return merged


def pick_diverse(
    ranked: list[Candidate], n: int, *, per_site: int = 2
) -> list[Candidate]:
    """按来源多样性取前 n 篇。

    为什么不直接取前 n 名：共识分高的一批常常来自同一个域名（搜 btrfs 时
    github + 几个转载站能占满名额）。而生成层要的是**覆盖不同说法**——
    同域 5 篇讲同一件事，不如 5 个域名各讲一面。

    做法是轮转：先每个域名取 1 篇，还不够就取第 2 轮，最多 per_site 轮。
    轮内按原排名先后。这样既尊重了共识分，又不让单一来源吃满预算。
    """
    if n <= 0:
        return []

    def readable(c: Candidate) -> bool:
        return not unreadable_for_cjk(f"{c.title} {c.snippet}")

    buckets: dict[str, list[Candidate]] = {}
    order: list[str] = []          # 首次出现的顺序，保证结果稳定
    for c in ranked:
        s = c.site
        if s not in buckets:
            buckets[s] = []
            order.append(s)
        buckets[s].append(c)

    # 备用池：语种不可读的。只有在读得懂的不够填满名额时才动用，
    # 因为「有材料但看不懂」好过「一个都没有」。
    fallback = [c for c in ranked if not readable(c)]

    picked: list[Candidate] = []
    for round_no in range(per_site):
        for s in order:
            if round_no < len(buckets[s]):
                c = buckets[s][round_no]
                if not readable(c):
                    continue  # 语种不可读的不占正常名额
                picked.append(c)
                if len(picked) >= n:
                    return picked

    # 仍未取满 → 放宽域名限制，按原排名补读得懂的
    taken = {id(c) for c in picked}
    for c in ranked:
        if id(c) in taken or not readable(c):
            continue
        picked.append(c)
        if len(picked) >= n:
            return picked

    # 实在不够 → 才动用不可读的
    for c in fallback:
        if id(c) in taken:
            continue
        picked.append(c)
        if len(picked) >= n:
            break
    return picked


def summarize_scores(cands: list[Candidate]) -> dict[str, Any]:
    if not cands:
        return {"n": 0}
    scores = [c.score for c in cands]
    return {
        "n": len(cands),
        "max": round(max(scores), 2),
        "median": round(statistics.median(scores), 2),
        "hits_gt1": sum(1 for c in cands if len(c.paths_hit) > 1),
        "primary": sum(1 for c in cands if is_primary_source(c.url)),
        "sites": len({c.site for c in cands}),
    }
