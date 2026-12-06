"""信源独立性：回答「这句话有几个独立信源说过」。

为什么需要它：实测一次「Linux 6.12 有什么改动」的取材里，zdnet.fr 和
zdnet.com 是同一篇文章的法语版与英语版。它们在「有几个来源支持这句话」
这个问题上被算成了两次 —— 等于用翻译版伪造了一次共识。

tier（学术/一手/转载）回答的是「这家是谁」，靠域名白名单，永远拍脑袋。
independence 回答的是「这句话有几个人独立说过」，可数。
后者比前者有用得多。

做法不调模型：
  1. URL 归一化（去 www、去 tracking 参数、去页内锚点）
  2. 出版方归一化（zdnet.fr / zdnet.com → zdnet；api-docs.deepseek.com → deepseek）
  3. 标题 3-gram / 中文二元组 Jaccard > 0.6 判同文
  4. 同文 → 合成一个信源簇；每条断言按簇去重后数剩余簇数

局限（必须承认）：跨语言同文（法语版 vs 英语版）标题不同、正文是翻译，
纯词法判不出来。所以真正起作用的是第 2 条「按出版方去重」——
同一家媒体的两语种版本算一个信源，这是保守但正确的方向。
"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlparse

# 常见的 tracking / 分享参数，去掉它们同一篇文章才归到一起
_TRACKING = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "spm", "from", "share", "share_token", "ref", "referrer", "fbclid",
    "gclid", "igshid", "mc_cid", "mc_eid", "spss", "vd_source",
}

# 二级后缀：注册域名要往前多看一段
_MULTI_SUFFIX = {
    "co.uk", "org.uk", "ac.uk", "gov.uk",
    "com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn", "ac.cn",
    "com.au", "net.au", "org.au",
    "co.jp", "or.jp", "ne.jp",
    "com.hk", "com.tw", "com.sg", "com.br", "co.kr", "co.in", "co.nz",
}

_ASCII_WORD = re.compile(r"[a-z0-9][a-z0-9_.+-]{1,}")
_CN_RUN = re.compile(r"[\u4e00-\u9fff]+")
_PUNCT = re.compile(r"[\s\-_—–|:：,，.。!！?？'\"“”‘’()（）\[\]【】<>《》/\\]+")


def norm_url(url: str) -> str:
    """同页去重用的键。保留 path，丢掉锚点与 tracking 参数。"""
    p = urlparse((url or "").strip())
    host = (p.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = (p.path or "/").rstrip("/") or "/"
    qs = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
          if k.lower() not in _TRACKING]
    qs.sort()
    query = urlencode(qs)
    return f"{host}{path}" + (f"?{query}" if query else "")


def publisher(url: str) -> str:
    """出版方：按注册域名的名字部分归一。

    zdnet.fr 与 zdnet.com 都归到 zdnet —— 同一家媒体的两语种版本不算
    两个独立信源。tsinghua.edu.cn 与 soft.cs.tsinghua.edu.cn 都归到 tsinghua。
    """
    host = (urlparse((url or "").strip()).netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if not host:
        return ""
    if host.replace(".", "").isdigit():   # 裸 IP
        return host
    labels = host.split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in _MULTI_SUFFIX:
        return labels[-3]
    return labels[-2] if len(labels) >= 2 else labels[0]


def _title_signature(title: str) -> set[str]:
    """标题指纹：英文按词，中文按二元组。

    先砍掉站点后缀（「Linux 6.12 ... - ZDNET - Linux 6.12 ...」里重复的那段），
    否则同一站点的标题会互相变像。
    """
    t = (title or "").lower()
    t = t.split(" - ")[0].split(" | ")[0].split("_")[0]
    t = _PUNCT.sub(" ", t)
    out: set[str] = set(_ASCII_WORD.findall(t))
    for run in _CN_RUN.findall(t):
        if len(run) == 1:
            out.add(run)
        else:
            out.update(run[i:i + 2] for i in range(len(run) - 1))
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def same_story(a, b) -> bool:
    """a、b 是 Evidence 或带 url/title 的对象。"""
    if norm_url(getattr(a, "url", "")) == norm_url(getattr(b, "url", "")):
        return True
    return _jaccard(_title_signature(getattr(a, "title", "")),
                    _title_signature(getattr(b, "title", ""))) >= 0.6


def story_clusters(items: list) -> list[list[int]]:
    """把同文归簇，返回每簇的下标列表。并查集，O(n²) 但 n 只有 6。"""
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if same_story(items[i], items[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def source_summary(evidences: list) -> dict:
    """给渲染层用的一句话体检：几篇、几个独立信源、几篇同文。"""
    pubs = {publisher(getattr(e, "url", "")) for e in evidences}
    pubs.discard("")
    stories = story_clusters(evidences)
    return {
        "n": len(evidences),
        "n_publishers": len(pubs),
        "n_stories": len(stories),
        "same_story_folded": len(evidences) - len(stories),
        "truncated": sum(1 for e in evidences if getattr(e, "truncated", False)),
    }


def claim_independent_count(evidence_ids: list[str], evidences: list) -> int:
    """一条断言有几个独立出版方支持。按出版方去重，不是按域名。"""
    by_id = {getattr(e, "evidence_id", ""): e for e in evidences}
    pubs: set[str] = set()
    for eid in evidence_ids:
        ev = by_id.get(eid)
        if ev is None:
            pubs.add(f"unknown:{eid[:8]}")
            continue
        pubs.add(publisher(getattr(ev, "url", "")))
    pubs.discard("")
    return len(pubs)


if __name__ == "__main__":
    # 自检：把那次 zdnet 的法语版/英语版当作回归样本
    from types import SimpleNamespace

    def ev(u, t):
        return SimpleNamespace(url=u, title=t, evidence_id=u)

    pair = [
        ev("https://www.zdnet.fr/actualites/linux-6-12-devient-le-nouveau-noyau-lts-402672.htm#1",
           "Linux 6.12 devient le nouveau noyau LTS, et voici les nouveautés - ZDNET"),
        ev("https://www.zdnet.com/article/the-next-lts-linux-kernel-is-no-surprise/",
           "The next LTS Linux kernel is no surprise but it is packed with goodies"),
        ev("https://www.collabora.com/news-and-kernel-612.html", "Kernel 6.12: Small but mighty"),
        ev("https://soft.cs.tsinghua.edu.cn/~chen/ucore.pdf", "ucore 实验讲义"),
    ]
    s = source_summary(pair)
    assert s["n_publishers"] == 3, s
    assert claim_independent_count([pair[0].evidence_id, pair[1].evidence_id], pair) == 1
    assert publisher("https://api-docs.deepseek.com/zh-cn/quick_start/pricing/") == "deepseek"
    assert publisher("https://news.sina.com.cn/a.html") == "sina"
    assert norm_url("https://x.com/a/?utm_source=t#sec") == "x.com/a"
    print("independence self-check ok:", s)
