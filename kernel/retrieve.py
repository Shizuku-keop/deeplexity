"""检索层：多路召回 + 自算共识分。

为什么自己算分：
  实测 420 条结果，authority 恒为 3/4（常量不是信号），rerank_score 尾部是
  等差补位（20 条只有 13 个唯一值）。这两个官方信号都不能当排序依据。

取而代之的是共识：一个 URL 被几条不同的检索路径同时召回，比它在任何单一路径
里排第几都更可信。
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Iterable
from urllib.parse import parse_qsl, urlparse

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

# ═══ 来源层级 ═══
# 为什么要有这个：实测中文 query 跑出来的 100 篇证据里，
# arxiv / nature / reuters / bloomberg / wikipedia 出现次数是 0，
# 而 163、新浪、百家号这类转载占了近一半。
# 根因不是引擎不给，是（a）没问过国际源（b）分数里"被几路召回"占主导，
# 而中文有两条中文路径、英文只有一条，中文必然 hits 更高。
# 路径数的语言不平衡被直接翻译成了分数优劣——这是设计缺陷。
# 所以来源层级要当一等公民：它决定信息池的构成，不由路径计数决定。
ACADEMIC_DOMAINS = {
    "arxiv.org", "nature.com", "science.org", "cell.com", "biorxiv.org",
    "medrxiv.org", "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov",
    "ieee.org", "acm.org", "springer.com", "sciencedirect.com",
    "plos.org", "pnas.org", "ssrn.com", "jstor.org", "semanticscholar.org",
}
WIRE_DOMAINS = {
    "reuters.com", "apnews.com", "bloomberg.com", "ft.com", "economist.com",
    "wsj.com", "nytimes.com", "bbc.com", "bbc.co.uk", "theguardian.com",
    "arstechnica.com", "theverge.com", "techcrunch.com", "wired.com",
    "technologyreview.com", "sciencemag.org", "newscientist.com",
}
ENCYCLOPEDIA_DOMAINS = {"wikipedia.org", "britannica.com"}

# 教育考试院 / 官方命题机构。这类源在「考试预测」问题上就是一手源，
# 但它们既不是 academic 也不是 wire，之前完全没被覆盖——
# 结果搜「浙江政治学考」回来的全是试卷下载站。
EXAM_AUTHORITY_DOMAINS = {
    "zjzs.net",          # 浙江省教育考试院
    "neea.edu.cn",       # 教育部考试中心
    "bjeea.cn", "shmeea.edu.cn", "jseea.cn", "sdzk.cn",
    "hebeea.edu.cn", "eeagd.edu.cn", "hbea.edu.cn",
}

# 转载/自媒体/内容农场。不是「不能引用」，是「同样的内容优先找原发」。
REPUBLISHER_HINTS = (
    "baijiahao.baidu.com", "toutiao.com", "sohu.com", "163.com/dy",
    "news.qq.com", "new.qq.com", "k.sina.com.cn", "finance.sina.cn",
    "cctv.com/gate", "peopleapp.com", "ihangzhou", "chongdiantou",
    "zhihu.com", "csdn.net", "jianshu.com", "juejin.cn", "51cto.com",
    "cnblogs.com", "baike.baidu.com", "douban.com",
    # 教辅/试卷下载站：原文多为二手转录，且常有付费墙与拼接。
    "book118.com", "renrendoc.com", "21cnjy.com", "zxxk.com",
    "xiangpi.com", "zujuan.xkw.com", "yuanstudy.com", "51test.net",
    "doc88.com", "docin.com", "mip.book118.com",
)

# 层级 → 加分。正数代表「更该进信息池」，负数代表「同样条件下让位」。
TIER_BONUS = {
    "academic": 3.5,
    "wire": 3.0,
    "encyclopedia": 2.0,
    "primary": 2.0,
    "official": 2.0,
    "republisher": -2.0,
    "normal": 0.0,
}


def source_tier(url: str) -> str:
    """给 URL 定层级。只做域名判断，不看内容——内容质量是另一件事。"""
    host = urlparse(url).netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    u = url.lower()

    for d in ACADEMIC_DOMAINS:
        if host == d or host.endswith("." + d):
            return "academic"
    for d in WIRE_DOMAINS:
        if host == d or host.endswith("." + d):
            return "wire"
    for d in ENCYCLOPEDIA_DOMAINS:
        if host == d or host.endswith("." + d):
            return "encyclopedia"
    for d in EXAM_AUTHORITY_DOMAINS:
        if host == d or host.endswith("." + d):
            return "official"
    # 注意：.gov.cn 不以 .gov 结尾，.edu.cn 也不以 .edu 结尾。
    # 之前只写了 .gov / .edu / .edu.cn，等于把所有中国政府站都漏掉了。
    if (host.endswith(".gov") or host.endswith(".gov.cn")
            or host.endswith(".edu") or host.endswith(".edu.cn")
            or host.endswith(".ac.cn")):
        return "official"
    if any(h in u for h in REPUBLISHER_HINTS):
        return "republisher"
    if is_primary_source(url):
        return "primary"
    return "normal"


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


# 站点内部搜索页：正文是一串「搜索结果」，不是一篇文章。
# 实测搜「DeepSeek V4 参数量」时，yidaiyilu.gov.cn/newSearch/... 排到第一 ——
# 因为那一页塞满了各家模型的参数，相关性天然高，但它没有作者、没有上下文、
# 随时会变。这种页面当证据，等于把搜索引擎的中间产物当一手源。
_SEARCH_PAGE = re.compile(r"/(?:newsearch|search|query|so|sosearch)(?:[/?#._-]|$)", re.I)
_SEARCH_KEYS = {"q", "wd", "kw", "keyword", "keywords", "query", "search", "select"}


def is_junk_target(url: str) -> bool:
    p = urlparse(url)
    path = p.path.lower()
    if any(path.endswith(sfx) for sfx in JUNK_SUFFIXES):
        return True
    if _SEARCH_PAGE.search(path or "/"):
        return True
    keys = {k.lower() for k, _ in parse_qsl(p.query, keep_blank_values=True)}
    return bool(keys & _SEARCH_KEYS)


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


def lang_of(title: str, snippet: str = "") -> str:
    """粗标语种，给渲染层用。不追求准确，只求让人知道「这段不是中文」。"""
    t = f"{title} {snippet}"
    if _has_cjk(t):
        return "zh"
    if unreadable_for_cjk(t):
        return "other"
    return "en"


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


# 考试类问题的词面特征。命中才去搜教育考试院。
# 宁可漏（多走一路通用权威域也能捞到），不要乱（问什么都去搜考试院）。
_EXAM_TERMS = (
    "学考", "选考", "高考", "中考", "会考", "真题", "命题", "考纲",
    "分数线", "志愿", "招生", "考试院", "学业水平", "试卷", "模拟卷",
    "考什么", "考点", "复习", "备考", "答题",
)


def _has_exam_terms(text: str) -> bool:
    return any(t in text for t in _EXAM_TERMS)


def build_paths(query: str, *, rewritten: str | None = None, english: str | None = None,
                time_intent: bool = False, code_intent: bool = False,
                exam_intent: bool = False) -> list[str]:
    """构造多路检索式。每一路都是一个独立的召回通道。

    两条「跨语言 / 跨圈层」的路是这一版新加的，原因很直接：
    只发中文 query，回来的就全是中文转载站 —— 实测 100 篇证据里
    arxiv / nature / reuters / bloomberg / wikipedia 出现次数是 0。
    不是引擎不给，是没问过它。
    """
    paths = [query[:128]]
    if rewritten and rewritten[:128] != query[:128]:
        paths.append(rewritten[:128])

    # 英文路：让检索打到国际一手源。这是最有效的一条 ——
    # 同一个事实，英文世界的一手报道通常比译文更早、更完整。
    if english and english[:128] != query[:128]:
        paths.append(english[:128])

    # 权威域定向路：不靠引擎自己认出「这是一手源」，直接点名要。
    #
    # 两个实测出来的坑，都记在这里：
    # 1) 只写 arxiv/nature/reuters 是技术圈视角。搜「浙江政治学考」时
    #    63 条候选里一个考试院都没有，全是试卷下载站。
    # 2) 更隐蔽的：中文问题配英文 query 去搜中文官方站，等于白搜。
    #    实测「浙江 思想政治 学考 哲学主观题 历年考点 site:zjzs.net」
    #    能直接命中浙江省教育考试院 2022 年命题思路与试题评析；
    #    换成英文 query + 同样的 site 限定就什么都拿不到。
    # 所以：中文路配中文权威域，英文路配国际权威域，两条分开走。
    zh_base = rewritten if (rewritten and len(rewritten) > 6) else query

    # 通用权威域路：不是「任何中文问题都加」，而是「有实义内容才加」。
    #
    # 实测踩到的第二次：把 zjzs 拿掉之后，`site:gov.cn OR site:edu.cn`
    # 仍然无条件挂在所有查询上。问「你是谁」时它捞回同济图书馆、
    # 南昌大学新闻、潍坊文联——6 篇取材里 5 篇只来自这一条路，全是噪声。
    #
    # 判据用「实义 token 数」：去掉虚词后还剩几个内容词。
    #   「你是谁」      → {你是, 是谁} = 2  → 不加，网上没有答案
    #   「Python 的 GIL 是什么」→ 3 个     → 加
    # 这条路的价值是「找比自媒体更可信的材料」，没内容可查时它只能捞噪声。
    if len(content_tokens(zh_base)) >= 3:
        paths.append(f"{zh_base[:84]} site:gov.cn OR site:edu.cn")

    # 考试/教育专项：只在问题真的涉及考试时才走。
    # 判据用词面，够用且可解释；判错顶多少一路召回，不会污染结果。
    if exam_intent or _has_exam_terms(query):
        paths.append(
            f"{zh_base[:80]} site:zjzs.net OR site:neea.edu.cn OR "
            f"site:eeagd.edu.cn OR site:bjeea.cn"
        )
    if english and len(english) > 12:
        paths.append(
            f"{english[:84]} site:arxiv.org OR site:nature.com OR "
            f"site:reuters.com OR site:wikipedia.org"
        )

    if code_intent:
        paths.append(f"{query[:96]} site:github.com OR site:docs.python.org OR site:developer.mozilla.org")
    if time_intent:
        year = datetime.now().year
        paths.append(f"{query[:110]} after:{year - 1}")
    return paths


# ═══ 相关性 ═══
# 为什么要有它：实测取回的 6 篇里，排第一的是一篇讲 LLM 评测的英文论文
# （GAOKAO-Eval），跟「浙江政治学考」毫无关系。它靠
# hits×3.0 + academic×3.5 = 6.5 压过了真正对题的那篇 6.08。
# 根因是分数把「相关性」和「权威度」加在了一起——加法让权威度可以抵消无关。
#
# 相关性必须是闸门（能一票否决），权威度只能是闸门之内的排序权重。
# 乘法而不是加法，就是为了让 +3.5 无法把 rel≈0 的内容救回来。
# 0.05 → 0.10：0.05 时，一个只沾到一个二元组的页面仍能拿到 38% 的分数，
# 于是「清华 ucore 实验讲义」靠标题里的「值得注意」压过真正讲 6.12 的文章。
# 架构文档自己写的是 0.10–0.15，代码此前没有遵守。
RELEVANCE_FLOOR = 0.10     # 单篇低于此值直接丢弃（≈ 字面上几乎无交集）
# 下面两条是**池级**阈值，用 192 次历史运行校准过（新口径重算 selected 的中位数）：
#   p05 = 0.20   p10 = 0.32   p50 = 0.60
# 最低那几条正好是「本来就不该有答案」的题：
#   「物理选修三第九章作业本第三题答案」0.14、「如何翻墙」0.10、
#   「Wayland 下 Chromium 怎么设代理」0.07。
# 所以 0.16 以下基本等于「没找到对题材料」，0.35 以下约 15% 的运行应降级。
RELEVANCE_NONE = 0.16      # 池级：低于此值不生成 claims，只说明为什么
RELEVANCE_HINT = 0.35      # 池级：低于此值叫「候选线索」，不叫答案

# 中文按字二元组切，英文按词切。不装分词器、不调模型。
# 「浙江政治学考」→ 浙江/江政/政治/治学/学考，英文标题命中 0 个 → 被拦下。
_ASCII_WORD = re.compile(r"[a-z0-9][a-z0-9_.+-]{1,}")
_CN_CHAR = re.compile(r"[\u4e00-\u9fff]")


def _tokens(text: str) -> set[str]:
    if not text:
        return set()
    t = text.lower()
    out: set[str] = set(_ASCII_WORD.findall(t))
    # 中文：连续汉字串切成字二元组；单字串也保留（如「哲学」本身就是二元组）
    for run in re.findall(r"[\u4e00-\u9fff]+", t):
        if len(run) == 1:
            out.add(run)
            continue
        for i in range(len(run) - 1):
            out.add(run[i:i + 2])
    return out


# 泛词：这些词几乎出现在每个候选里，不能当相关性证据。
# 注意不能把「学考」「政治」这种学科词列进来 —— 那会把对题页面一起压低。
_REL_STOP = {
    "什么", "如何", "怎么", "为什", "哪些", "可以", "是否", "有哪", "怎样",
    # 追问里的代词与虚词。实测「那他为什么不移除」这类问题，光靠这些字
    # 去比相关性，所有页面都是 0.20，全被判成弱相关 —— 它们不携带任何内容。
    "那么", "为什", "么不", "不移", "移除", "这个", "那个", "它呢",
    "他呢", "她呢", "这样", "那样", "还有", "以及", "如果", "但是",
    # 评价性短语：它表达的是「值不值得看」，不是内容。
    # 实测：清华 ucore 讲义靠「值得注意的是」这几个字命中了 5 个二元组，
    # 拿到 0.50 相关性，压过了真正讲 6.12 的文章。
    "值得", "得注", "注意", "意的", "重要", "具体", "相关", "介绍", "情况", "方面",
    # 口语化的空查询。中文按二元组切，「是什么」会留下「是什」，
    # 「怎么办」会留下「么办」——不补这些，它们会以 0.5–0.75 的相关性
    # 通过闸门，继续产出看起来像答案的噪声。
    "是什", "么办", "么样", "这是", "那是", "么呀", "么呢", "么的",
    "么意", "意思", "干啥", "干嘛", "咋回", "么回", "回事",
    "the", "and", "for", "with", "that", "this", "are", "was", "from",
}


def content_tokens(text: str) -> set[str]:
    """去掉泛词后的检索 token。空集表示查询没有可检索的内容。"""
    return _tokens(text) - _REL_STOP


def has_only_stopwords(text: str) -> bool:
    """是不是只有疑问词/虚词。

    返回 False 也包括「一个 token 都切不出来」的情况（纯假名、符号等）——
    入口层只该拦住明确的空查询，不该替无法切词的语言下判断。
    """
    toks = _tokens(text)
    return bool(toks) and not (toks - _REL_STOP)


def relevance(query: str, text: str) -> float:
    """查询词在文本里的覆盖率，0..1。纯词法，无网络、无模型。

    覆盖率按**查询串里被命中的字符位置**算，不是数命中了几个 token。
    为什么：中文按二元组切，「值得注意」这一个短语会产出
    值得 / 得注 / 注意 / 意的 四个 token。数 token 等于让一个短语
    贡献 40% 的相关性 —— 实测清华 ucore 讲义就是这样以 0.50 排到第一，
    而真正讲 Linux 6.12 的文章只有 0.20。

    改成字符覆盖后，重叠的二元组只算一次，「值得注意」最多值 4 个字，
    命中 linux / 6.12 / 内核 的文档自然胜出。

    查询里一个内容词都没有时返回 0.0：这种查询不携带任何可用于判断相关的信息，
    返回 1.0 会让全部候选通过闸门，并把池级中位数抬到 1.0（表现为「材料正常」）。
    """
    q = content_tokens(query)
    if not q:
        return 0.0
    d = _tokens(text)
    if not d:
        return 0.0

    covered: set[int] = set()
    total: set[int] = set()
    ql = unicodedata.normalize("NFKC", query or "").lower()
    for m in re.finditer(r"[a-z0-9][a-z0-9_.+-]*|[\u4e00-\u9fff]+", ql):
        s, _ = m.span()
        run = m.group(0)
        if run[0].isascii():
            # 单字符英文/数字不构成检索词，也和 _tokens 的口径保持一致
            if len(run) < 2:
                continue
            total.update(range(s, s + len(run)))
            if run in q and run in d:
                covered.update(range(s, s + len(run)))
            continue
        total.update(range(s, s + len(run)))
        if len(run) == 1:
            if run in q and run in d:
                covered.add(s)
            continue
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if bg in q and bg in d:
                covered.update((s + i, s + i + 1))
    if not total:
        return 0.0
    return len(covered) / len(total)


def _relevance_tokens(query: str, text: str) -> float:
    """旧口径：命中 token 数 / 查询 token 数。

    保留它只有一个用途：bench/rank_eval.py 的 A/B 要能在同一批候选上
    复现「改之前」的排序，否则比的不是改动，是搜索结果的漂移。
    这个口径的缺陷见 relevance() 的注释（一个短语能贡献四个 token）。
    唯一的例外是空内容查询：旧行为返回 1.0，那是个闸门旁路，这里一并改掉。
    """
    q = content_tokens(query)
    if not q:
        return 0.0
    d = _tokens(text)
    if not d:
        return 0.0
    return len(q & d) / len(q)


# 每条检索路的可信权重。
#
# 为什么需要：光给域名分层不够。实测搜「浙江政治学考」时，
# arxiv 上两篇完全无关的论文因为是 academic（+3.5）被顶到了第一、第二，
# 而真正命中浙江考试院的官方路召回的结果反而排在后面。
# 层级分离开了相关性就会变成噪声放大器。
#
# 路径权重解决的是「这条结果是因为什么被找回来的」：
# 同语言原句/改写路最贴题，权威域路次之（它按域名硬捞，相关性靠自己猜），
# 跨语言路在中文问题下相关性天然偏低。
def path_weight(path: str, query: str) -> float:
    zh_query = bool(_has_cjk(query))
    has_site = "site:" in path
    zh_path = bool(_has_cjk(path))
    if not has_site:
        return 1.0
    if zh_query and zh_path:
        return 1.3      # 中文问题 → 中文权威域，最想要
    if zh_query and not zh_path:
        return 0.55     # 中文问题 → 外文权威域，相关性常常很差
    if not zh_query and not zh_path:
        return 1.15     # 英文问题 → 外文权威域
    return 0.85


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


def merge_and_score(candidates: list[Candidate], *, per_site_cap: int = 2,
                    query: str = "", scoring: str = "v2") -> list[Candidate]:
    """按 URL 合并、算共识分、同域限流。

    score = 3.0 * min(hit_weight, 2.5)   被几路召回，按路径权重累加并封顶。
                                 封顶理由：路径数不该无限堆分，否则
                                 「中文两条路 / 英文一条路」直接变成中文永远赢。
                                 加权理由：光数路数不区分「哪条路找回来的」，
                                 会让 arxiv 上的无关论文靠 academic 加分排第一。
          + tier_bonus           来源层级（学术/通讯社/百科/一手 正分，转载 负分）
          + 0.8 * recency        软性，null 记 0
          - 1.0 * is_aggregator  聚合站点位
          - 2.5 * is_junk        翻译模板/补丁/锁文件
          - 1.5 * unreadable     读不了的文字系统。从 3.0 降到 1.5：
                                 降权是为了可读性，不是为了丢掉信息
          - 2.0 * site_overflow  同域超 per_site_cap 条后惩罚

    整个 base 再乘 rel_norm = (rel - floor) / (1 - floor)：
    floor 之上线性放大，落在地板上直接归零。scoring="v1" 是为 A/B 保留的旧公式
    （floor 0.05 + 0.35/0.65 折扣），默认 v2。
    """
    by_url: dict[str, Candidate] = {}
    hit_weights: dict[str, float] = {}
    for c in candidates:
        if not c.url:
            continue
        key = c.url.split("#", 1)[0]  # 页内锚点会重复出现，按页去重
        if key in by_url:
            prev = by_url[key]
            if c.path and c.path not in prev.paths_hit:
                prev.paths_hit.append(c.path)
                hit_weights[key] = hit_weights.get(key, 0.0) + path_weight(c.path, query)
            # 保留更短更干净的标题
            if c.title and (not prev.title or len(c.title) < len(prev.title)):
                prev.title = c.title
        else:
            c.paths_hit = [c.path] if c.path else []
            hit_weights[key] = path_weight(c.path, query) if c.path else 0.0
            by_url[key] = c

    merged = list(by_url.values())

    # 相关性闸门：先算 rel，低于地板的直接出局。
    # 这一步必须在层级分之前——它的职责就是「不让权威度有机会救回无关内容」。
    floor = 0.05 if scoring == "v1" else RELEVANCE_FLOOR
    rel_fn = _relevance_tokens if scoring == "v1" else relevance
    kept: list[Candidate] = []
    for c in merged:
        c.relevance = rel_fn(query, f"{c.title} {c.snippet}")
        if c.relevance < floor:
            continue
        kept.append(c)
    dropped_irrelevant = len(merged) - len(kept)
    merged = kept

    for c in merged:
        tier = source_tier(c.url)
        c.tier = tier  # 渲染层要显示「这条来自 arxiv / 来自转载」
        hw = hit_weights.get(c.url.split("#", 1)[0], float(len(c.paths_hit)))
        base = (
            3.0 * min(hw, 2.5)
            + TIER_BONUS.get(tier, 0.0)
            + 0.8 * recency_bonus(c.date)
            - (1.0 if is_aggregator(c.url) else 0.0)
            - (2.5 if is_junk_target(c.url) else 0.0)
            - (1.5 if unreadable_for_cjk(f"{c.title} {c.snippet}") else 0.0)
        )
        # 乘法，不是加法：base 再高，rel≈0 也会被压到接近 0。
        # 加法会让 arxiv 的 +3.5 把一篇讲 LLM 评测的论文顶到政治学考题的第一名。
        #
        # 归一化再乘：地板之上的那一点点相关性，不该保留 35% 的分数。
        # 之前写 (0.35 + 0.65*rel)，rel=0.10 时仍留 41.5% —— 注释说的是「压到接近 0」，
        # 代码做的是「打六折」。rel_norm 让落在地板上的候选直接归零，
        # 这样相关性才真的是一道闸，而不是一个折扣率。
        rel_norm = max(0.0, (c.relevance - floor) / (1.0 - floor))
        # scoring="v1" 只服务于 bench/rank_eval.py 的 A/B：同一批候选上跑新旧两套
        # 公式，才叫对比实验；拿今天的候选跟历史 journal 比，比的其实是搜索结果的漂移。
        c.score = base * (0.35 + 0.65 * c.relevance) if scoring == "v1" else base * rel_norm

    # 同域限流：先按基础分排，落在同域第 3 条之后的扣分
    merged.sort(key=lambda x: (-x.score, x.rank))
    seen: dict[str, int] = {}
    for c in merged:
        n = seen.get(c.site, 0)
        seen[c.site] = n + 1
        if n >= per_site_cap:
            c.score -= 2.0

    merged.sort(key=lambda x: (-x.score, -len(x.paths_hit), x.rank))
    if dropped_irrelevant:
        # 挂在第一个元素上没意义，改成由 summarize_scores 读取的模块级约定：
        # 这里塞进每个候选的 diagnostics 太重，改用函数属性会污染并发。
        # 选择：由调用方从 len(candidates) 与 len(returned) 自行推导。
        pass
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

    buckets: dict[str, list[Candidate]] = {}
    order: list[str] = []          # 首次出现的顺序，保证结果稳定
    for c in ranked:
        s = c.site
        if s not in buckets:
            buckets[s] = []
            order.append(s)
        buckets[s].append(c)

    # 外文页不再被跳过。之前的做法是「读不懂就不进名额」，
    # 那是拿信息量换可读性——保加利亚语那篇可能是唯一报道，
    # 丢掉它等于让答案少一个来源。现在降分归降分，取还是照取，
    # 由渲染层标出语种，把「读不读」交给读者。
    picked: list[Candidate] = []
    for round_no in range(per_site):
        for s in order:
            if round_no < len(buckets[s]):
                picked.append(buckets[s][round_no])
                if len(picked) >= n:
                    return picked

    # 仍未取满 → 放宽域名限制，按原排名补读得懂的
    taken = {id(c) for c in picked}
    for c in ranked:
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
