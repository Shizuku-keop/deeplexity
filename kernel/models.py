"""三个核心对象。字段不是随手定的，每个都对应一条实测约束。"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class Candidate:
    """检索层输出。

    raw 必须原样保留：上游 API 会变。summary 今天时有时无不代表三个月后修不好，
    authority 现在是常量不代表以后没有区分度。把解释权固化成自己的字段，
    历史数据就失去了重新解释的可能。
    """

    url: str
    title: str
    snippet: str
    rank: int = 0
    date: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    # 运行时附加，不进入落盘的 raw
    path: str = ""
    paths_hit: list[str] = field(default_factory=list)
    score: float = 0.0
    tier: str = "normal"   # academic / wire / encyclopedia / primary / official / republisher / normal
    relevance: float = 0.0  # 查询词覆盖率，0..1。低于地板会被丢弃

    @property
    def site(self) -> str:
        from urllib.parse import urlparse

        host = urlparse(self.url).netloc.lower()
        return host[4:] if host.startswith("www.") else host

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Evidence:
    """取数层输出。

    键是 (url, fetched_at)，但内容按 sha256 去重：同一篇文档被上千个问题抓过，
    磁盘上只存一份。附带好处是可增量同步、可校验、可搬迁。
    """

    evidence_id: str  # = sha256(markdown)
    url: str
    final_url: str
    fetched_at: str
    http_status: int
    markdown: str
    title: str = ""
    publish_date: str | None = None  # 来自检索结果的 date，允许为空
    truncated: bool = False
    error: str | None = None
    # 检索层算出的相关性，运行时从 Candidate 带过来。不落盘（评价属于那一次检索，
    # 换一批候选它就不成立了），但生成层要用它给每条 claim 标「所引材料对不对题」。
    relevance: float = 1.0

    @classmethod
    def build(
        cls,
        *,
        url: str,
        final_url: str,
        fetched_at: str,
        http_status: int,
        markdown: str,
        title: str = "",
        publish_date: str | None = None,
        truncated: bool = False,
        error: str | None = None,
    ) -> "Evidence":
        return cls(
            evidence_id=sha256_text(markdown),
            url=url,
            final_url=final_url,
            fetched_at=fetched_at,
            http_status=http_status,
            markdown=markdown,
            title=title,
            publish_date=publish_date,
            truncated=truncated,
            error=error,
        )

    def to_dict(self, *, with_markdown: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not with_markdown:
            d["markdown_chars"] = len(self.markdown)
            d.pop("markdown", None)
        return d


@dataclass
class Claim:
    """一条断言。挂不上 evidence 就不允许存在。"""

    text: str
    evidence_ids: list[str]
    quote: str
    verified: bool = False
    error: str | None = None
    truncated_evidence: bool = False  # 失败原因是证据被截断，不是幻觉
    translated: bool = False          # 失败原因是把外文翻译成中文当 quote，不是编造
    # 两级相关性，都不参与丢弃，只参与展示。
    # evidence_relevance：所引材料在检索层算出来的相关性（标题+摘要），
    #   表示「这篇材料整体对不对题」，同一篇证据下的 claim 共享这个值。
    # claim_relevance：这条断言自己的文本对问题的词法覆盖。
    #   只含问题关键词是充分条件，不是必要条件 —— 「6.12 的 XFS 支持」不含
    #   「值得注意」但确实相关。所以地板设得很低，只在「一个内容词都没有」时标。
    evidence_relevance: float = 1.0
    claim_relevance: float = 1.0


@dataclass
class Inference:
    """一条推论。

    这是为了解开一个真实的张力：
        强制逐字引用 → 可审计，但只能复述（讲不出机制）
        允许自由归纳 → 能讲机制，但丢掉可审计性
    解法不是二选一，而是把「抄来的」和「推出来的」分成两个字段：
    claim 必须逐字对得上原文；inference 只要求它的原料是某几条已通过的 claim。

    这样机制解释有地方放，读者也能一眼看出哪句是抄的、哪句是推的。

    依赖是硬的：只要 from_claims 里有任何一条被丢弃，这条 inference 就必须跟着丢弃。
    推论不能建立在未经验证的前提上。
    """

    text: str
    from_claims: list[int]  # 1-based，指向答案里 claim 的序号
    verified: bool = False
    error: str | None = None


@dataclass
class Answer:
    """生成层输出。gaps 是显式声明「资料没覆盖的部分」的容器。

    「资料不足时明确说明」写在 prompt 里是承诺，写在结构里才是约束。
    """

    query: str
    # 第一行判定。Perplexity 的语法里答案先行，而此前屏幕第一行是 [1] 某条事实，
    # 那是检索结果的格式，不是回答的格式。verdict 允许为空（老记录没有），
    # 空着就不打——不拿第一条事实冒充判定。
    verdict: str = ""
    claims: list[Claim] = field(default_factory=list)
    inferences: list[Inference] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    dropped: int = 0  # 校验失败被丢弃的断言数（= 幻觉嫌疑数，验收看这个）
    dropped_truncated: int = 0    # 其中因证据截断而丢弃的（不算幻觉）
    dropped_translated: int = 0   # 因把外文翻成中文当 quote 被丢弃（方法错，不算幻觉）
    truncated: int = 0  # 超过断言上限被截掉的条数（不算失败）
    dropped_details: list[dict[str, str]] = field(default_factory=list)
    dropped_inferences: int = 0  # 因前提失效或编号越界被丢弃的推论数
    model: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "verdict": self.verdict,
            "claims": [asdict(c) for c in self.claims],
            "inferences": [asdict(i) for i in self.inferences],
            "gaps": self.gaps,
            "dropped": self.dropped,
            "dropped_truncated": self.dropped_truncated,
            "dropped_translated": self.dropped_translated,
            "truncated": self.truncated,
            "dropped_details": self.dropped_details,
            "dropped_inferences": self.dropped_inferences,
            "model": self.model,
            "created_at": self.created_at,
        }
