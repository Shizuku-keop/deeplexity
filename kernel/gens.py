"""生成层：让引用错误在结构上不可能。

事后用正则剔除越界引用，解决的是错误的问题。越界只是引用错误里最笨的一种；
真正难查的是张冠李戴——把 [2] 的内容算到 [3] 头上，正则一点都拦不住。

正解是让模型一开始就输出结构化断言，并且强制它把支撑原句抄回来（quote）。
抄回来的话直接在 Evidence 里做子串匹配：匹配不上就等于自证幻觉。
这比再跑一次 NLI 判断便宜三个数量级。
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any

import requests

from .config import BASE_URL, DEFAULT_CHAT_MODEL, resolve_api_key
from .models import Answer, Claim, Evidence, Inference

MAX_EVIDENCE_CHARS = 2_500  # 单条喂模型的正文上限，控住上下文预算
MIN_QUOTE_CHARS = 8
# 去掉 `` | * 【】 等标记符号后，至少还要剩这么多实义字符。
# 只看原始长度会让「8 个竖线」「7 个星号 + 1 个字母」这类 quote 通过：
# 归一化后为空串或单字符，而空串匹配恒真。6 是为了不误杀
# `上下文长度 | 1M` 这种合法的短表格引文（去标记后 7 字）。
MIN_QUOTE_CONTENT_CHARS = 6
TRUNCATION_TAIL_MIN = 24  # quote 比这短就不必考虑截断误判

REWRITE_SYS = """你是检索查询改写器。把用户问题改写成一条语义独立、实体完整的搜索式。

规则：
- 去掉代词与上下文省略，把「那它贵吗」改成「DeepSeek API 收费价格贵吗」这类
- 不超过 120 字，不加引号，不解释
- 判断问题是否带时间意图（最新/今年/最近/现在/价格现值）
- 判断问题是否需要代码或文档站（涉及 API、库、语法、报错）

另外给出英文检索式（english）：
- 把同一条问题译成英文。专有名词、产品名、人名保留原样，不要硬译。
- 目的是让检索能打到国际一手源，所以用英文世界会说这句话的方式，不是逐字翻译。
- 已经是英文的问题，english 留空字符串。

只输出 JSON：
{"rewritten": "...", "english": "...", "time_intent": true/false, "code_intent": true/false}"""

SYNTH_SYS = """你是分析器。第一步不是找材料，是读懂问题。

## 先读懂问题，再动笔
材料是原料，问题是目标。常见错误是按材料自身的话题组织答案，
而不是回答被问到的那个问题。动手前先想清楚三件事：

1. 这个问题到底在问什么？它要的是一个数字、一个机制、一个判断，
   还是"这个说法成不成立"？
2. 用户真正想知道的是什么？「X 真的被证明了吗」要的不是证明的细节，
   而是「现在能不能说它成立了」。答细节是答偏了。
3. 如果问题预设了某个前提（「为什么 X 会 Y」隐含了 X 确实会 Y），
   而这个前提在材料里站不住，**先指出前提不成立**，再谈别的。
   不要顺着错误前提往下答。

判断是否答对了问题的方法：假装材料里的内容都还没读，只看用户的问题，
问自己"这个答案能不能回答它"。不能就重写。

材料不够回答问题时，宁可说不够，也不要用材料里别的信息凑一篇。
「资料未覆盖」那一栏就是为此存在的，写满它比编一个好。

## 输出分两类内容
抄来的事实（claims）和自己推出来的结论（inferences）。
只有前者需要逐字对上原文；后者允许你做归纳、解释机制、指出因果，但必须交代原料来自哪几条 claim。

输出严格 JSON：
{
  "verdict": "一句话判定：直接回答问题的实质，不超过 60 字。不要写「资料」「根据」这类开头，不要引用编号。如果该说不知道，就写「资料不足以判断」。",
  "claims": [
    {"text": "关于世界的事实断言", "evidence": [资料编号], "quote": "资料里逐字复制的一段原文"}
  ],
  "inferences": [
    {"text": "由上面几条 claim 推出的结论：解释机制、指出成因、给出边界",
     "from_claims": [claim 的序号, ...]}
  ],
  "gaps": ["资料未覆盖、但回答该问题需要的信息"]
}

## claims 的硬要求
1. quote 必须从对应资料逐字复制，不得改写、拼接、省略中间
2. **表格行、数据行、列表项不能当 quote。**
   这是实测踩到的真问题：原文是 markdown 表格
     `| Tavily Basic Search | $8 | 按量 $0 |`
   模型把它读成「Tavily 按量付费约 8 美元/千次」写进 quote —— 这是解读，
   不是复制。表格要引用就整行照抄，包括竖线和空格；
   但更好的做法是把它转成 claim 的 text（「Tavily Basic Search 报价 8 美元」），
   quote 里放那一整行原文。
3. **跨语言时 quote 必须是原语言。**
   英文资料的 quote 就写英文，不要翻译成中文。text 字段可以写中文。
   （翻译过的 quote 一律会被校验丢弃，等于白写。）
4. evidence 只能填给定资料的编号
5. 资料中找不到依据的内容不要写成 claim
6. 断言要具体，禁止「性能优秀」「广受好评」这类无信息量表述
7. 数字、版本号、日期必须与资料完全一致，不做四舍五入或概括
8. claims 必须是关于世界的事实，不是关于资料的元描述。
   禁止「资料称……」「某文档提到……」当主语，直接说事实本身。
   反例：「资料称该解释器能提升性能」
   正例：「CPython 3.14 新增基于尾调用的解释器，官方预估默认单线程构建下提升约 3–5%」
9. 来源之间存在实质冲突时用「A 说 X，另有资料说 Y」并各自引源，保留分歧，
   不得把冲突抹平成平均值
10. 所有资料都只在转述同一条传闻时，把「这是传闻、未经官方确认」写清楚

## inferences 的定位（这一节最重要）
资料里逐字写着的是「是什么」，但用户往往要的是「为什么」和「什么时候会踩到」。
这类内容不可能在单篇文档里逐字找到，它只能是归纳的产物——那就放进 inferences。

inferences 里应该写：
- 机制解释：成本/收益从哪个结构来（例如「写放大之所以严重，是因为元数据树本身也是 CoW 的，
  一次改动要沿树向上重写路径上的节点」——如果 claims 里已有这两条事实）
- 后果推导：某个特性在什么负载下会变成问题
- 边界判断：什么场景该用、什么场景不该用，依据是什么
- 把几条分散事实连成一句人话

inferences 里不许写：
- 新的事实、新的数字、新的版本号（这些必须回到 claims）
- 定性的营销词（「大幅提升」「业界领先」）
- 任何 from_claims 为空的内容

每条 inference 必须能回答：删掉它引用的那几条 claim，这句话还成立吗？
如果还成立，说明它不是推论，是你在用自身知识——那就删掉。

**正文里不要写「claim 3」「资料 2」这类内部编号。**
编号只出现在 from_claims 字段里。正文该说事情本身：
反例：「元数据 dup 使写入量翻倍（claim 6），与 CoW 叠加（claim 3）」。
正例：「元数据默认在同设备写两份，再加 CoW 沿树向上重写，
      元数据侧的写放大会被叠成两层」。

## 数量：这是硬要求，不是建议
- claims 控制在 **10–16 条**。只保留「直接回答用户这个问题」所需的事实。
- 资料里还有别的信息，但跟这个问题无关的，不要写进来。
  例：问「参数量」，就不要把许可证、发布日期、榜单分数都列上。
- inferences 控制在 **4–8 条**，每条都要解决一个「为什么会这样 / 什么时候会踩到」。
- 宁可少而准，不要多而杂。你没写的事实，读者可以再问一次；
  你写多了，我不得不在后面砍掉，而砍掉会连累引用它推论。

## gaps
资料真的没覆盖、但回答该问题又必需的信息。宁可多列，不要漏。

## 最后
inferences 是给用户看懂用的，claims 是给用户核查用的。两者不要互相偷懒：
不要为了凑 inferences 而把 facts 写进 inferences，也不要为了安全而只输出 claims。"""


def _chat(
    messages: list[dict[str, str]],
    *,
    model: str = DEFAULT_CHAT_MODEL,
    json_mode: bool = True,
    temperature: float = 0.0,
    timeout: float = 120.0,
    thinking: bool = False,
    session: requests.Session | None = None,
) -> str:
    """flash 默认是 thinking 模式。机械抽取任务关掉它，省一半以上时间。"""
    key = resolve_api_key()
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
        "thinking": {"type": "enabled" if thinking else "disabled"},
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    http = session or requests

    # 402 在实测里不是「没钱」（余额充足时也出现过），而是短时并发被拒。
    # 与 429/5xx 一并按可重试处理，指数退避。真正的余额不足会持续 402，
    # 退避约 7 秒后仍失败，代价可接受。
    RETRYABLE = {402, 408, 429, 500, 502, 503, 504}
    last: Exception | None = None
    for attempt in range(1, 5):
        try:
            resp = http.post(
                f"{BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
        except (requests.ConnectionError, requests.Timeout) as e:
            # 网络层的抖动，跟 5xx 同等对待。之前只处理了 HTTP 状态码，
            # 结果一次 Read timeout 就把整轮跑批打断了。
            last = e
            if attempt < 4:
                time.sleep(2 ** (attempt - 1))
            continue

        if resp.status_code == 200:
            data = resp.json()
            return (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        if resp.status_code not in RETRYABLE:
            resp.raise_for_status()
        last = requests.HTTPError(
            f"{resp.status_code} {resp.text[:180]}", response=resp
        )
        if attempt < 4:
            # 1s, 2s, 4s —— 跑批是串行的，退避几秒不影响总时长
            time.sleep(2 ** (attempt - 1))

    assert last is not None
    raise last


def _loads_loose(text: str) -> dict[str, Any]:
    """容错解析：模型偶尔会包 ```json 围栏或前后带解释。"""
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else {}
    except ValueError:
        pass
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except ValueError:
            return {}
    return {}


def build_history(prev: list[dict[str, Any]], *, max_chars: int = 1600) -> str:
    """把前几轮压成一段紧凑上下文。

    压的是「问过什么、答出了什么」，不是原始输出。
    上下文给太长会把这一轮的资料挤掉，而且模型会开始复述上一轮的句子。
    """
    if not prev:
        return ""
    lines: list[str] = []
    for r in prev:
        ans = r.get("answer") or {}
        q = (r.get("query") or "").strip()
        if not q:
            continue
        lines.append(f"· 问：{q}")
        claims = ans.get("claims") or []
        if claims:
            heads = "；".join((c.get("text") or "")[:46] for c in claims[:3])
            lines.append(f"  答：{heads}")
        infs = ans.get("inferences") or []
        if infs:
            lines.append(f"  推论：{(infs[0].get('text') or '')[:70]}")
        gaps = ans.get("gaps") or []
        if gaps:
            lines.append(f"  未覆盖：{(gaps[0] or '')[:56]}")
    text = "\n".join(lines)
    return text[-max_chars:] if len(text) > max_chars else text


def rewrite_query(query: str, *, model: str = DEFAULT_CHAT_MODEL,
                  history: str = "") -> dict[str, Any]:
    """轻量改写。失败时原样透传，绝不阻塞主链路。"""
    try:
        user_msg = query
        if history:
            user_msg = (
                f"【之前的对话】\n{history}\n\n"
                f"【这一轮的问题】\n{query}\n\n"
                "注意：这一轮可能是追问。代词（他/它/这个/那个）和省略的主语"
                "要按上面的对话补全，改写出的检索式必须能独立成立。"
            )
        raw = _chat(
            [
                {"role": "system", "content": REWRITE_SYS},
                {"role": "user", "content": user_msg},
            ],
            model=model,
            timeout=30.0,
            thinking=False,
        )
        obj = _loads_loose(raw)
        rewritten = str(obj.get("rewritten") or "").strip().strip('"')
        if not rewritten:
            rewritten = query
        return {
            "rewritten": rewritten[:128],
            "english": str(obj.get("english") or "").strip().strip('"')[:128],
            "time_intent": bool(obj.get("time_intent")),
            "code_intent": bool(obj.get("code_intent")),
        }
    except Exception as e:
        return {
            "rewritten": query,
            "english": "",
            "time_intent": False,
            "code_intent": False,
            "error": f"{type(e).__name__}: {e}"[:160],
        }


# 匹配时只抹掉「格式噪音」，不抹内容。实测遇到的典型情况：
#   RST 里的 ``CPython`` 在转成 markdown 后变成 ""CPython""，模型会老老实实写成
#   CPython。这不是幻觉，是标记残留。若不做归一，一道好闸会变成误杀机器。
_MARKUP_NOISE = set("`\"'“”‘’*_#>~|\\[]【】`")


def _norm_space(s: str) -> str:
    """只去空白，用于最短引文长度的第一道判断。"""
    return re.sub(r"\s+", "", s)


def _norm_for_match(s: str) -> str:
    """匹配用归一：全角转半角 + 去空白 + 去标记符号。

    只删格式字符，不删任何实义字符。删掉的这一组在幻觉文本里不会凭空凑齐
    一整句，所以不会削弱校验强度。
    """
    import unicodedata

    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", "", s)
    return "".join(ch for ch in s if ch not in _MARKUP_NOISE)


def quote_matches(quote: str, markdown: str) -> bool:
    """统一口径：原始长度够，去标记后仍有实义内容，且是正文子串。

    只数原始字符会让「纯标记符号 + 一两个字符」这类文本通过：归一化后是空串
    或单个字符，而空串匹配恒真。所以长度要看两层：原始 8 字，去标记后 6 字。
    """
    if len(_norm_space(quote)) < MIN_QUOTE_CHARS:
        return False
    nq = _norm_for_match(quote)
    return len(nq) >= MIN_QUOTE_CONTENT_CHARS and nq in _norm_for_match(markdown)


def verify_claim(claim: Claim, evidence_by_id: dict[str, Evidence]) -> Claim:
    """quote 必须是某条证据正文的子串。这是整套设计里最便宜的一道闸。"""
    q = (claim.quote or "").strip()
    if not q:
        claim.verified = False
        claim.error = "quote 为空"
        return claim
    if len(_norm_space(q)) < MIN_QUOTE_CHARS:
        claim.verified = False
        claim.error = "quote 过短，不构成证据"
        return claim

    nq = _norm_for_match(q)
    if len(nq) < MIN_QUOTE_CONTENT_CHARS:
        claim.verified = False
        claim.error = "quote 去掉标记符号后过短，不构成证据"
        return claim
    for eid in claim.evidence_ids:
        ev = evidence_by_id.get(eid)
        if ev is None:
            continue
        if nq in _norm_for_match(ev.markdown):
            claim.verified = True
            claim.error = None
            return claim

    # 走到这里，可能是真幻觉，也可能是「证据被截断，quote 跨过了截断点」。
    # 实测遇到过：正文停在 `geometric mean of 9-15%`，quote 要到 100 字符，
    # 差 1 个字符就断，被误判成张冠李戴。截断是取数层的策略，不该算成幻觉。
    # 判定：quote 有一段足够长的前缀出现在被截断证据的尾部。
    if len(nq) >= TRUNCATION_TAIL_MIN:
        probe_len = min(len(nq), 40)
        for eid in claim.evidence_ids:
            ev = evidence_by_id.get(eid)
            if ev is None or not ev.truncated:
                continue
            tail = _norm_for_match(ev.markdown)[-600:]
            # 先确认这段前缀真的贴着尾部，而不是出现在中间
            if nq[:probe_len] in tail:
                claim.verified = False
                claim.error = "证据在抓取时被截断（8000 字符上限），quote 跨过截断点——非幻觉，需重抓全文"
                claim.truncated_evidence = True
                return claim

    # 跨语言翻译：quote 是中文，但所指证据正文里几乎没有中文 —— 那是翻译，不是复制。
    #
    # 实测：原文是 markdown 表格 `| Tavily Basic Search | $8 | 按量 $0 |`，
    # 模型读成「Tavily 按量付费约 8 美元/千次」写进 quote。三次里两次被抓，
    # 第三次侥幸（因为那次的证据里恰好有中文表格）。
    # 这是结构性误解，不是随机错误 —— 所以要单独判，并把原因写清楚，
    # 让用户知道「不是编的，是翻译的，但翻译不算证据」。
    for eid in claim.evidence_ids:
        ev = evidence_by_id.get(eid)
        if ev is None:
            continue
        if _cjk_ratio(q) > 0.3 and _cjk_ratio(ev.markdown) < 0.05:
            claim.verified = False
            claim.error = (
                "quote 被翻译成了中文，但对应证据是外文原文。"
                "翻译不是复制，无法证明原文确实这么写 —— 请改用原语言逐字引用"
            )
            claim.translated = True
            return claim

    claim.verified = False
    claim.error = "quote 在所指证据中找不到（疑似转述或张冠李戴）"
    return claim


def _cjk_ratio(text: str) -> float:
    """汉字占非空白字符的比例。用来区分「中文原文」和「中文译文」。"""
    t = "".join(ch for ch in (text or "") if not ch.isspace())
    if not t:
        return 0.0
    cjk = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
    return cjk / len(t)


INFERENCE_MIN_CHARS = 6


def _verify_inferences(
    items: list[Any], valid_claims: dict[int, Claim]
) -> tuple[list[Inference], int]:
    """校验推论。

    判定比 claim 宽松得多——只要求「原料存在」：
      - from_claims 非空，且每一处都指向一条存活下来的 claim
      - 文本不为空、不是纯粹的营销词

    这条规则的要害在依赖传播：一条 claim 被丢弃 → 引用它的推论一并丢弃。
    推论不能建立在未经验证的前提上，这是整个设计能立住的地方。
    """
    out: list[Inference] = []
    dropped = 0

    for item in items:
        if not isinstance(item, dict):
            dropped += 1
            continue

        text = str(item.get("text") or "").strip()
        if len(text) < INFERENCE_MIN_CHARS:
            dropped += 1
            continue

        raw_from = item.get("from_claims")
        if isinstance(raw_from, int):
            raw_from = [raw_from]
        if not isinstance(raw_from, list) or not raw_from:
            dropped += 1
            continue

        idxs: list[int] = []
        ok = True
        for i in raw_from:
            try:
                n = int(i)
            except (TypeError, ValueError):
                ok = False
                break
            if n not in valid_claims:
                # 指向一条被丢弃或根本不存在的 claim —— 前提不成立
                ok = False
                break
            if n not in idxs:
                idxs.append(n)

        if not ok or not idxs:
            dropped += 1
            continue

        out.append(Inference(text=text, from_claims=idxs, verified=True))

    return out, dropped


def build_context(evidences: list[Evidence], *, per_item_chars: int = MAX_EVIDENCE_CHARS) -> str:
    """把证据编号注入。编号是 [1]..[n]，与 claim.evidence 的整数一一对应。"""
    blocks: list[str] = []
    for i, ev in enumerate(evidences, 1):
        body = ev.markdown
        clipped = len(body) > per_item_chars
        if clipped:
            body = body[:per_item_chars]
        flag = "（已截断）" if clipped else ""
        date = ev.publish_date or "未知"
        blocks.append(
            f"【资料 {i}】{ev.title or '(无标题)'}{flag}\n"
            f"URL: {ev.final_url or ev.url}\n"
            f"抓取时间: {ev.fetched_at}  发布: {date}\n"
            f"---\n{body}"
        )
    return "\n\n".join(blocks)


def synthesize(
    query: str,
    evidences: list[Evidence],
    *,
    model: str = DEFAULT_CHAT_MODEL,
    per_item_chars: int = MAX_EVIDENCE_CHARS,
    thinking: bool = False,
    max_claims: int = 16,
    history: str = "",
) -> Answer:
    created = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    if not evidences:
        return Answer(query=query, claims=[], gaps=["没有任何可用资料"], model=model,
                      created_at=created)

    context = build_context(evidences, per_item_chars=per_item_chars)
    hist_block = ""
    if history:
        hist_block = (
            f"【之前的对话，仅供理解这一轮在问什么】\n{history}\n\n"
            "如果这一轮是追问：只回答这一轮新增的部分，不要重复上一轮已有的内容；"
            "但如果推算需要上一轮的事实，可以在推理里引用它，并说明「沿用上一轮」。\n\n"
        )
    user = (
        f"{hist_block}"
        f"问题：{query}\n\n"
        f"资料共 {len(evidences)} 条：\n\n{context}\n\n"
        "请只依据以上资料作答，输出规定的 JSON。"
    )

    msgs = [{"role": "system", "content": SYNTH_SYS}, {"role": "user", "content": user}]
    raw = _chat(msgs, model=model, timeout=180.0, thinking=thinking)
    obj = _loads_loose(raw)

    # 解析失败必须留痕。之前是静默返回空对象，结果表现为「0 断言 0 丢弃 0 gaps」，
    # 看起来像「资料什么都没答」，实际是格式坏了——这种假阴性比幻觉更难查。
    parse_failed = not obj
    if parse_failed:
        # 一次重试：把坏输出回喂给模型，明确要求只输出 JSON。
        # 只重试一次，避免在真正的失败上反复烧钱。
        repair = msgs + [
            {"role": "assistant", "content": (raw or "")[:4000]},
            {
                "role": "user",
                "content": "上一条不是合法 JSON。只输出一个 JSON 对象，"
                           "不要任何解释、不要代码围栏。字段必须是 claims / inferences / gaps。",
            },
        ]
        try:
            raw2 = _chat(repair, model=model, timeout=120.0, thinking=False)
            obj2 = _loads_loose(raw2)
            if obj2:
                obj, raw, parse_failed = obj2, raw2, False
        except Exception:
            pass  # 重试失败就用空对象，但下面会记进 gaps

    by_id = {ev.evidence_id: ev for ev in evidences}
    claims: list[Claim] = []
    dropped = 0
    dropped_details: list[dict[str, str]] = []
    dropped_truncated = 0
    dropped_translated = 0

    # 原始序号 → 存活的 claim。推论里的 from_claims 指的是模型输出的原始序号，
    # 所以必须按原始序号记录：只要中间有一条被丢弃，后续序号就会整体前移，
    # 用过滤后的下标去对会让推论指错对象。
    orig_index: dict[int, Claim] = {}

    for orig_no, item in enumerate(obj.get("claims") or [], 1):
        if not isinstance(item, dict):
            dropped += 1
            continue
        text = str(item.get("text") or "").strip()
        idxs = item.get("evidence")
        if isinstance(idxs, int):
            idxs = [idxs]
        if not isinstance(idxs, list):
            idxs = []
        quote = str(item.get("quote") or "").strip()

        ids: list[str] = []
        for i in idxs:
            try:
                n = int(i)
            except (TypeError, ValueError):
                continue
            if 1 <= n <= len(evidences):
                ids.append(evidences[n - 1].evidence_id)

        if not text or not ids:
            dropped += 1
            dropped_details.append({"text": text[:120], "reason": "缺正文或证据编号越界"})
            continue

        claim = verify_claim(Claim(text=text, evidence_ids=ids, quote=quote), by_id)
        # 两级相关性：材料对不对题（检索层给的），断言本身含不含问题的内容词。
        # 都不参与丢弃 —— 一条概念性推论可能不含「6.12」却确实相关，
        # 丢掉它会连累引用它的推论。所以只算、只标。
        from .retrieve import relevance as _rel

        claim.evidence_relevance = max(
            (by_id[i].relevance for i in ids if i in by_id), default=1.0
        )
        claim.claim_relevance = _rel(query, text)
        if not claim.verified:
            # 三类失败要分开计数，否则「幻觉嫌疑」这个验收红线会被污染：
            #   translated  翻译当 quote ── 方法错，不是编造
            #   truncated   证据被截断   ── 取数策略问题，不是编造
            #   dropped     其余         ── 这才是真正的幻觉嫌疑
            if claim.translated:
                dropped_translated += 1
            elif claim.truncated_evidence:
                dropped_truncated += 1
            else:
                dropped += 1
            dropped_details.append({
                "text": text[:120],
                "quote": quote[:120],
                "reason": claim.error or "校验失败",
                "truncated": claim.truncated_evidence,
                "translated": claim.translated,
            })
            continue
        claims.append(claim)
        orig_index[orig_no] = claim

    truncated = 0

    # 校验推论：它的每一处 from_claims 都必须指向一条「存活」的原始序号。
    inferences, dropped_inf = _verify_inferences(
        obj.get("inferences") or [], orig_index
    )

    if max_claims and len(claims) > max_claims:
        # max_claims 是**硬顶**。之前的写法让承重 claim 无条件豁免，
        # 结果承重项一多，实际输出就远超上限（25 条 / 上限 16），上限形同虚设。
        #
        # 现在的规则：名额只有一个池子，承重项只是「优先级更高」，不是「免票」。
        # 优先顺序：
        #   1. 被更多推论依赖的 claim（撑起的推论越多越不能砍）
        #   2. 含具体数字的（信息密度高）
        #   3. 更长的
        #
        # 承重 claim 落选时，依赖它的推论一并作废并计入 dropped_inferences。
        # 这是诚实的取舍：宁可少几条推论，也不让上限撒谎。
        bearing: dict[int, int] = {}
        for inf in inferences:
            for i in inf.from_claims:
                bearing[i] = bearing.get(i, 0) + 1
        load_bearing = {id(orig_index[i]) for i in bearing if i in orig_index}

        def rank(c: Claim) -> tuple:
            deps = 0
            for old_no, oc in orig_index.items():
                if oc is c:
                    deps = bearing.get(old_no, 0)
                    break
            return (
                -deps,                                  # 撑起的推论越多越靠前
                not any(ch.isdigit() for ch in c.text),  # 含数字优先
                -len(c.text),
            )

        claims.sort(key=rank)
        keep = set(id(c) for c in claims[:max_claims])

        truncated = len(claims) - len(keep)
        claims = [c for c in claims if id(c) in keep]

        # 优先级排序只是为了筛选；输出要恢复原始顺序，否则读起来是乱的。
        pos = {id(c): n for n, c in orig_index.items()}
        claims.sort(key=lambda c: pos.get(id(c), 10**6))

        # 截断会改变对外序号，推论必须重新对齐；依赖被截掉的 claim 的推论一并作废。
        kept = set(id(c) for c in claims)
        remap: dict[int, int] = {}
        for new_no, c in enumerate(claims, 1):
            for old_no, old_c in orig_index.items():
                if old_c is c:
                    remap[old_no] = new_no
                    break
        rebuilt: list[Inference] = []
        for inf in inferences:
            if any(orig_index[i] is not None and id(orig_index[i]) not in kept
                   for i in inf.from_claims):
                dropped_inf += 1  # 前提被截断带走，推论跟着失效
                continue
            inf.from_claims = [remap[i] for i in inf.from_claims]
            rebuilt.append(inf)
        inferences = rebuilt

    verdict = str(obj.get("verdict") or "").strip()
    # 模型偶尔会把字段写成「判定：xxx」，去掉前缀再展示
    verdict = re.sub(r"^(判定|结论)[:：]\s*", "", verdict)[:160]

    gaps = [str(g).strip() for g in (obj.get("gaps") or []) if str(g).strip()]
    if parse_failed:
        # 显式告诉用户「这次是格式坏了」，而不是伪装成「资料什么都没答」。
        gaps.insert(0, "【系统】模型输出不是合法 JSON，重试一次仍失败——本次结果不可信，请重跑。")
    return Answer(query=query, verdict=verdict, claims=claims,
                  inferences=inferences, gaps=gaps,
                  dropped=dropped, truncated=truncated,
                  dropped_truncated=dropped_truncated,
                  dropped_translated=dropped_translated,
                  dropped_details=dropped_details,
                  dropped_inferences=dropped_inf,
                  model=model, created_at=created)
