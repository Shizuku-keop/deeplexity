"""命令行入口。

第一版只有四条命令，对应 PDF §10 的 S0/S1：
    search   只出候选（检索层）
    fetch    只出证据（取数层）
    ask      全链路，写 journal
    verify   拿 journal 里的记录重放校验——这是「可倒查」的兑现方式
"""

from __future__ import annotations

import argparse
import json
import re
import secrets
import sys
import threading
import time
from pathlib import Path

from . import __version__
from .config import DEFAULT_CHAT_MODEL, key_hint
from .fetch import fetch_many, fetch_one, placeholder_reason
from .gens import (build_history, quote_matches, rewrite_query, synthesize,
                   _MARKUP_NOISE, _norm_for_match)
from .independence import claim_independent_count, publisher, source_summary
from .models import Answer, Evidence
from .retrieve import (build_paths, has_only_stopwords, is_primary_source,
                       merge_and_score, pick_diverse, recall, summarize_scores)
from .store import Store, now_iso


def _rid() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


def _p(msg: str = "") -> None:
    print(msg, file=sys.stderr)


# ---------------- search ----------------

def cmd_search(args: argparse.Namespace, store: Store) -> int:
    q = args.query
    paths = build_paths(q, rewritten=None, english=None,
                        time_intent=args.time, code_intent=args.code)
    _p(f"多路召回：{len(paths)} 路")
    t0 = time.time()
    cands, diag = recall(paths, count=args.count, workers=args.workers)
    # search 不走改写（它只出候选），所以直接用原句算相关性。
    # ask 里那边才用改写后的 query —— 追问「那他为什么不移除」本身没有内容词，
    # 拿它算相关性所有页面都是 0.20，改写器把它扩成「GIL 为什么不移除」才有内容。
    rel_q = q
    ranked = merge_and_score(cands, query=rel_q)
    dt = time.time() - t0

    for d in diag:
        err = f"  ✗ {d['error']}" if d["error"] else ""
        _p(f"  {d['n']:>2} 条  {d['path'][:70]}{err}")

    top = ranked[: args.limit]
    if args.json:
        print(json.dumps([c.to_dict() for c in top], ensure_ascii=False, indent=1))
    else:
        _p(f"\n合并 {len(ranked)} 条唯一页面，用时 {dt:.2f}s\n")
        for i, c in enumerate(top, 1):
            hits = ",".join(str(k) for k in range(1, len(c.paths_hit) + 1))
            primary = "★" if is_primary_source(c.url) else " "
            print(f"{i:>2}. {primary}[{c.score:5.2f}] {c.title[:70]}")
            print(f"    {c.url}")
            if c.snippet:
                print(f"    {c.snippet[:110]}")
            print(f"    hits={len(c.paths_hit)} paths={hits} date={(c.date or 'null')[:10]}")
            print()

    if args.save:
        p = store.save_candidates(_rid(), ranked)
        _p(f"候选已落盘：{p}")
    return 0


# ---------------- fetch ----------------

def cmd_fetch(args: argparse.Namespace, store: Store) -> int:
    ev = fetch_one(args.url)
    _, created = store.put_evidence(ev)
    if args.json:
        print(json.dumps(ev.to_dict(with_markdown=args.show), ensure_ascii=False, indent=1))
        return 0

    status = "新建" if created else "命中已有（内容相同）"
    print(f"{status}  {ev.evidence_id[:16]}…")
    print(f"URL      {ev.url}")
    print(f"最终地址 {ev.final_url}")
    print(f"状态码   {ev.http_status}")
    print(f"抓取时间 {ev.fetched_at}")
    print(f"发布     {ev.publish_date or '未知'}")
    print(f"正文     {len(ev.markdown)} 字符{'（已截断）' if ev.truncated else ''}")
    print(f"标题     {ev.title or '(无)'}")
    if ev.error:
        print(f"错误     {ev.error}")
    if args.show:
        print("\n--- 正文 ---")
        print(ev.markdown)
    return 0 if ev.http_status == 200 else 1


# ---------------- ask ----------------

# ═══ 自我指涉 ═══
# 「你是谁」「你能做什么」这类问题的答案不在任何网页里 —— 它在程序自己身上。
# 之前不识别，就老老实实去搜，结果捞回四本书三首歌（都叫《你是谁》），
# 还花了 40 秒。这类问题必须走自述，不走检索。
#
# 这不是「耍小聪明跳过检索」，而是承认一个事实：
# 检索层能回答的是「世界上有什么」，回答不了「我是谁」。
_SELF_REF_PATTERNS = (
    "你是谁", "你叫什么", "你是什么", "你是啥", "你叫啥",
    "你能做什么", "你可以做什么", "你会什么", "你能干什么",
    "你有什么功能", "你有啥功能", "你能帮我什么", "你能干什么",
    "你怎么用", "怎么用你", "如何使用你", "怎么使用你",
    "你怎么工作", "你如何工作", "你的原理", "你基于什么",
    "你是谁开发", "谁做的你", "谁开发了你", "你是哪个模型",
    "你是什么模型", "介绍一下你自己", "介绍下你自己",
)

SELF_INTRO = """我是 deeplexity —— 一个能倒查原文的检索内核，不是聊天助手。

它做一件事：把答案拆成事实和推论，每条事实挂一份已存证的原文，
每一句都能用 dp verify 逐条重放。资料不够就说不知道，不编。

工作流程：
  改写问题 → 多路检索 → 抓正文按 sha256 存证 → 结构化生成 → 逐字校验

能给的结果：
  [n]  事实。quote 必须逐字对得上原文，对不上就丢弃
  ~    推论。标明由哪几条事实推出；前提失效时连带作废
  ?    资料未覆盖，但回答这个问题需要的那些信息
  1 2  在 chat 里敲编号，展开那条事实的原文和 URL

为什么刚才那个问题答不了 —— 顺便说一下，因为它很典型：
  「你是谁」在检索层看来是一个待检索的字符串。而网上叫《你是谁》的东西
  有四本小说、三首抗疫歌曲、一个网络人格测试、一首诗。它会把它们全列出来，
  然后诚实地告诉你「无法判断你指的是哪一个」。

  它没有身份感，这不是 bug，是这个东西的定义：
  它保证的是「说的每句话都能回到原文」，不是「我是个有主张的助手」。

常用命令：
  dp chat          交互式追问（自动带上下文，输入编号看原文）
  dp ask "问题"     单次问答
  dp ask -c "追问"  接上一次继续问
  dp verify <id>   把某一轮逐条重放校验
  dp log / thread  看历史
"""


# ═══ 查询质量闸 ═══
# 实测踩到：`dp ask ""` 会发出去一个空检索（白花一次 API）；
# `dp ask "???"` 更糟 —— 它从 4 篇毫不相干的页面里「推出」5 条推论。
# 没有内容的查询不该进入检索层：它唯一能产出的就是看起来像答案的噪声。
_MIN_QUERY_CHARS = 2


def _query_problem(q: str) -> str | None:
    """返回拒绝理由；None 表示可以继续。"""
    raw = q.strip()
    if not raw:
        return "查询是空的"
    # 只保留有内容的字符：汉字、字母、数字。\w 含下划线，纯 "___" 不能算内容。
    meaningful = re.sub(r"[\W_]+", "", raw, flags=re.UNICODE)
    if len(meaningful) < _MIN_QUERY_CHARS:
        return f"「{raw}」里没有可检索的内容（只有标点或符号）"
    if has_only_stopwords(raw):
        return f"「{raw}」只有疑问词/虚词，没有可检索的实体或关键词"
    return None


def _is_self_ref(q: str) -> bool:
    t = re.sub(r"[\s，。？！、,.?!~…\-—]+", "", q)
    if len(t) > 18:          # 太长的多半是真问题，不是自述请求
        return False
    return any(p in t for p in _SELF_REF_PATTERNS)


def _no_material_result(*, store: Store, args: argparse.Namespace, query: str,
                        run_id: str, thread_id: str | None, rw: dict,
                        paths: list[str], ranked: list, selected: list,
                        timings: dict, t0: float, reason: str) -> dict:
    """零候选 / 零可用正文时，也要落一条可审计的「没有材料」记录。

    此前这两条路径直接 return None —— 命令行只打一行 stderr，journal 里什么都没有。
    后果是：真·不存在的实体（比如「量子纠缠泡面机 VX-7」）在评测里会被记成
    「运行失败」，而不是「正确地拒答」。拒答也是答案，必须留痕。
    """
    timings = dict(timings)
    timings.setdefault("median_relevance", 0.0)
    answer = Answer(query=query, verdict="没有找到能回答这个问题的材料。")
    answer.gaps = [
        reason,
        "可能的原因：问题太具体（作业题、内部数据、刚发生的事），"
        "或者检索表达式没有覆盖到它在网上的说法。",
        "可以换个问法、给更具体的实体名，或者直接把材料贴进来。",
    ]
    answer.model = args.model
    elapsed = time.time() - t0
    rec = {
        "run_id": run_id, "thread_id": thread_id or run_id, "ts": now_iso(),
        "query": query, "rewritten": rw["rewritten"], "paths": paths,
        "n_candidates": len(ranked),
        "score_summary": summarize_scores(ranked),
        "selected": [c.to_dict() for c in selected],
        "median_relevance": 0.0,
        "weak_evidence_pool": True, "pool_grade": "none",
        "rel_metric": "chars",
        "evidence": [],
        "answer": answer.to_dict(),
        "elapsed_s": round(elapsed, 2), "timings": timings, "model": args.model,
    }
    store.append_journal(rec)
    return {"rec": rec, "answer": answer, "evidences": [],
            "ranked": len(ranked), "run_id": run_id, "elapsed": elapsed,
            "weak_pool": True, "grade": "none"}


def _run_ask(args: argparse.Namespace, store: Store) -> dict:
    """跑一轮问答，返回结果。cmd_ask 与 cmd_chat 共用这一条链路。

    这里不打印答案正文（进度只走 stderr），
    因为 chat 需要自己控制排版，而 ask 用 _render_answer 一次性输出。
    """
    run_id = _rid()
    t0 = time.time()
    q = args.query

    # 查询质量闸：空查询 / 纯符号直接挡回，不进检索层。
    bad = _query_problem(q)
    if bad:
        return {"rejected": True, "reason": bad, "run_id": run_id}

    # 自我指涉：不检索，直接自述。见 _is_self_ref 上的注释。
    if _is_self_ref(q):
        return {"self_ref": True, "run_id": run_id}

    timings: dict[str, float] = {}

    # ── 线程：决定这一轮要不要带上下文 ──
    # 默认每次独立（无状态），要追问就显式 -c / --thread。
    # 不做「自动接上一条」——那个行为猜不准，而且会让复现变得不可能。
    thread_id = getattr(args, "thread", None)
    if getattr(args, "cont", False):
        thread_id = store.last_thread() or run_id
    prev: list[dict] = []
    if thread_id:
        prev = store.thread(thread_id, limit=6)
        # 末条可能就是这一轮（重跑同一问题），去掉更安全
        prev = [r for r in prev if r.get("run_id") != run_id]
    history = build_history(prev)
    if history:
        _p(f"      线程 {thread_id}  带入 {len(prev)} 轮上下文（{len(history)} 字）")
    elif thread_id:
        _p(f"      线程 {thread_id}  首轮")

    t = time.time()
    _p("[1/4] 改写查询")
    rw = rewrite_query(q, model=args.fast_model, history=history)
    timings["rewrite"] = round(time.time() - t, 2)
    _p(f"      → {rw['rewritten']}   time={rw['time_intent']} code={rw['code_intent']}")
    if rw.get("error"):
        _p(f"      ! 改写失败，原样透传：{rw['error']}")

    t = time.time()
    _p("[2/4] 多路召回")
    paths = build_paths(
        q,
        rewritten=rw["rewritten"],
        english=rw.get("english"),
        time_intent=rw["time_intent"] or args.time,
        code_intent=rw["code_intent"] or args.code,
    )
    cands, diag = recall(paths, count=args.count, workers=args.workers)
    # 相关性用「改写后的 query」而不是原始短句：
    # 追问「那他为什么不移除」本身没有内容词，拿它算相关性，所有页面都是 0.20。
    # 改写器已经把它扩成「GIL 为什么不移除」，那才是真正在检索的东西。
    rel_q = rw.get("rewritten") or q
    ranked = merge_and_score(cands, query=rel_q)
    timings["recall"] = round(time.time() - t, 2)
    for d in diag:
        err = f"  ✗ {d['error']}" if d["error"] else ""
        _p(f"      {d['n']:>2} 条  {d['path'][:66]}{err}")

    # 按来源多样性取，而不是直接取前 N —— 同域 5 篇讲同一件事不如 5 个域名各讲一面
    selected = ranked[: args.pick] if args.flat_pick else pick_diverse(ranked, args.pick)
    if not selected:
        _p("      没有任何候选，按「没有对题材料」记录")
        return _no_material_result(
            store=store, args=args, query=q, run_id=run_id, thread_id=thread_id,
            rw=rw, paths=paths, ranked=ranked, selected=[], timings=timings,
            t0=t0, reason="检索层没有返回任何候选页面。",
        )

    t = time.time()
    _p(f"[3/4] 抓取正文 {len(selected)} 篇")
    dates = {c.url: c.date for c in selected}
    evidences = fetch_many([c.url for c in selected], publish_dates=dates,
                           workers=args.workers)
    ok = 0
    for ev in evidences:
        _, created = store.put_evidence(ev)
        if ev.http_status == 200:
            ok += 1
        mark = "新建" if created else "复用"
        _p(f"      {ev.http_status:>3} {len(ev.markdown):>6}字 {mark}  {ev.url[:60]}")
    timings["fetch"] = round(time.time() - t, 2)
    _p(f"      成功 {ok}/{len(evidences)}  用时 {timings['fetch']}s")

    usable: list[Evidence] = []
    for e in evidences:
        if e.http_status != 200 or len(e.markdown) <= 80:
            continue
        hint = placeholder_reason(e.markdown)
        if hint:
            # 反爬占位页：状态 200，正文是「AI 正在深度思考中」这类空壳。
            # 它能让模型抽出一条 verified=true 的「事实」，专门统计不算，
            # 直接挡在生成层外面。
            _p(f"      ⊘ 占位页（命中「{hint}」）{e.url[:56]}")
            continue
        usable.append(e)
    if not usable:
        _p("      没有可用正文，按「没有对题材料」记录")
        return _no_material_result(
            store=store, args=args, query=q, run_id=run_id, thread_id=thread_id,
            rw=rw, paths=paths, ranked=ranked, selected=selected, timings=timings,
            t0=t0, reason="取回的页面都没有可用正文（抓取失败或全是占位页）。",
        )

    # ── 取数后：整体相关性够不够？ ──
    # 相关性闸门只拦「单篇明显不对题」。但如果 6 篇全是勉强沾边的，
    # 生成层仍会硬抽断言，产出「技术上可溯源、但没回答问题」的东西。
    #
    # 三档，不是布尔。这个变量早就算出来了，之前只用来在 gaps 头部插一句话 ——
    # 是全项目最便宜、也最被浪费的一个判断：
    #   ok    正常给答案
    #   weak  不叫答案，叫候选线索，每条带「不对题」标记
    #   none  不生成，只说明为什么没材料
    from .retrieve import RELEVANCE_HINT, RELEVANCE_NONE, relevance as _rel
    rel_by_url = {c.url: getattr(c, "relevance", 0.0) for c in selected}
    rels = sorted(rel_by_url.get(u, _rel(rel_q, u)) for u in (e.url for e in usable))
    med_rel = rels[len(rels) // 2] if rels else 0.0
    timings["median_relevance"] = round(med_rel, 3)
    if med_rel < RELEVANCE_NONE:
        grade = "none"
    elif med_rel < RELEVANCE_HINT:
        grade = "weak"
    else:
        grade = "ok"
    weak_pool = grade != "ok"

    # 把检索层的相关性贴到证据上，生成层要用它给每条 claim 标「所引材料对不对题」。
    rel_of = {c.url: getattr(c, "relevance", 0.0) for c in selected}
    for ev in usable:
        ev.relevance = rel_of.get(ev.url, _rel(rel_q, ev.url))

    if grade == "none":
        # 池子里没有一篇在讲这个问题的答案。这时候花 30 秒让模型硬抽断言，
        # 产出的东西每一句都可能 verified=true，但整体答的是别的问题。
        # 直接说实话，比生成一份「技术上可溯源、但没用」的答案诚实得多，也快 30 秒。
        _p(f"      ! 材料与问题几乎无关（中位数 {med_rel:.2f} < {RELEVANCE_NONE}），不生成")
        answer = Answer(query=q, verdict="没有找到能回答这个问题的材料。")
        answer.gaps = [
            f"取回的 {len(usable)} 篇材料与问题的相关性中位数只有 {med_rel:.2f}"
            f"（低于 {RELEVANCE_NONE} 就认为没找到对题材料），生成答案只会答偏。",
            "可能的原因：问题太具体（作业题、内部数据、刚发生的事），"
            "或者检索表达式没有覆盖到它在网上的说法。",
            "可以换个问法、给更具体的实体名，或者直接把材料贴进来。",
        ]
        answer.model = args.model
        elapsed = time.time() - t0
        rec = {
            "run_id": run_id, "thread_id": thread_id or run_id, "ts": now_iso(),
            "query": q, "rewritten": rw["rewritten"], "paths": paths,
            "n_candidates": len(ranked),
            "score_summary": summarize_scores(ranked),
            "selected": [c.to_dict() for c in selected],
            "median_relevance": round(med_rel, 3),
            "weak_evidence_pool": True, "pool_grade": grade,
            "evidence": [{"evidence_id": e.evidence_id, "url": e.url,
                          "status": e.http_status, "chars": len(e.markdown)} for e in usable],
            "answer": answer.to_dict(),
            "elapsed_s": round(elapsed, 2), "timings": timings, "model": args.model,
        }
        store.append_journal(rec)
        return {"rec": rec, "answer": answer, "evidences": usable,
                "ranked": len(ranked), "run_id": run_id, "elapsed": elapsed,
                "weak_pool": True, "grade": grade}

    if grade == "weak":
        _p(f"      ! 取回材料相关性偏低（中位数 {med_rel:.2f}），降级为候选线索")

    t = time.time()
    _p(f"[4/4] 结构化生成（{args.model}）")
    # 阶段心跳，不是流式 token。产物是结构化对象，claim 没通过校验前不该露出来；
    # 但 20–45 秒的黑屏会让人以为卡死了，所以每 5 秒报一次阶段耗时。
    stop_beat = threading.Event()

    def _beat() -> None:
        while not stop_beat.wait(5):
            _p(f"      生成中 · 已 {int(time.time() - t)}s（抽断言 → 逐条对原文，全过才输出）")

    beat = None
    if sys.stderr.isatty():
        beat = threading.Thread(target=_beat, daemon=True)
        beat.start()
    try:
        answer = synthesize(q, usable, model=args.model, per_item_chars=args.chars,
                            thinking=not getattr(args, "fast", False),
                            max_claims=args.max_claims, history=history)
    finally:
        stop_beat.set()
        if beat is not None:
            beat.join(timeout=0.2)
    timings["synthesize"] = round(time.time() - t, 2)
    _p(f"      用时 {timings['synthesize']}s")
    answer.query = q

    if grade == "weak":
        # 放在 gaps 最前面：读者第一眼就该知道这次的证据池是坏的。
        answer.gaps.insert(0, (
            f"本次取回的 {len(usable)} 篇材料与问题的相关性中位数只有 {med_rel:.2f}"
            f"（低于 {RELEVANCE_HINT} 就只算候选线索，不是答案），"
            "很可能没有一篇真正在讲这个问题的答案。"
        ))

    elapsed = time.time() - t0
    rec = {
        "run_id": run_id,
        "thread_id": thread_id or run_id,
        "ts": now_iso(),
        "query": q,
        "rewritten": rw["rewritten"],
        "paths": paths,
        "n_candidates": len(ranked),
        "score_summary": summarize_scores(ranked),
        "selected": [c.to_dict() for c in selected],
        "median_relevance": round(med_rel, 3),
        "weak_evidence_pool": weak_pool,
        "pool_grade": grade,
        "rel_metric": "chars",   # 口径版本：2026-12-06 之前是 token 比例，不可横比
        "evidence": [{"evidence_id": e.evidence_id, "url": e.url, "status": e.http_status,
                      "chars": len(e.markdown), "relevance": round(e.relevance, 3)}
                     for e in usable],
        "answer": answer.to_dict(),
        "elapsed_s": round(elapsed, 2),
        "timings": timings,
        "model": args.model,
    }
    store.append_journal(rec)
    return {
        "rec": rec,
        "answer": answer,
        "evidences": usable,
        "ranked": len(ranked),
        "run_id": run_id,
        "elapsed": elapsed,
        "weak_pool": weak_pool,
        "grade": grade,
    }


def cmd_ask(args: argparse.Namespace, store: Store) -> int:
    r = _run_ask(args, store)
    if r is None:
        return 2
    if r.get("rejected"):
        _p(f"      {r['reason']}")
        return 2
    if r.get("self_ref"):
        print()
        print(SELF_INTRO)
        return 0
    _render_answer(r["answer"], r["evidences"], run_id=r["run_id"],
                   elapsed=r["elapsed"], ranked=r["ranked"],
                   median_rel=r["rec"].get("median_relevance"),
                   weak=r["weak_pool"], grade=r.get("grade", ""))
    return 0


_TIER_LABEL = {
    "academic": "学术",
    "wire": "通讯社",
    "encyclopedia": "百科",
    "primary": "一手源",
    "official": "官方",
    "republisher": "转载",
}


def _tier_tag(url: str) -> str:
    """在 URL 后面标一下来源层级。让「这条来自 arXiv 还是来自转载」一眼可见。"""
    try:
        from .retrieve import source_tier

        label = _TIER_LABEL.get(source_tier(url))
    except Exception:
        return ""
    return f"  [{label}]" if label else ""


_SYSTEM_GAP_MARKERS = ("【系统】", "相关性中位数只有", "生成答案只会答偏")


def _followups(ans: Answer) -> list[str]:
    """可以继续追的话头 = gaps 去掉系统提示。这也是 Perplexity chips 的来源。"""
    return [g for g in ans.gaps if not any(k in g for k in _SYSTEM_GAP_MARKERS)]


def _health_lines(evs: list[Evidence], *, median_rel: float | None,
                  weak: bool, grade: str = "") -> list[str]:
    """证据体检。永远排在最上面 —— 读者第一眼要知道这批材料能不能用。"""
    if not evs:
        return ["证据体检  没有任何可用正文"]
    s = source_summary(evs)
    bits = [f"{s['n']} 篇", f"{s['n_publishers']} 个独立信源"]
    if s["same_story_folded"]:
        bits.append(f"{s['same_story_folded']} 篇同文已折叠")
    if s["truncated"]:
        bits.append(f"{s['truncated']} 篇在 8000 字截断")
    lines = ["证据体检  " + " · ".join(bits)]
    if median_rel is not None:
        if grade == "none":
            note = "  ✗ 与问题无关，没有生成答案"
        elif weak:
            note = "  ⚠ 只能当线索，不能当结论"
        else:
            note = ""
        lines.append(f"相关性中位数 {median_rel:.2f}{note}")
    return lines


def _cite_index(evs: list[Evidence]) -> dict[str, int]:
    return {e.evidence_id: n for n, e in enumerate(evs, 1)}


def _render_answer(ans: Answer, evs: list[Evidence], *, run_id: str, elapsed: float,
                   ranked: int, median_rel: float | None = None,
                   weak: bool = False, grade: str = "") -> None:
    print()
    print(f"问题：{ans.query}")
    print("=" * 72)

    # 第一行是判定，不是 [1] 某条事实。后者是检索结果的格式，不是回答的格式。
    # 弱池时不叫「判定」—— 那批材料不配产出判定，只配产出线索。
    # 无相关时叫「结论」，因为唯一成立的结论就是「没有材料」。
    if ans.verdict:
        label = {"weak": "候选线索", "none": "结论"}.get(grade, "判定")
        print(f"{label}：{ans.verdict}")
        print()
    for line in _health_lines(evs, median_rel=median_rel, weak=weak, grade=grade):
        print(line)
    print("-" * 72)

    idx = _cite_index(evs)
    if not ans.claims:
        print("（没有生成断言——取回的材料不对题）" if grade == "none"
              else "（没有一条断言通过证据校验）")
    single_src = 0
    off_topic = 0
    for i, c in enumerate(ans.claims, 1):
        marks = "".join(f"[{idx[eid]}]" for eid in c.evidence_ids if eid in idx)
        n_src = claim_independent_count(c.evidence_ids, evs)
        flag = ""
        if n_src <= 1:
            single_src += 1
            # 单篇支撑是这类答案的常态，标满屏等于没标。
            # 真正该报警的是「引了好几篇，其实是同一家」—— 伪造出来的共识。
            if len(c.evidence_ids) > 1:
                flag = "   ⚠多篇同源"
        else:
            flag = f"   ⟨{n_src} 个独立源⟩"
        # 词法上完全不含问题的内容词。陈述事实，不是判「跑题」——
        # 「RK3588 的 VPU 只启用一个核」确实不含「值得注意」，但它是答案的一部分。
        if getattr(c, "claim_relevance", 1.0) <= 0.0:
            off_topic += 1
            flag += "  ·无题中词"
        print(f"[{i}] {c.text}  {marks}{flag}")

    if ans.inferences:
        print()
        print("推论（由上面的事实推出，不是原文逐字写的）：")
        for inf in ans.inferences:
            src = "".join(f"[{i}]" for i in inf.from_claims)
            print(f"  ~ {inf.text}")
            print(f"     ⇐ 依据 {src}")

    if grade == "none":
        # 没生成答案时，gaps 全是说明而不是话头，不能当 chips 打出去。
        notes = [g for g in ans.gaps if not any(k in g for k in _SYSTEM_GAP_MARKERS)]
        if notes:
            print("\n说明：")
            for g in notes:
                print(f"  · {g}")
    else:
        follow = _followups(ans)
        if follow:
            print("\n可以继续追（在 dp chat 里输 f1、f2 接着问）：")
            for n, g in enumerate(follow, 1):
                print(f"  f{n} {g}")

    # 来源只列被引用到的，去掉了「每条事实下面挂一行 URL」的十行重复。
    if ans.claims:
        print("\n来源：")
        cited = {idx[eid] for c in ans.claims for eid in c.evidence_ids if eid in idx}
        for n in sorted(cited):
            host = (evs[n - 1].final_url or evs[n - 1].url).split("//", 1)[-1].split("/", 1)[0]
            host = host[4:] if host.startswith("www.") else host
            print(f"  [{n}] {host}{_tier_tag(evs[n - 1].url)}")

    print("-" * 72)
    if grade == "none":
        # 这一档没有抽断言，不该出现「0 条通过校验」这种像是失败了的措辞。
        print(f"未生成答案 · 候选 {ranked} → 取材 {len(evs)} 篇，总耗时 {elapsed:.1f}s")
    else:
        extra = f"，{ans.truncated} 条因超出上限被截断" if ans.truncated else ""
        cut = ""
        if ans.dropped_truncated:
            cut += f"（其中 {ans.dropped_truncated} 条是证据截断，非幻觉）"
        if getattr(ans, "dropped_translated", 0):
            cut += f"（其中 {ans.dropped_translated} 条是翻译当 quote，非编造）"
        print(f"事实 {len(ans.claims)} 条通过校验，{ans.dropped} 条因挂不上证据被丢弃{cut}{extra}")
        if ans.claims:
            print(f"其中 {single_src} 条只有单源支撑（独立信源按出版方去重）")
            if off_topic:
                print(f"      {off_topic} 条不含问题的任何内容词（词法判断，不代表跑题）")
        if ans.inferences or ans.dropped_inferences:
            print(f"推论 {len(ans.inferences)} 条成立，{ans.dropped_inferences} 条因前提失效被丢弃")
        print(f"候选 {ranked} → 取材 {len(evs)} 篇，总耗时 {elapsed:.1f}s")
    print(f"journal: {run_id}   （dp why N 看某条引文前后原文；dp verify {run_id} 重放校验）")


# ---------------- verify ----------------

def cmd_verify(args: argparse.Namespace, store: Store) -> int:
    rec = store.find_journal(args.run_id)
    if not rec:
        _p(f"找不到 journal 记录：{args.run_id}")
        return 2

    claims = ((rec.get("answer") or {}).get("claims") or [])
    print(f"重放 {rec['run_id']}  {rec.get('ts','')}")
    print(f"问题：{rec.get('query','')}")
    print("=" * 72)

    if not claims:
        print("该记录没有任何通过的断言")
        return 0

    bad = 0
    alive: set[int] = set()
    for i, c in enumerate(claims, 1):
        evid = (c.get("evidence_ids") or [])
        quote = (c.get("quote") or "").strip()
        status, detail = "✗", ""
        for eid in evid:
            ev = store.get_evidence(eid)
            if ev is None:
                detail = "证据不在库中"
                continue
            if quote_matches(quote, ev.markdown):
                status = "✓"
                detail = f"{ev.final_url or ev.url}"
                break
            detail = f"quote 不在 {eid[:8]}… 中"
        if status == "✓":
            alive.add(i)
        else:
            bad += 1
        print(f"{status} [{i}] {c.get('text','')[:60]}")
        print(f"     {detail}")

    print("-" * 72)
    print(f"{len(claims) - bad}/{len(claims)} 条仍可倒查回原始正文")

    # 推论也要重放：它引用的前提必须仍然活着，否则推论就已经失去依据了。
    inferences = ((rec.get("answer") or {}).get("inferences") or [])
    if inferences:
        dead_inf = 0
        for inf in inferences:
            src = inf.get("from_claims") or []
            missing = [i for i in src if i not in alive]
            if missing:
                dead_inf += 1
                mark = "✗"
                note = f"前提 [{', '.join(map(str, missing))}] 已失效"
            else:
                mark = "~"
                note = "依据 " + "".join(f"[{i}]" for i in src)
            print(f"{mark} {inf.get('text','')[:58]}")
            print(f"     {note}")
        print("-" * 72)
        print(f"{len(inferences) - dead_inf}/{len(inferences)} 条推论的前提仍然成立")
        bad += dead_inf

    return 0 if bad == 0 else 1



# ---------------- why（就地展开原文） ----------------

def _find_quote_span(body: str, quote: str) -> tuple[int, int] | None:
    """在正文里定位 quote，返回原文位置 (start, end)。

    先按原样找；找不到再做归一化匹配并逐字回映射。
    quote 是通过子串校验的，所以理论上一定找得到 —— 找不到只可能是证据被重新抓过。
    """
    q = (quote or "").strip()
    if not q or not body:
        return None
    i = body.find(q)
    if i >= 0:
        return i, i + len(q)

    import unicodedata

    chars: list[str] = []
    pos: list[int] = []
    for j, ch in enumerate(body):
        n = unicodedata.normalize("NFKC", ch)
        for x in n:
            if x.isspace() or x in _MARKUP_NOISE:
                continue
            chars.append(x)
            pos.append(j)
    norm_body = "".join(chars)
    norm_quote = _norm_for_match(q)
    p = norm_body.find(norm_quote)
    if p < 0:
        return None
    return pos[p], pos[min(p + len(norm_quote) - 1, len(pos) - 1)] + 1


def cmd_why(args: argparse.Namespace, store: Store) -> int:
    """展开某条事实的引文，给出它在原文里的前后各 N 字。

    这是超过普通 AI 搜索的关键一步：quote 一定逐字对得上，读者真正要核的是
    「对上之后，原文是在说这个事吗」。只给 quote 等于让读者替你做这个判断。
    """
    if args.run_id:
        rec = store.find_journal(args.run_id)
    else:
        recs = store.journal(limit=1)
        rec = recs[-1] if recs else None
    if not rec:
        print("找不到 journal 记录" + (f"：{args.run_id}" if args.run_id else "——先跑一次 dp ask"))
        return 2

    claims = ((rec.get("answer") or {}).get("claims") or [])
    if not claims:
        print(f"{rec.get('run_id')} 没有任何通过校验的事实")
        return 1
    n = args.n
    if not (1 <= n <= len(claims)):
        print(f"只有 1–{len(claims)} 条事实")
        return 2

    c = claims[n - 1]
    print(f"{rec.get('run_id')}  #{n}")
    print(f"问题：{rec.get('query', '')}")
    print("=" * 72)
    print(f"[{n}] {c.get('text', '')}")
    print(f"引文：{c.get('quote', '')}")
    print()

    ctx = max(50, args.context)
    for eid in (c.get("evidence_ids") or []):
        ev = store.get_evidence(eid)
        if ev is None:
            print(f"  证据 {eid[:10]}… 不在库里")
            continue
        body = ev.markdown or ""
        span = _find_quote_span(body, c.get("quote", ""))
        print(f"  来源  {ev.final_url or ev.url}{_tier_tag(ev.url)}")
        print(f"  抓取  {ev.fetched_at}   全文 {len(body)} 字"
              + ("（抓取时被截断）" if ev.truncated else ""))
        if span is None:
            print("  ⚠ 原文里定位不到这句引文（证据可能已更新，或 quote 只存在于旧版）")
            print()
            continue
        a, b = span
        before = body[max(0, a - ctx):a].replace("\n", " ").strip()
        after = body[b:b + ctx].replace("\n", " ").strip()
        hit = body[a:b].replace("\n", " ")
        if sys.stdout.isatty():
            hit = f"\033[7m{hit}\033[0m"      # 反显：任何主题下都看得见
        print(f"  位置  第 {a + 1}–{b} 字")
        print(f"  …{before} {hit} {after}…")
        print()


# ---------------- chat（交互式对话框） ----------------

def _c(text: str, code: str) -> str:
    """只在真正的终端里上色，管道输出保持干净。"""
    if not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def _print_answer(ans: Answer, evs: list[Evidence], *, run_id: str, elapsed: float,
                  weak: bool, median_rel: float | None = None,
                  grade: str = "") -> None:
    """chat 里的紧凑排版。比 _render_answer 短，重点是把编号留出来可展开。"""
    if ans.verdict:
        label = "线索" if grade == "weak" else "判定"
        print(_c(f"  {label}  {ans.verdict}", "1"))
    for line in _health_lines(evs, median_rel=median_rel, weak=weak, grade=grade):
        print(_c("  " + line, "90"))
    print()

    idx = _cite_index(evs)
    if not ans.claims:
        print(_c("  （没有一条事实通过校验）", "33"))
    for i, c in enumerate(ans.claims, 1):
        n = _c(f"[{i}]", "36")
        marks = "".join(f"[{idx[eid]}]" for eid in c.evidence_ids if eid in idx)
        n_src = claim_independent_count(c.evidence_ids, evs)
        flag = ""
        if n_src > 1:
            flag = _c(f"  ⟨{n_src} 源⟩", "90")
        elif len(c.evidence_ids) > 1:
            flag = _c("  ⚠多篇同源", "33")
        print(f"  {n} {c.text}  {_c(marks, '36')}{flag}")

    if ans.inferences:
        print("\n" + _c("  推论（由上面的事实推出，不是原文逐字写的）", "90"))
        for inf in ans.inferences:
            src = "".join(f"[{i}]" for i in inf.from_claims)
            print(f"   {_c('~', '33')} {inf.text}")
            print(f"     {_c('⇐ 依据 ' + src, '90')}")

    follow = _followups(ans)
    if follow:
        print("\n" + _c("  可以继续追（输 f1、f2 直接问下一轮）", "36"))
        for n, g in enumerate(follow, 1):
            print(f"   {_c('f' + str(n), '36')} {g}")

    bad = ans.dropped + ans.dropped_inferences
    stat = (f"事实 {len(ans.claims)} · 推论 {len(ans.inferences)} · "
            f"未覆盖 {len(ans.gaps)} · {elapsed:.1f}s")
    if bad:
        stat += f" · 丢弃 {bad}"
    print(_c(f"  ── {stat}", "90"))
    print(_c(f"  {run_id}  输入编号看原文引证  f1 追问  /help 命令", "90"))


def _show_evidence(ans: Answer, evs: list[Evidence], which: str) -> None:
    """展开某条事实的原文片段。

    这是 deeplexity 和普通 AI 搜索唯一实质的差别 —— 所以它必须是最省事的动作：
    敲一个数字，不要敲完整命令。
    """
    if not ans.claims:
        print(_c("  这一轮没有事实可展开", "90"))
        return

    if which in ("a", "all", "o"):
        idx = range(1, len(ans.claims) + 1)
    else:
        try:
            n = int(which)
        except ValueError:
            print(_c(f"  看不懂 {which!r}，输入数字，或 a 展开全部", "33"))
            return
        if not (1 <= n <= len(ans.claims)):
            print(_c(f"  只有 1–{len(ans.claims)} 条", "33"))
            return
        idx = [n]

    for i in idx:
        c = ans.claims[i - 1]
        print()
        print(_c(f"  [{i}] {c.text}", "1"))
        for eid in c.evidence_ids:
            ev = next((e for e in evs if e.evidence_id == eid), None)
            if not ev:
                continue
            print(f"      {ev.final_url or ev.url}{_tier_tag(ev.url)}")
            # 引文本身一定对得上，读者要核的是「对上之后，原文在说这个事吗」。
            # 所以给前后各 200 字，并把命中段反显出来。
            span = _find_quote_span(ev.markdown or "", c.quote or "")
            if span:
                a, b = span
                body = ev.markdown or ""
                ctx = 200
                before = body[max(0, a - ctx):a].replace("\n", " ").strip()
                hit = body[a:b].replace("\n", " ")
                after = body[b:b + ctx].replace("\n", " ").strip()
                print(f"      …{before} " + _c(hit, "7") + f" {after}…")
            elif c.quote:
                print(_c(f"      ⚠ 原文里定位不到这句：{c.quote[:160]}", "33"))


CHAT_HELP = """命令：
  <问题>      直接问，自动带上本会话的上下文
  1 2 3       展开第 N 条事实的引文（前后原文一起给）
  a           展开全部
  f1 f2       追问「可以继续追」里的第 N 条
  /new        开一个新会话（清空上下文）
  /thread     看本会话到现在的全部轮次
  /whoami     本会话的 thread id
  /q          退出
"""


def cmd_chat(args: argparse.Namespace, store: Store) -> int:
    if not getattr(args, "thread", None):
        pass
    thread_id = getattr(args, "thread", None) or f"chat-{_rid()}"

    print(_c("deeplexity chat", "1"))
    print(_c(f"会话 {thread_id}   每个答案都能倒查到原文。", "90"))
    mode = "快速模式（thinking 关）" if getattr(args, "fast", False) else "默认开 thinking"
    print(_c(f"直接输问题回车即可；/q 退出，/help 看命令。{mode}", "90"))
    print()

    last: dict | None = None
    last_kind: str = "none"     # none / answer / self_ref

    # `dp chat "问题"` 直接问第一句再进对话。
    # 之前不支持这个，用户照着 `dp ask` 的肌肉记忆敲 `dp chat "hello"`，
    # 被 argparse 用 "unrecognized arguments" 顶回来 —— 报错对，但不好用。
    prelude = " ".join(getattr(args, "query", None) or []).strip()
    pending: list[str] = [prelude] if prelude else []

    while True:
        try:
            raw = pending.pop(0) if pending else input(
                _c("❯ ", "36") if sys.stdout.isatty() else "> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        line = raw.strip()
        if not line:
            continue

        if line in ("/q", "/quit", "/exit"):
            break
        if line in ("/help", "/h", "?"):
            print()
            print(CHAT_HELP)
            continue
        if line == "/new":
            thread_id = f"chat-{_rid()}"
            last = None
            last_kind = "none"
            print(_c(f"  新会话 {thread_id}", "90"))
            continue
        if line == "/thread":
            if last:
                _render_thread(store, thread_id)
            else:
                print(_c("  这一轮还没问过", "90"))
            continue
        if line in ("/whoami", "/id"):
            print(_c(f"  {thread_id}", "90"))
            continue
        if line.startswith("/"):
            print(_c(f"  未知命令 {line}，输入 /help", "33"))
            continue

        # 追问 chips：f1 指「可以继续追」的第 1 条。
        # 不用裸数字，因为裸数字已经被「展开引文」占了 —— 那个动作是
        # 3 秒内确认一条 fact 的核心路径，不能被追问抢走。
        m = re.fullmatch(r"[fF]\s*(\d+)", line)
        if m:
            if last and last_kind == "answer":
                follow = _followups(last["answer"])
                k = int(m.group(1))
                if 1 <= k <= len(follow):
                    line = follow[k - 1]
                    print(_c(f"  ↪ {line}", "90"))
                else:
                    print(_c(f"  只有 f1–f{len(follow)}", "33"))
                    continue
            else:
                print(_c("  上一轮还没有「可以继续追」的条目", "33"))
                continue

        # 展开引文：纯数字或 a，且上一轮有结果时才当命令理解
        elif line.isdigit() or line.lower() in ("a", "all", "o"):
            if last:
                _show_evidence(last["answer"], last["evidences"], line)
                continue
            if last_kind == "self_ref":
                # 自述没有事实可展开。不提示的话，用户敲 1 会被当成新问题去检索，
                # 白等几十秒还拿回一堆无关结果。
                print(_c("  刚才那条是自述，没有引文可展开。直接接着问就行。", "33"))
                continue

        # ── 真的问一轮 ──
        a = argparse.Namespace(
            query=line,
            thread=thread_id,
            cont=False,
            pick=args.pick,
            flat_pick=False,
            count=args.count,
            workers=args.workers,
            chars=args.chars,
            model=args.model,
            fast_model=args.fast_model,
            max_claims=args.max_claims,
            thinking=not getattr(args, "fast", False),
            fast=getattr(args, "fast", False),
            time=False,
            code=False,
        )
        print()
        wait = "8–15s" if getattr(args, "fast", False) else "20–45s"
        print(_c(f"  ⏳ 检索并思考中（{wait}）… 期间不用输入，完成后敲编号可展开原文", "90"))
        print()
        try:
            r = _run_ask(a, store)
        except KeyboardInterrupt:
            print(_c("  已中断（这一轮作废）", "33"))
            continue
        except Exception as e:
            # 交互模式下别让一个异常把整个会话带走。
            # 打印完整 traceback —— 用户要能直接贴给我看。
            import traceback

            print(_c(f"  这一轮出错：{type(e).__name__}: {e}", "31"))
            print(_c(traceback.format_exc(), "90"))
            continue
        if r is None:
            print(_c("  这一轮没有结果", "33"))
            continue
        if r.get("rejected"):
            print(_c(f"  {r['reason']}，换个问法？", "33"))
            continue
        if r.get("self_ref"):
            print(SELF_INTRO)
            last = None
            last_kind = "self_ref"
            continue

        print()
        _print_answer(r["answer"], r["evidences"],
                      run_id=r["run_id"], elapsed=r["elapsed"], weak=r["weak_pool"],
                      median_rel=r["rec"].get("median_relevance"),
                      grade=r.get("grade", ""))
        print()
        last = r
        last_kind = "answer"

    print(_c("bye", "90"))
    return 0


def _render_thread(store: Store, thread_id: str) -> None:
    recs = store.thread(thread_id, limit=1000)
    print(_c(f"\n  会话 {thread_id}  共 {len(recs)} 轮", "1"))
    for i, r in enumerate(recs, 1):
        ans = r.get("answer") or {}
        print(f"  [{i}] {r.get('query','')}")
        print(_c(f"      {len(ans.get('claims') or [])} 事实 · "
                 f"{len(ans.get('inferences') or [])} 推论 · {r.get('elapsed_s',0)}s", "90"))


# ---------------- thread ----------------

def cmd_thread(args: argparse.Namespace, store: Store) -> int:
    tid = args.thread_id or store.last_thread()
    if not tid:
        print("还没有任何线程记录")
        return 0
    recs = store.thread(tid, limit=1000)
    if not recs:
        print(f"没有找到线程 {tid}")
        return 1
    if args.json:
        print(json.dumps(recs, ensure_ascii=False, indent=1))
        return 0

    print(f"线程 {tid}  共 {len(recs)} 轮")
    print("=" * 68)
    for i, r in enumerate(recs, 1):
        a = r.get("answer") or {}
        print(f"\n[{i}] {r.get('query','')}")
        print(f"    {len(a.get('claims') or [])} 事实 · "
              f"{len(a.get('inferences') or [])} 推论 · "
              f"{len(a.get('gaps') or [])} 未覆盖 · {r.get('elapsed_s',0)}s")
        for c in (a.get("claims") or [])[:3]:
            print(f"    · {(c.get('text') or '')[:76]}")
    return 0


# ---------------- log ----------------

def cmd_log(args: argparse.Namespace, store: Store) -> int:
    """列出历史问答。默认倒序（最新的在上）。"""
    recs = store.journal(limit=10_000)
    if not recs:
        print("还没有任何问答记录")
        return 0

    if args.grep:
        kw = args.grep.lower()
        recs = [r for r in recs if kw in (r.get("query") or "").lower()
                or kw in (r.get("rewritten") or "").lower()]
        if not recs:
            print(f"没有匹配「{args.grep}」的记录")
            return 0

    recs = recs[::-1]  # 最新在上
    if args.n:
        recs = recs[: args.n]

    if args.json:
        print(json.dumps(recs, ensure_ascii=False, indent=1))
        return 0

    for r in recs:
        ans = r.get("answer") or {}
        n_claim = len(ans.get("claims") or [])
        n_inf = len(ans.get("inferences") or [])
        n_gap = len(ans.get("gaps") or [])
        ok = n_claim > 0

        ts = (r.get("ts") or "")[:19].replace("T", " ")
        mark = "✓" if ok else "✗"
        print(f"{mark} {ts}  {r.get('run_id','')}")
        print(f"   {r.get('query','')}")
        bits = [f"事实 {n_claim}", f"推论 {n_inf}", f"gaps {n_gap}"]
        d = ans.get("dropped", 0)
        if d:
            bits.append(f"丢弃 {d}")
        # 池级三档：老记录没有这个字段，从旧的布尔推回来，不假装当时就有
        grade = r.get("pool_grade")
        if not grade:
            grade = "weak" if r.get("weak_evidence_pool") else ""
        if grade == "none":
            bits.append("✗ 无对题材料")
        elif grade == "weak":
            bits.append("⚠ 候选线索")
        bits.append(f"{r.get('elapsed_s', 0)}s")
        print(f"   {'  ·  '.join(bits)}")
        if args.verbose:
            ev = r.get("evidence") or []
            print(f"   取材 {len(ev)} 篇  候选 {r.get('n_candidates', 0)}")
            for e in ev:
                print(f"     {e.get('status')} {e.get('url','')[:80]}")
            sel = r.get("selected") or []
            from urllib.parse import urlparse
            sites = {urlparse(c.get("url") or "").netloc.replace("www.", "") for c in sel}
            print(f"   来源域名 {len(sites)}: {', '.join(sorted(sites))}")
        print()

    print(f"共 {len(recs)} 条" + ("（已过滤）" if args.grep else ""))
    return 0


# ---------------- stats ----------------

def cmd_stats(args: argparse.Namespace, store: Store) -> int:
    n_ev = store.evidence_count()
    j = store.journal(limit=10_000)
    total_chars = 0
    for f in store.evidence_dir.glob("*.md"):
        total_chars += f.stat().st_size
    print(f"数据目录   {store.root}")
    print(f"证据        {n_ev} 篇，{total_chars / 1024 / 1024:.2f} MB")
    print(f"问答记录    {len(j)} 条")

    # 池级三档分布。只统计 2026-12-06 之后带 pool_grade 的记录 ——
    # 更早的用的是旧相关性口径，混进来会让这个比例失去意义。
    graded = [r for r in j if r.get("pool_grade")]
    if graded:
        from collections import Counter

        c = Counter(r["pool_grade"] for r in graded)
        n = len(graded)
        print(f"证据池      ok {c['ok']}（{c['ok'] / n:.0%}）"
              f" · weak {c['weak']}（{c['weak'] / n:.0%}）"
              f" · none {c['none']}（{c['none'] / n:.0%}）"
              f"   [按新口径的 {n} 条]")

    jf = store.root / "judge.jsonl"
    if jf.exists():
        rows = []
        for line in jf.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        if rows:
            from collections import Counter

            by_model: dict[str, Counter] = {}
            for r in rows:
                by_model.setdefault(r.get("judge_model", "?"), Counter())[r.get("grade", "?")] += 1
            for m, cnt in by_model.items():
                tot = sum(cnt.values())
                parts = " · ".join(f"{g} {cnt[g]}（{cnt[g] / tot:.0%}）"
                                   for g in ("直接回答", "部分回答", "回避") if cnt[g])
                print(f"判分        {m}  {parts}")

    print(f"key         {key_hint()}")
    if j:
        last = j[-1]
        print(f"最近一次    {last.get('ts','')}  {last.get('query','')[:50]}")
    return 0


# ---------------- main ----------------

def cmd_mcp(args: argparse.Namespace, store: Store) -> int:
    """把内核作为 MCP server 暴露给 agent（stdio，一行一条 JSON-RPC）。"""
    from .mcp_server import serve

    return serve()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dp",
        description="deeplexity — 可检查的检索内核",
    )
    p.add_argument("--version", action="version", version=f"deeplexity {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="只出候选，不抓正文")
    s.add_argument("query")
    s.add_argument("--count", type=int, default=20, help="每路取多少条（上限 50）")
    s.add_argument("--limit", type=int, default=15, help="输出前多少条")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--time", action="store_true", help="追加时间约束路径")
    s.add_argument("--code", action="store_true", help="追加代码/文档站路径")
    s.add_argument("--json", action="store_true")
    s.add_argument("--save", action="store_true", help="把候选原始数据落盘")
    s.set_defaults(func=cmd_search)

    f = sub.add_parser("fetch", help="抓一页并存证")
    f.add_argument("url")
    f.add_argument("--show", action="store_true", help="打印正文")
    f.add_argument("--json", action="store_true")
    f.set_defaults(func=cmd_fetch)

    a = sub.add_parser("ask", help="全链路问答")
    a.add_argument("query")
    a.add_argument("-c", "--continue", action="store_true", dest="cont",
                   help="接上一次的线程追问（带上历史上下文）")
    a.add_argument("--thread", default=None,
                   help="接指定线程追问；给新名字则开一条新线程")
    a.add_argument("--pick", type=int, default=6, help="抓取并喂给模型的篇数")
    a.add_argument("--flat-pick", action="store_true", dest="flat_pick",
                   help="按排名直取（默认按域名轮转，保证来源多样性）")
    a.add_argument("--count", type=int, default=20)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--chars", type=int, default=2500, help="单篇喂模型的字符上限")
    a.add_argument("--model", default=DEFAULT_CHAT_MODEL, help="生成模型")
    a.add_argument("--fast-model", default=DEFAULT_CHAT_MODEL, help="改写模型")
    a.add_argument("--max-claims", type=int, default=16, dest="max_claims",
                   help="断言数上限，超出按信息密度截断")
    a.add_argument("--fast", action="store_true", dest="fast",
                   help="关掉 thinking，更快但更浅（默认开 thinking）")
    a.add_argument("--thinking", action="store_true", dest="thinking",
                   help="兼容旧用法：thinking 现在默认就开")
    a.add_argument("--time", action="store_true")
    a.add_argument("--code", action="store_true")
    a.set_defaults(func=cmd_ask)

    v = sub.add_parser("verify", help="重放校验某次问答的证据链")
    v.add_argument("run_id")
    v.set_defaults(func=cmd_verify)

    w = sub.add_parser("why", help="看某条事实的引文在原文里的前后文")
    w.add_argument("n", type=int, help="事实编号（从 1 开始）")
    w.add_argument("--run", dest="run_id", default=None, help="默认最近一次问答")
    w.add_argument("--context", type=int, default=300,
                   help="引文前后各取多少字（默认 300）")
    w.set_defaults(func=cmd_why)

    ch = sub.add_parser("chat", help="交互式对话框（连续追问）")
    ch.add_argument("query", nargs="*", help="可选：直接问第一句，然后进入对话")
    ch.add_argument("--thread", default=None, help="续一个已有会话；不给则新建")
    ch.add_argument("--pick", type=int, default=6)
    ch.add_argument("--count", type=int, default=20)
    ch.add_argument("--workers", type=int, default=6)
    ch.add_argument("--chars", type=int, default=2500)
    ch.add_argument("--model", default=DEFAULT_CHAT_MODEL)
    ch.add_argument("--fast-model", default=DEFAULT_CHAT_MODEL)
    ch.add_argument("--max-claims", type=int, default=16, dest="max_claims")
    ch.add_argument("--fast", action="store_true", dest="fast",
                    help="关掉 thinking（默认开，质量优先）")
    ch.set_defaults(func=cmd_chat)

    th = sub.add_parser("thread", help="看一条线程的全部问答")
    th.add_argument("thread_id", nargs="?", default=None,
                    help="不给则看最近一条")
    th.add_argument("--json", action="store_true")
    th.set_defaults(func=cmd_thread)

    lg = sub.add_parser("log", help="列出历史问答")
    lg.add_argument("-n", type=int, default=20, help="显示多少条（默认 20）")
    lg.add_argument("--grep", default="", help="按问题关键词过滤")
    lg.add_argument("--json", action="store_true")
    lg.add_argument("-v", "--verbose", action="store_true", dest="verbose",
                   help="显示取材来源")
    lg.set_defaults(func=cmd_log)

    st = sub.add_parser("stats", help="看看库里有什么")
    st.set_defaults(func=cmd_stats)

    m = sub.add_parser("mcp", help="以 MCP server（stdio）运行，供 agent 调用")
    m.set_defaults(func=cmd_mcp)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = Store()
    try:
        return int(args.func(args, store) or 0)
    except KeyboardInterrupt:
        _p("中断")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
