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
import secrets
import sys
import time
from pathlib import Path

from . import __version__
from .config import DEFAULT_CHAT_MODEL, key_hint
from .fetch import fetch_many, fetch_one
from .gens import build_history, rewrite_query, synthesize, _norm_for_match
from .models import Answer, Evidence
from .retrieve import (build_paths, is_primary_source, merge_and_score,
                       pick_diverse, recall, summarize_scores)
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
    ranked = merge_and_score(cands, query=q)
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

def cmd_ask(args: argparse.Namespace, store: Store) -> int:
    run_id = _rid()
    t0 = time.time()
    q = args.query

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
    ranked = merge_and_score(cands, query=q)
    timings["recall"] = round(time.time() - t, 2)
    for d in diag:
        err = f"  ✗ {d['error']}" if d["error"] else ""
        _p(f"      {d['n']:>2} 条  {d['path'][:66]}{err}")

    # 按来源多样性取，而不是直接取前 N —— 同域 5 篇讲同一件事不如 5 个域名各讲一面
    selected = ranked[: args.pick] if args.flat_pick else pick_diverse(ranked, args.pick)
    if not selected:
        _p("      没有任何候选，终止")
        return 2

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

    usable = [e for e in evidences if e.http_status == 200 and len(e.markdown) > 80]
    if not usable:
        _p("      没有可用正文，终止")
        return 2

    # ── 取数后：整体相关性够不够？ ──
    # 相关性闸门只拦「单篇明显不对题」。但如果 6 篇全是勉强沾边的，
    # 生成层仍会硬抽断言，产出「技术上可溯源、但没回答问题」的东西。
    # 这里做一次整体检查，不够就在 gaps 顶部说实话。
    from .retrieve import RELEVANCE_HINT, relevance as _rel
    rel_by_url = {c.url: getattr(c, "relevance", 0.0) for c in selected}
    rels = sorted(rel_by_url.get(u, _rel(q, u)) for u in (e.url for e in usable))
    med_rel = rels[len(rels) // 2] if rels else 0.0
    timings["median_relevance"] = round(med_rel, 3)
    weak_pool = med_rel < RELEVANCE_HINT
    if weak_pool:
        _p(f"      ! 取回材料相关性偏低（中位数 {med_rel:.2f}），答案可能不对题")

    t = time.time()
    _p(f"[4/4] 结构化生成（{args.model}）")
    answer = synthesize(q, usable, model=args.model, per_item_chars=args.chars,
                        thinking=args.thinking, max_claims=args.max_claims,
                        history=history)
    timings["synthesize"] = round(time.time() - t, 2)
    _p(f"      用时 {timings['synthesize']}s")
    answer.query = q

    if weak_pool:
        # 放在 gaps 最前面：读者第一眼就该知道这次的证据池是坏的。
        answer.gaps.insert(0, (
            f"本次取回的 {len(usable)} 篇材料与问题的平均相关性只有 {med_rel:.2f}"
            f"（阈值 {RELEVANCE_HINT}），很可能没有一篇真正在讲这个问题的答案。"
            "答案可以当线索看，不能当结论用；建议换更具体的问法，或直接提供材料。"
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
        "evidence": [{"evidence_id": e.evidence_id, "url": e.url, "status": e.http_status,
                      "chars": len(e.markdown)} for e in usable],
        "answer": answer.to_dict(),
        "elapsed_s": round(elapsed, 2),
        "timings": timings,
        "model": args.model,
    }
    store.append_journal(rec)

    _render_answer(answer, usable, run_id=run_id, elapsed=elapsed, ranked=len(ranked))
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


def _render_answer(ans: Answer, evs: list[Evidence], *, run_id: str, elapsed: float,
                   ranked: int) -> None:
    print()
    print(f"问题：{ans.query}")
    print("=" * 72)

    if not ans.claims:
        print("（没有一条断言通过证据校验）")
    for i, c in enumerate(ans.claims, 1):
        print(f"[{i}] {c.text}")
        for eid in c.evidence_ids:
            ev = next((e for e in evs if e.evidence_id == eid), None)
            if ev:
                print(f"     ↳ {ev.final_url or ev.url}{_tier_tag(ev.url)}")

    if ans.inferences:
        print()
        print("推论（由上面的事实推出，不是原文逐字写的）：")
        for inf in ans.inferences:
            src = "".join(f"[{i}]" for i in inf.from_claims)
            print(f"  ~ {inf.text}")
            print(f"     ⇐ 依据 {src}")

    if ans.gaps:
        print("\n资料未覆盖：")
        for g in ans.gaps:
            print(f"  · {g}")

    print("-" * 72)
    extra = f"，{ans.truncated} 条因超出上限被截断" if ans.truncated else ""
    cut = f"（其中 {ans.dropped_truncated} 条是证据截断，非幻觉）" if ans.dropped_truncated else ""
    print(f"事实 {len(ans.claims)} 条通过校验，{ans.dropped} 条因挂不上证据被丢弃{cut}{extra}")
    if ans.inferences or ans.dropped_inferences:
        print(f"推论 {len(ans.inferences)} 条成立，{ans.dropped_inferences} 条因前提失效被丢弃")
    print(f"候选 {ranked} → 取材 {len(evs)} 篇，总耗时 {elapsed:.1f}s")
    print(f"journal: {run_id}   （dp verify {run_id} 可重放校验）")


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
            if _norm_for_match(quote) and _norm_for_match(quote) in _norm_for_match(ev.markdown):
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
    print(f"key         {key_hint()}")
    if j:
        last = j[-1]
        print(f"最近一次    {last.get('ts','')}  {last.get('query','')[:50]}")
    return 0


# ---------------- main ----------------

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
    a.add_argument("--thinking", action="store_true",
                   help="生成时启用 thinking（更慢更细致，默认关）")
    a.add_argument("--time", action="store_true")
    a.add_argument("--code", action="store_true")
    a.set_defaults(func=cmd_ask)

    v = sub.add_parser("verify", help="重放校验某次问答的证据链")
    v.add_argument("run_id")
    v.set_defaults(func=cmd_verify)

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
