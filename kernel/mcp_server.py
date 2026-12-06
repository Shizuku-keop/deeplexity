"""MCP server：把内核的四个动作暴露给 agent。

    search / fetch / ask / verify

协议走 stdio，一行一条 JSON-RPC 2.0 消息。刻意不依赖官方 mcp 包 ——
这个项目的卖点是「少一层黑箱」，服务端只有一个转发层，就不要再引一个框架。

启动：
    ./dp mcp
或：
    python3 -m kernel.mcp_server
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlparse

from . import __version__
from .cli import _followups, _query_problem, _run_ask
from .fetch import fetch_one
from .gens import quote_matches
from .independence import claim_independent_count, source_summary
from .models import Candidate
from .retrieve import build_paths, merge_and_score, recall
from .store import Store

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
LATEST_PROTOCOL = PROTOCOL_VERSIONS[0]

TOOLS = [
    {
        "name": "search",
        "description": (
            "只做检索，返回候选页面（标题/URL/摘要/相关性/来源层级），不抓正文。"
            "适合先看市面上有什么，再决定取哪几篇。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索词"},
                "count": {"type": "integer", "default": 20,
                          "minimum": 1, "maximum": 50,
                          "description": "每路召回多少条"},
                "limit": {"type": "integer", "default": 10,
                          "minimum": 1, "maximum": 50,
                          "description": "返回前多少条"},
                "time": {"type": "boolean", "default": False,
                         "description": "追加时间约束检索路径"},
                "code": {"type": "boolean", "default": False,
                         "description": "追加代码/文档站检索路径"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch",
        "description": (
            "抓取一个 URL 的正文并存证（sha256 内容寻址），返回 evidence_id。"
            "evidence_id 可被 verify 用来重放。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "要抓取的 URL"},
                "max_chars": {"type": "integer", "default": 6000,
                              "minimum": 200, "maximum": 8000,
                              "description": "返回正文的字符上限"},
            },
            "required": ["url"],
        },
    },
    {
        "name": "ask",
        "description": (
            "全链路问答：改写 → 多路召回 → 抓正文 → 结构化生成 → 逐条校验。"
            "返回 verdict、claims（每条带逐字 quote 与证据 id）、inferences、"
            "gaps、证据体检和 run_id。资料不足时会明确拒绝而不是编答案。"
            "耗时通常 20–90 秒。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "pick": {"type": "integer", "default": 6, "minimum": 1, "maximum": 12,
                         "description": "抓取并喂给模型的篇数"},
                "count": {"type": "integer", "default": 20, "minimum": 1, "maximum": 50},
                "max_claims": {"type": "integer", "default": 16, "minimum": 1,
                               "maximum": 40},
                "model": {"type": "string", "default": "deepseek-flash"},
                "fast": {"type": "boolean", "default": False,
                         "description": "关掉 thinking；更快但更浅"},
                "time": {"type": "boolean", "default": False},
                "code": {"type": "boolean", "default": False},
            },
            "required": ["query"],
        },
    },
    {
        "name": "verify",
        "description": (
            "重放一次问答的证据链：逐条检查 claim 的 quote 是否仍能在原始正文里"
            "逐字找到，并检查推论的前提是否仍然成立。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "ask 返回的 run_id"},
            },
            "required": ["run_id"],
        },
    },
]


# ---------------- 工具实现 ----------------

def _need_str(args: dict, key: str) -> str:
    v = args.get(key)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"缺少字符串参数 {key!r}")
    return v.strip()


def _int(args: dict, key: str, default: int, lo: int, hi: int) -> int:
    try:
        v = int(args.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"参数 {key!r} 必须是整数")
    return max(lo, min(hi, v))


def tool_search(args: dict, store: Store) -> dict:
    q = _need_str(args, "query")
    bad = _query_problem(q)
    if bad:
        raise ValueError(bad)
    count = _int(args, "count", 20, 1, 50)
    limit = _int(args, "limit", 10, 1, 50)
    paths = build_paths(q, rewritten=None, english=None,
                        time_intent=bool(args.get("time")),
                        code_intent=bool(args.get("code")))
    cands, diag = recall(paths, count=count, workers=4)
    ranked = merge_and_score(cands, query=q)

    def row(c: Candidate) -> dict:
        return {
            "url": c.url,
            "title": c.title,
            "snippet": c.snippet,
            "score": round(c.score, 3),
            "tier": c.tier,
            "relevance": round(c.relevance, 3),
            "date": c.date,
            "paths_hit": c.paths_hit,
        }

    return {
        "query": q,
        "n_candidates": len(ranked),
        "results": [row(c) for c in ranked[:limit]],
        "paths": [{"path": d.get("path", ""), "n": d.get("n", 0),
                   "error": d.get("error")} for d in diag],
    }


def tool_fetch(args: dict, store: Store) -> dict:
    url = _need_str(args, "url")
    if urlparse(url).scheme.lower() not in ("http", "https"):
        raise ValueError("url 必须是 http/https")
    max_chars = _int(args, "max_chars", 6000, 200, 8000)
    ev = fetch_one(url)
    _, created = store.put_evidence(ev)
    md = ev.markdown or ""
    return {
        "evidence_id": ev.evidence_id,
        "url": ev.url,
        "final_url": ev.final_url,
        "http_status": ev.http_status,
        "title": ev.title,
        "publish_date": ev.publish_date,
        "fetched_at": ev.fetched_at,
        "chars": len(md),
        "truncated": ev.truncated,
        "error": ev.error,
        "created": created,
        "markdown": md[:max_chars],
        "markdown_clipped": len(md) > max_chars,
    }


def _ask_args(args: dict) -> SimpleNamespace:
    q = _need_str(args, "query")
    bad = _query_problem(q)
    if bad:
        raise ValueError(bad)
    model = args.get("model") or "deepseek-flash"
    if not isinstance(model, str):
        raise ValueError("参数 'model' 必须是字符串")
    return SimpleNamespace(
        query=q,
        cont=False,
        thread=None,
        pick=_int(args, "pick", 6, 1, 12),
        flat_pick=False,
        count=_int(args, "count", 20, 1, 50),
        workers=6,
        chars=2500,
        model=model,
        fast_model=model,
        max_claims=_int(args, "max_claims", 16, 1, 40),
        fast=bool(args.get("fast")),
        time=bool(args.get("time")),
        code=bool(args.get("code")),
    )


def tool_ask(args: dict, store: Store) -> dict:
    ns = _ask_args(args)
    r = _run_ask(ns, store)
    if r is None:
        raise RuntimeError("没有任何可用正文，无法生成答案")
    if r.get("rejected"):
        raise ValueError(r.get("reason") or "查询被拒绝")
    if r.get("self_ref"):
        raise ValueError("这是对系统自身的提问，请用 dp 命令行查看自述")

    rec = r["rec"]
    ans = r["answer"]
    evidences = r.get("evidences") or []
    src = {e.evidence_id: e for e in evidences}

    def claim_row(n: int, c) -> dict:
        ids = list(c.evidence_ids or [])
        return {
            "n": n,
            "text": c.text,
            "quote": c.quote,
            "verified": c.verified,
            "evidence_ids": ids,
            "sources": [{
                "url": getattr(src.get(eid), "final_url", "") or getattr(src.get(eid), "url", ""),
                "title": getattr(src.get(eid), "title", ""),
            } for eid in ids],
            "evidence_relevance": c.evidence_relevance,
            "claim_relevance": c.claim_relevance,
            "independent_sources": claim_independent_count(ids, evidences),
        }

    return {
        "run_id": r["run_id"],
        "query": ans.query or rec.get("query", ""),
        "verdict": ans.verdict,
        "claims": [claim_row(i, c) for i, c in enumerate(ans.claims, 1)],
        "inferences": [{"text": i.text, "from_claims": i.from_claims,
                        "verified": i.verified} for i in ans.inferences],
        "gaps": ans.gaps,
        "followups": _followups(ans),
        "pool_grade": rec.get("pool_grade") or ("weak" if rec.get("weak_evidence_pool") else "ok"),
        "median_relevance": rec.get("median_relevance"),
        "evidence_health": source_summary(evidences),
        "evidence": [{
            "evidence_id": e.evidence_id,
            "url": e.final_url or e.url,
            "title": e.title,
            "chars": len(e.markdown or ""),
            "truncated": e.truncated,
            "relevance": round(getattr(e, "relevance", 0.0), 3),
        } for e in evidences],
        "dropped": ans.dropped,
        "dropped_truncated": ans.dropped_truncated,
        "dropped_translated": ans.dropped_translated,
        "dropped_inferences": ans.dropped_inferences,
        "truncated": ans.truncated,
        "elapsed_s": round(float(r["elapsed"]), 2),
        "model": ans.model,
    }


def tool_verify(args: dict, store: Store) -> dict:
    run_id = _need_str(args, "run_id")
    rec = store.find_journal(run_id)
    if not rec:
        raise ValueError(f"找不到 run_id：{run_id}")

    claims = (rec.get("answer") or {}).get("claims") or []
    rows = []
    alive: set[int] = set()
    for i, c in enumerate(claims, 1):
        ok = False
        detail = ""
        for eid in c.get("evidence_ids") or []:
            ev = store.get_evidence(eid)
            if ev is None:
                detail = "证据不在库中"
                continue
            if quote_matches(c.get("quote") or "", ev.markdown or ""):
                ok = True
                detail = ev.final_url or ev.url
                break
            detail = f"quote 不在 {str(eid)[:8]}… 中"
        if ok:
            alive.add(i)
        rows.append({"n": i, "text": c.get("text", ""), "ok": ok,
                     "source": detail, "quote": c.get("quote", "")})

    inferences = (rec.get("answer") or {}).get("inferences") or []
    inf_rows = []
    for inf in inferences:
        src = inf.get("from_claims") or []
        missing = [i for i in src if i not in alive]
        inf_rows.append({
            "text": inf.get("text", ""),
            "from_claims": src,
            "ok": not missing,
            "missing": missing,
        })

    return {
        "run_id": run_id,
        "query": rec.get("query", ""),
        "claims": rows,
        "claims_ok": len(alive),
        "claims_total": len(claims),
        "inferences": inf_rows,
        "inferences_ok": sum(1 for r in inf_rows if r["ok"]),
        "inferences_total": len(inf_rows),
        "ok": len(alive) == len(claims) and all(r["ok"] for r in inf_rows),
    }


HANDLERS = {
    "search": tool_search,
    "fetch": tool_fetch,
    "ask": tool_ask,
    "verify": tool_verify,
}


# ---------------- JSON-RPC ----------------

def _send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _result(msg_id: Any, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error(msg_id: Any, code: int, message: str, data: Any = None) -> dict:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


def handle(msg: dict, store: Store) -> dict | None:
    method = msg.get("method")
    msg_id = msg.get("id")
    is_notification = "id" not in msg
    params = msg.get("params") or {}

    if method == "initialize":
        requested = params.get("protocolVersion") if isinstance(params, dict) else None
        version = requested if requested in PROTOCOL_VERSIONS else LATEST_PROTOCOL
        return _result(msg_id, {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "deeplexity", "version": __version__},
            "instructions": (
                "deeplexity 是可审计的检索内核。search 只给候选；ask 给答案，"
                "每条 claim 都带能在原文里逐字找到的 quote；verify 可重放任意 run_id。"
                "资料不足时它会明确说没有材料，请把 gaps 原样转述给用户。"
            ),
        })

    if is_notification:
        # initialized / cancelled / progress 等通知不需要回包
        return None

    if method == "ping":
        return _result(msg_id, {})

    if method == "tools/list":
        return _result(msg_id, {"tools": TOOLS})

    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name not in HANDLERS:
            return _result(msg_id, {
                "content": [{"type": "text", "text": f"未知工具：{name}"}],
                "isError": True,
            })
        if not isinstance(args, dict):
            return _result(msg_id, {
                "content": [{"type": "text", "text": "arguments 必须是对象"}],
                "isError": True,
            })
        try:
            out = HANDLERS[name](args, store)
        except (ValueError, RuntimeError) as e:
            return _result(msg_id, {
                "content": [{"type": "text", "text": str(e)}],
                "isError": True,
            })
        except Exception as e:  # noqa: BLE001
            if os.environ.get("DEEPLEXITY_MCP_DEBUG"):
                traceback.print_exc(file=sys.stderr)
            return _result(msg_id, {
                "content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}],
                "isError": True,
            })
        return _result(msg_id, {
            "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=1)}],
            "isError": False,
        })

    if method in ("resources/list", "prompts/list"):
        return _result(msg_id, {method.split("/")[0]: []})

    return _error(msg_id, -32601, f"method not found: {method}")


def _serve_loop(store: Store) -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as e:
            _send(_error(None, -32700, f"parse error: {e}"))
            continue
        if isinstance(msg, list):
            for m in msg:
                if isinstance(m, dict):
                    resp = handle(m, store)
                    if resp is not None:
                        _send(resp)
            continue
        if not isinstance(msg, dict):
            _send(_error(None, -32600, "invalid request"))
            continue
        resp = handle(msg, store)
        if resp is not None:
            _send(resp)


def serve() -> int:
    try:
        _serve_loop(Store())
    except BrokenPipeError:
        # 客户端先断开（编辑器重启、管道被 head 截断）时安静退出，
        # 不要往已经关掉的 stdout 上再刷一层 traceback。
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    return 0


def main(argv: list[str] | None = None) -> int:
    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
