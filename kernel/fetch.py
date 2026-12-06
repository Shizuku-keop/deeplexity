"""取数层：正文自取，绝不省这一步。

Fetch 是整个底座的地基，也是最容易被优化掉的一步——多抓一次就多一次延迟、
多一份失败率。但它是唯一能产出 Evidence 的环节，砍掉它可检查性就不存在了。

重试策略来自实测：4xx 直接放弃（403/404 重试没有意义，只会拖长尾延迟），
只对 408/429/5xx 做指数退避。Fetch 本身 0.13–0.15s，瓶颈在目标站点。
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Iterable

import requests

from .config import BASE_URL, resolve_api_key
from .models import Evidence
from .store import now_iso

RETRYABLE = {408, 429, 500, 502, 503, 504}
MAX_CHARS = 8_000  # 单篇正文上限；截断要记进 Evidence，否则重放对不上

# 反爬占位页 / 前端渲染空壳。这些页面返回 200，正文却是「AI 正在深度思考中」
# 「请开启 JavaScript」「Just a moment...」—— 它们能通过子串校验，
# 于是「页面停留在『AI正在深度思考中』的提示状态」会变成一条 verified=true 的事实。
# 实测出处：搜「高二物理作业本第三题答案」时 zujuan.xkw.com 就是这么进来的。
#
# 判定要保守：只在正文**很短**且命中提示语时才算占位，
# 否则一篇正经文章里引用了一句「请开启 JavaScript」也会被误杀。
_PLACEHOLDER_HINTS = (
    "ai正在深度思考", "ai 正在深度思考", "ai正在分析您的需求", "ai 正在分析您的需求",
    "正在加载中", "请稍候", "页面加载中",
    "just a moment", "checking your browser", "enable javascript",
    "please enable javascript", "请开启 javascript", "请启用 javascript",
    "即可继续访问", "access denied", "attention required",
    "are you a robot", "verify you are human", "请完成安全验证", "滑动验证",
    "该内容已被删除", "页面不存在", "404 not found",
)
PLACEHOLDER_MAX_CHARS = 1_500


def placeholder_reason(markdown: str) -> str | None:
    """是不是反爬占位页 / 空壳页。返回命中的提示语，正常正文返回 None。"""
    body = (markdown or "").strip()
    if len(body) > PLACEHOLDER_MAX_CHARS:
        return None
    low = body.lower()
    for hint in _PLACEHOLDER_HINTS:
        if hint in low:
            return hint
    return None


def _post_fetch(url: str, *, timeout: float, session: requests.Session | None) -> requests.Response:
    key = resolve_api_key()
    http = session or requests
    return http.post(
        f"{BASE_URL}/v1/tools/fetch",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"url": url},
        timeout=(5.0, timeout),  # (连接, 读取)
    )


def fetch_one(
    url: str,
    *,
    timeout: float = 6.0,
    max_attempts: int = 2,
    max_chars: int = MAX_CHARS,
    publish_date: str | None = None,
    session: requests.Session | None = None,
    budget: float = 12.0,
) -> Evidence:
    """抓一页。失败也返回 Evidence（带 http_status / error），因为失败也是数据。

    预算为什么这么紧：原来是 4 次 × 20s 超时 + 7.5s 退避 = 最坏 87.5s，
    远超整段 45s 的截止线。实测一次「DeepSeek V4 上下文长度」，
    6 篇里 5 篇都在几秒内回来了，只有 developer.cloud.tencent.cn 一篇挂住，
    整条流水线陪它等满 45 秒，最后这篇还是被丢掉——**白等 40 秒，一篇没多拿**。

    现在：单 URL 总预算 budget（默认 14s），到点就认输。
    「够用就走」比「等齐再走」重要得多：5 篇材料已经能答，第 6 篇不值 40 秒。
    """
    started = time.time()
    last_err: str | None = None
    for attempt in range(1, max_attempts + 1):
        if time.time() - started > budget:
            last_err = last_err or f"budget {budget:.0f}s exceeded"
            break
        try:
            resp = _post_fetch(url, timeout=timeout, session=session)
            code = resp.status_code
            if code == 200:
                body = resp.json()
                content = body.get("content") or ""
                title = body.get("title") or ""
                truncated = len(content) > max_chars
                if truncated:
                    # 保留开头：大多数文档的结论在前三分之一
                    content = content[:max_chars]
                md = content if content.strip() else f"(空正文：{title})"
                return Evidence.build(
                    url=url,
                    final_url=body.get("final_url") or url,
                    fetched_at=now_iso(),
                    http_status=200,
                    markdown=md,
                    title=title,
                    publish_date=publish_date,
                    truncated=truncated,
                )
            if code not in RETRYABLE:
                # 4xx 直接放弃
                return Evidence.build(
                    url=url,
                    final_url=url,
                    fetched_at=now_iso(),
                    http_status=code,
                    markdown=f"(抓取失败 HTTP {code})",
                    publish_date=publish_date,
                    error=f"HTTP {code}",
                )
            last_err = f"HTTP {code}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"[:200]

        if attempt < max_attempts:
            left = budget - (time.time() - started)
            if left <= 0.6:
                break
            time.sleep(min(0.5 * (2 ** (attempt - 1)), 2.0, left - 0.5))

    return Evidence.build(
        url=url,
        final_url=url,
        fetched_at=now_iso(),
        http_status=0,
        markdown=f"(抓取失败：{last_err})",
        publish_date=publish_date,
        error=last_err,
    )


def fetch_many(
    urls: Iterable[str],
    *,
    workers: int = 6,
    timeout: float = 6.0,
    max_chars: int = MAX_CHARS,
    publish_dates: dict[str, str | None] | None = None,
    deadline: float = 18.0,
    enough: int | None = None,
    soft_deadline: float = 9.0,
) -> list[Evidence]:
    """并发抓取。上限 6：不在别人的服务器上制造压力，也为了失败时能干净降级。

    两段式预算 —— 这是被实测逼出来的：

      软截止 soft_deadline（默认 10s）：到点先看手里有多少。
        够 enough（默认 ceil(总数×0.8)，至少 4 篇）→ 立刻返回，不等剩下的。
      硬截止 deadline（默认 30s）：还不够就继续等，到点认输。

    为什么不能只有硬截止：实测「DeepSeek V4 上下文长度」那次，
    6 篇里 5 篇都在 5 秒内回来了，只有一篇挂住，整条流水线陪它等满 45 秒。
    那 5 篇已经足够回答问题了，多等 40 秒换不来任何东西。

    deadline 还是要保留：requests 的 timeout 只管单次读写，慢速滴流的站点
    能远超总时长（曾把一条流水线拖到 84 秒）。
    """
    urls = [u for u in dict.fromkeys(urls) if u]
    if not urls:
        return []

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
    session.mount("https://", adapter)

    dates = publish_dates or {}
    # 一半就够（至少 3 篇）。实测 btrfs 那条：6 篇里 3 篇是死站
    # （lkml.org 两个 status=0、ACM 一个 404），另外 3 篇几秒就回来了。
    # 但门槛设成 4，于是又等了 7 秒 —— 等的是注定失败的站，白等。
    # 半数到齐就走；剩下的在硬截止里继续等，不影响已经拿到的。
    need = enough if enough is not None else max(3, (len(urls) + 1) // 2)
    need = min(need, len(urls))
    pool = ThreadPoolExecutor(max_workers=max(1, min(workers, len(urls))))
    futures = {
        pool.submit(
            fetch_one,
            u,
            timeout=timeout,
            max_chars=max_chars,
            publish_date=dates.get(u),
            session=session,
        ): u
        for u in urls
    }

    # 第一段：软截止。够用就走。
    done, pending = wait(set(futures), timeout=min(soft_deadline, deadline))
    got_ok = sum(1 for f in done if f.done() and not f.exception()
                 and getattr(f.result(), "http_status", 0) == 200)

    # 第二段：不够才继续等，最多到硬截止。
    if got_ok < need and pending:
        more_done, pending = wait(pending, timeout=max(0.0, deadline - soft_deadline))
        done |= more_done

    out: list[Evidence] = []
    for f in done:
        try:
            out.append(f.result())
        except Exception as e:  # 理论上 fetch_one 不抛，兜底
            u = futures[f]
            out.append(
                Evidence.build(
                    url=u,
                    final_url=u,
                    fetched_at=now_iso(),
                    http_status=0,
                    markdown=f"(抓取异常：{e})",
                    publish_date=dates.get(u),
                    error=f"{type(e).__name__}: {e}"[:200],
                )
            )
    for f in pending:
        f.cancel()
        u = futures[f]
        out.append(
            Evidence.build(
                url=u,
                final_url=u,
                fetched_at=now_iso(),
                http_status=0,
                markdown="(超时：超过整段抓取预算仍未返回)",
                publish_date=dates.get(u),
                error=f"deadline {deadline:.0f}s exceeded",
            )
        )

    # 保持与输入同序，输出才稳定可比对
    order = {u: i for i, u in enumerate(urls)}
    out.sort(key=lambda e: order.get(e.url, 10**6))
    pool.shutdown(wait=False, cancel_futures=True)
    return out
