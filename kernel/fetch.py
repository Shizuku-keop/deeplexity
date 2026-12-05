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
    timeout: float = 20.0,
    max_attempts: int = 4,
    max_chars: int = MAX_CHARS,
    publish_date: str | None = None,
    session: requests.Session | None = None,
) -> Evidence:
    """抓一页。失败也返回 Evidence（带 http_status / error），因为失败也是数据。"""
    last_err: str | None = None
    for attempt in range(1, max_attempts + 1):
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
            time.sleep(min(0.5 * (2 ** (attempt - 1)), 8.0))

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
    timeout: float = 20.0,
    max_chars: int = MAX_CHARS,
    publish_dates: dict[str, str | None] | None = None,
    deadline: float = 45.0,
) -> list[Evidence]:
    """并发抓取。上限 6：不在别人的服务器上制造压力，也为了失败时能干净降级。

    deadline 是全局硬截止。实测教训：requests 的 timeout 只管单次读写，遇到慢速
    滴流的站点，一个 URL 能把整条流水线拖到 84 秒。所以必须有整段预算，
    到点就认输，把没回来的记为超时——失败也是数据。
    """
    urls = [u for u in dict.fromkeys(urls) if u]
    if not urls:
        return []

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
    session.mount("https://", adapter)

    dates = publish_dates or {}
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

    done, pending = wait(set(futures), timeout=deadline)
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
