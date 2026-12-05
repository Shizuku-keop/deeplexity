"""存储层：证据库 + 日志。

设计要点：
  - 证据按 sha256 内容寻址，同一篇文档只落一次盘
  - 索引与日志都是 append-only JSONL，不覆盖历史
  - Candidate 的原始返回单独落盘，供日后用新规则重新解释
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import data_dir
from .models import Candidate, Evidence


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class Store:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or data_dir()
        self.evidence_dir = self.root / "evidence"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "evidence.jsonl"
        self.journal_path = self.root / "journal.jsonl"
        self.candidates_dir = self.root / "candidates"
        self.candidates_dir.mkdir(parents=True, exist_ok=True)

    # ---------- evidence ----------

    def _blob_path(self, evidence_id: str) -> Path:
        return self.evidence_dir / f"{evidence_id}.md"

    def put_evidence(self, ev: Evidence) -> tuple[Evidence, bool]:
        """写入证据。返回 (证据, 是否新建)。已存在则复用磁盘上的那份。"""
        blob = self._blob_path(ev.evidence_id)
        created = False
        if not blob.exists():
            # 原子写：先写临时文件再 rename，避免半截文件
            fd, tmp = tempfile.mkstemp(dir=str(self.evidence_dir), suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(ev.markdown)
                os.replace(tmp, blob)
                created = True
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise

        rec = ev.to_dict(with_markdown=False)
        rec["created"] = created
        self._append(self.index_path, rec)
        return ev, created

    def get_evidence(self, evidence_id: str) -> Evidence | None:
        """按 id 取回证据。id 与内容互相校验——这是「可倒查」的实现基础。"""
        meta = self.evidence_meta(evidence_id)
        blob = self._blob_path(evidence_id)
        if meta is None or not blob.exists():
            return None
        from .models import sha256_text

        md = blob.read_text(encoding="utf-8", errors="replace")
        if sha256_text(md) != evidence_id:
            raise ValueError(f"证据 {evidence_id[:12]} 内容与哈希不符，库被破坏")
        return Evidence(
            evidence_id=evidence_id,
            url=meta.get("url", ""),
            final_url=meta.get("final_url", ""),
            fetched_at=meta.get("fetched_at", ""),
            http_status=int(meta.get("http_status", 0)),
            markdown=md,
            title=meta.get("title", ""),
            truncated=bool(meta.get("truncated", False)),
            error=meta.get("error"),
        )

    def evidence_meta(self, evidence_id: str) -> dict[str, Any] | None:
        """取最后一次写入该 id 的元数据（后写覆盖前写，内容相同所以无害）。"""
        found: dict[str, Any] | None = None
        if not self.index_path.exists():
            return None
        with self.index_path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("evidence_id") == evidence_id:
                    found = rec
        return found

    def evidence_count(self) -> int:
        return len(list(self.evidence_dir.glob("*.md")))

    # ---------- candidates ----------

    def save_candidates(self, run_id: str, candidates: Iterable[Candidate]) -> Path:
        p = self.candidates_dir / f"{run_id}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for c in candidates:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        return p

    # ---------- journal ----------

    def append_journal(self, rec: dict[str, Any]) -> None:
        self._append(self.journal_path, rec)

    def journal(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.journal_path.exists():
            return []
        out: list[dict[str, Any]] = []
        with self.journal_path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
        return out[-limit:]

    def thread(self, thread_id: str, limit: int = 12) -> list[dict[str, Any]]:
        """取某个 thread 的历史，按时间正序。

        thread 只是一种分组，没有单独的元数据表——journal 本身就是 append-only，
        再维护一份索引只会多一个不一致的地方。
        """
        recs = [r for r in self.journal(limit=100_000) if r.get("thread_id") == thread_id]
        return recs[-limit:]

    def last_thread(self) -> str | None:
        """最近一次有 thread_id 的记录。用于 `dp ask -c`。"""
        for r in reversed(self.journal(limit=100_000)):
            tid = r.get("thread_id")
            if tid:
                return str(tid)
        return None

    def find_journal(self, run_id: str) -> dict[str, Any] | None:
        for rec in self.journal(limit=10_000):
            if rec.get("run_id") == run_id:
                return rec
        return None

    # ---------- io ----------

    @staticmethod
    def _append(path: Path, rec: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
