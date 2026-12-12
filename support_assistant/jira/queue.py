"""草稿队列：JSONL 持久化 + 单写入者锁。

为什么不是直接写进 PostgreSQL：工单对接是可选能力，开启它不应该反过来要求
先部署数据库。JSONL 让「装好就能用」成立；多实例部署时把 ``jira.queue_path``
指到共享卷，或等 PG 版队列（docs/04 §2.6 的 conversations/messages 落地后）再切换。

线程安全由进程内锁保证；跨进程同时写会丢更新，因此**只允许一个同步进程/实例**。
所有状态变更都整体重写文件（先写临时文件再 ``os.replace``），避免半截 JSON。
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping

from .triage import Draft

# 这些状态的草稿存在时，不再为同一张工单重复生成：避免每次同步都刷一遍待审列表
BLOCKING_STATUSES = frozenset({"draft", "sent", "rejected"})


class DraftQueue:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events_path = self.path.parent / "events.jsonl"
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 读取

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                # 手工改坏一行不应让整个工单队列不可用；跳过即可，事件里保留线索
                self.record_event({"event": "queue.corrupt_line", "line": line[:200]})
                continue
            if isinstance(payload, dict):
                records.append(payload)
        return records

    def _write(self, records: Iterable[Mapping[str, Any]]) -> None:
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        lines = [json.dumps(dict(record), ensure_ascii=False) for record in records]
        temporary.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        os.replace(temporary, self.path)

    # ------------------------------------------------------------------ 查询

    def get(self, draft_id: str) -> Draft | None:
        with self._lock:
            for record in self._read():
                if str(record.get("id")) == draft_id:
                    return Draft.from_dict(record)
        return None

    def list(self, *, status: str | None = None, limit: int = 50) -> list[Draft]:
        with self._lock:
            records = self._read()
        drafts = [Draft.from_dict(record) for record in reversed(records)]
        if status:
            drafts = [draft for draft in drafts if draft.status == status]
        return drafts[: max(limit, 0)]

    def find_blocking(self, issue_key: str) -> Draft | None:
        with self._lock:
            for record in reversed(self._read()):
                if str(record.get("issue_key")) != issue_key:
                    continue
                status = str(record.get("status") or "")
                if status in BLOCKING_STATUSES:
                    return Draft.from_dict(record)
        return None

    # ------------------------------------------------------------------ 写入

    def add(self, draft: Draft) -> Draft:
        with self._lock:
            records = self._read()
            records.append(draft.to_dict())
            self._write(records)
        return draft

    def update(self, draft_id: str, **fields: Any) -> Draft:
        with self._lock:
            records = self._read()
            updated: Draft | None = None
            for record in records:
                if str(record.get("id")) != draft_id:
                    continue
                record.update({key: value for key, value in fields.items() if value is not None})
                updated = Draft.from_dict(record)
                break
            if updated is None:
                raise KeyError(f"草稿不存在：{draft_id}")
            self._write(records)
        return updated

    def record_event(self, event: Mapping[str, Any]) -> None:
        line = json.dumps(dict(event), ensure_ascii=False)
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


__all__ = ["BLOCKING_STATUSES", "DraftQueue"]
