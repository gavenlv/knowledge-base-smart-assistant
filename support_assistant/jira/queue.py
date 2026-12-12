"""Draft queue: JSONL persistence + a single-writer lock.

Why not write straight into PostgreSQL: the ticket integration is an optional capability, and turning
it on should not in turn require deploying a database first. JSONL makes "install it and it works"
hold true; in a multi-instance deployment, point ``jira.queue_path`` at a shared volume, or switch
once a PostgreSQL-backed queue exists (after conversations/messages from docs/04 §2.6 land).

Thread safety comes from an in-process lock; concurrent cross-process writes would lose updates, so
**only one sync process/instance is allowed**. Every state change rewrites the whole file (write a
temporary file first, then ``os.replace``) to avoid half-written JSON.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping

from .triage import Draft

# While a draft in one of these statuses exists, no new draft is generated for the same ticket: this
# keeps the review list from being refreshed on every sync
BLOCKING_STATUSES = frozenset({"draft", "sent", "rejected"})


class DraftQueue:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.events_path = self.path.parent / "events.jsonl"
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ read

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
                # One hand-broken line must not take the whole ticket queue down; skip it and keep a
                # trace in the events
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

    # ------------------------------------------------------------------ query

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

    # ------------------------------------------------------------------ write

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
                raise KeyError(f"draft not found: {draft_id}")
            self._write(records)
        return updated

    def record_event(self, event: Mapping[str, Any]) -> None:
        line = json.dumps(dict(event), ensure_ascii=False)
        with self._lock:
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


__all__ = ["BLOCKING_STATUSES", "DraftQueue"]
