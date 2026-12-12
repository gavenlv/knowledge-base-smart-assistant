"""JSON storage (zero dependencies, the default implementation).

The index and the ingestion artifact are the same file: ``data/index/index.json`` is already written by
``scripts/build_index.py``, and copying it would only introduce "two copies out of sync" problems. Audit
events are appended as JSONL: streaming writes need no full-file read, and when something goes wrong you
can just ``tail`` the file.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Mapping


class JsonStore:
    kind = "json"

    def __init__(self, root: Path, index_path: Path | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = Path(index_path) if index_path else self.root / "index.json"
        self.events_path = self.root / "retrieval_events.jsonl"
        self.feedback_path = self.root / "feedback.jsonl"
        # ThreadingHTTPServer gives each request its own thread; JSONL appends must be serialised,
        # otherwise concurrent writes interleave half-lines that can never be parsed afterwards
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ Index

    def load_index(self) -> dict[str, Any] | None:
        if not self.index_path.exists():
            return None
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def save_index(self, payload: Mapping[str, Any]) -> None:
        """Atomic replacement: write a temporary file first, then ``os.replace``.

        Overwriting in place means a process crash leaves half a JSON file and the next startup fails
        to read the index -- and that happens on the service startup path, costing an entire instance.
        """
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.index_path.with_suffix(self.index_path.suffix + ".tmp")
        temporary.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, self.index_path)

    def documents(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        payload = self.load_index() or {}
        documents = payload.get("documents") or []
        start = max(offset, 0)
        return list(documents[start : start + max(limit, 0)])

    def count_documents(self) -> int:
        payload = self.load_index() or {}
        return len(payload.get("documents") or [])

    # ------------------------------------------------------------------ Audit

    def record_search(self, event: Mapping[str, Any]) -> None:
        self._append(self.events_path, event)

    def record_feedback(self, feedback: Mapping[str, Any]) -> None:
        self._append(self.feedback_path, feedback)

    def _append(self, path: Path, payload: Mapping[str, Any]) -> None:
        line = json.dumps(dict(payload), ensure_ascii=False)
        with self._lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def close(self) -> None:
        """No connection to close; the method is kept so the interface matches PgStore."""
