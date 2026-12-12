"""JSON 存储（零依赖，默认实现）。

索引与摄取产物是同一份文件：``data/index/index.json`` 已经由 ``scripts/build_index.py``
写好，再复制一份只会引入「两份不一致」的问题。审计事件用 JSONL 追加：
流式写入不需要读全文件，出问题时可以直接 ``tail``。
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
        # ThreadingHTTPServer 下每个请求一个线程；JSONL 追加必须串行化，
        # 否则并发写入会产生交错的半行，事后无法解析
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 索引

    def load_index(self) -> dict[str, Any] | None:
        if not self.index_path.exists():
            return None
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def save_index(self, payload: Mapping[str, Any]) -> None:
        """原子替换：先写临时文件再 ``os.replace``。

        直接覆盖时进程崩溃会留下半截 JSON，下次启动读索引直接失败——
        而这发生在服务启动路径上，代价是一整个实例起不来。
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

    # ------------------------------------------------------------------ 审计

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
        """无连接可关；保留方法是为了与 PgStore 的实现保持同一接口。"""
