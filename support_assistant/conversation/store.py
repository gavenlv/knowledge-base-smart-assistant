"""Conversation memory: bounded transcripts, one file per conversation, tenant-scoped.

Why history is stored on the server rather than in the browser: a follow-up question has to be
resolved on the retrieval side ("what about v1.8?" contains no keyword that matches any document),
and the audit trail must show what was actually searched, not only what the user typed.

Why one file per conversation instead of a single append-only log:

- reading a conversation is one file read, independent of how many other conversations exist;
- deleting a conversation is an ``unlink``, which matters because transcripts are user content and
  "forget this" has to be a real operation;
- retention is per conversation, so one chatty session cannot push older transcripts out.

The trade-off is the same one the Jira queue makes: a single writer per file, so a multi-instance
deployment needs a shared volume or a database-backed implementation of this interface.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_HEADER_KIND = "conversation"


class ConversationNotFound(KeyError):
    """Unknown conversation id, or one owned by a different tenant.

    The two cases are deliberately indistinguishable: replying "it exists but is not yours" would
    turn the endpoint into a probe for other tenants' conversation ids.
    """


def new_conversation_id() -> str:
    return uuid.uuid4().hex


def is_valid_conversation_id(value: str) -> bool:
    """Only accept the ids this module generates.

    This is also the path-traversal guard: the id becomes a file name, so anything outside
    ``^[0-9a-f]{32}$`` (``../``, ``C:\\``, a trailing dot) must be rejected before it is joined.
    """
    return bool(_ID_RE.match(value))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Turn:
    """One question/answer pair, plus what was actually searched.

    ``query`` is what the user typed and ``retrieval_query`` is what retrieval ran on. Keeping both
    is what makes a follow-up debuggable: when the second turn retrieves nonsense, the difference
    between the two fields says whether the rewrite or the corpus is at fault.
    """

    query: str
    answer: str
    retrieval_query: str = ""
    rewrite: str = "none"
    citations: tuple[str, ...] = ()
    chunk_ids: tuple[str, ...] = ()
    refused: bool = False
    request_id: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "retrieval_query": self.retrieval_query,
            "rewrite": self.rewrite,
            "citations": list(self.citations),
            "chunk_ids": list(self.chunk_ids),
            "refused": self.refused,
            "request_id": self.request_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Turn":
        return cls(
            query=str(payload.get("query") or ""),
            answer=str(payload.get("answer") or ""),
            retrieval_query=str(payload.get("retrieval_query") or ""),
            rewrite=str(payload.get("rewrite") or "none"),
            citations=tuple(str(item) for item in payload.get("citations") or ()),
            chunk_ids=tuple(str(item) for item in payload.get("chunk_ids") or ()),
            refused=bool(payload.get("refused")),
            request_id=str(payload.get("request_id") or ""),
            created_at=str(payload.get("created_at") or ""),
        )


class ConversationStore:
    """JSONL transcripts under ``root``, keyed by conversation id.

    Every write rewrites the whole conversation (temporary file first, then ``os.replace``) so a
    crash can never leave a half-written transcript; the size is bounded by ``max_turns``, which is
    what keeps "rewrite the whole file" cheap.
    """

    def __init__(self, root: str | Path, *, max_turns: int = 50) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_turns = max(1, int(max_turns))
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ paths and io

    def _path(self, conversation_id: str) -> Path:
        if not is_valid_conversation_id(conversation_id):
            raise ValueError(f"invalid conversation id: {conversation_id!r}")
        return self.root / f"{conversation_id}.jsonl"

    def _read(self, path: Path) -> tuple[dict[str, Any], list[Turn]]:
        header: dict[str, Any] = {}
        turns: list[Turn] = []
        if not path.exists():
            return header, turns

        first = True
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                # One hand-broken line must not lose the rest of the transcript
                first = False
                continue
            if not isinstance(payload, dict):
                first = False
                continue
            if first and payload.get("kind") == _HEADER_KIND:
                header = payload
                first = False
                continue
            first = False
            turns.append(Turn.from_dict(payload))
        return header, turns

    def _write(self, path: Path, header: Mapping[str, Any], turns: list[Turn]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        lines = [json.dumps(dict(header), ensure_ascii=False)]
        lines.extend(json.dumps(turn.to_dict(), ensure_ascii=False) for turn in turns)
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(temporary, path)

    def _load(self, conversation_id: str, tenant_id: str | None) -> tuple[Path, dict[str, Any], list[Turn]]:
        path = self._path(conversation_id)
        tenant = tenant_id or ""
        if not path.exists():
            header = {
                "kind": _HEADER_KIND,
                "conversation_id": conversation_id,
                "tenant_id": tenant,
                "created_at": _now(),
            }
            return path, header, []

        header, turns = self._read(path)
        if str(header.get("tenant_id") or "") != tenant:
            raise ConversationNotFound(conversation_id)
        return path, header, turns

    # ------------------------------------------------------------------ public api

    def turns(self, conversation_id: str, *, tenant_id: str | None = None, limit: int = 20) -> list[Turn]:
        """The most recent ``limit`` turns, oldest first. Unknown conversations read as empty.

        Reading must never create the conversation: a typo in an id would otherwise litter the
        directory with empty transcripts.
        """
        with self._lock:
            _, _, stored = self._load(conversation_id, tenant_id)
        if limit <= 0:
            return list(stored)
        return stored[-limit:]

    def append(self, conversation_id: str, turn: Turn, *, tenant_id: str | None = None) -> Turn:
        stored = replace(turn, created_at=turn.created_at or _now())
        with self._lock:
            path, header, turns = self._load(conversation_id, tenant_id)
            turns.append(stored)
            if len(turns) > self.max_turns:
                turns = turns[-self.max_turns :]
            self._write(path, header, turns)
        return stored

    def exists(self, conversation_id: str, *, tenant_id: str | None = None) -> bool:
        """True only for a stored conversation owned by this tenant.

        A tenant mismatch reports "does not exist" rather than "forbidden": a 403 would confirm that
        the id is valid and belongs to someone else.
        """
        try:
            path, _, _ = self._load(conversation_id, tenant_id)
        except ConversationNotFound:
            return False
        return path.exists()

    def delete(self, conversation_id: str, *, tenant_id: str | None = None) -> None:
        with self._lock:
            path, _, _ = self._load(conversation_id, tenant_id)
            if not path.exists():
                raise ConversationNotFound(conversation_id)
            path.unlink()

    def count(self) -> int:
        return len(list(self.root.glob("*.jsonl")))


__all__ = [
    "ConversationNotFound",
    "ConversationStore",
    "Turn",
    "is_valid_conversation_id",
    "new_conversation_id",
]
