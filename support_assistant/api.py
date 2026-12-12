"""HTTP API (standard library ``http.server``, zero third-party dependencies).

The contract follows docs/04 §6, the security boundary follows docs/07:

- ``GET  /healthz``        process/index/capability status (does not probe external endpoints; must be cheap)
- ``POST /v1/search``      retrieval (needs no model; works without a key)
- ``POST /v1/ask``         retrieval + cited answer (needs an LLM key; 503 when missing instead of pretending success)
- ``GET  /v1/documents``   document catalog (from the storage layer)
- ``POST /v1/feedback``    feedback (written to the audit trail)
- ``GET  /``               single-file UI (``web/index.html``)

Five hard constraints, all enforced in code rather than in documentation:

1. **The request body has a size limit** (``api.max_body_bytes``): a single process handles requests
   synchronously, so one large request can occupy a whole thread;
2. **The tenant comes only from the request header** (``X-Tenant-Id``): ``tenant_id`` in the body is
   always ignored, otherwise any caller could escalate privileges by editing the JSON (docs/04 §3);
3. **Never echo secrets**: ``/healthz`` only reports "configured or not" and does not return even a
   masked fragment of the key;
4. **Errors do not leak internals**: a uniform ``{"error": {"code","message"}}`` with no stack trace
   and no upstream response body;
5. **Audit failures do not affect the main flow**: an exception while writing the trail is only
   logged; a search must not return 500 because the disk is full.
"""

from __future__ import annotations

import json
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, urlsplit

from .answer import Answerer
from .conversation import (
    Contextualizer,
    ConversationNotFound,
    ConversationStore,
    StandaloneQuery,
    Turn,
    is_valid_conversation_id,
    new_conversation_id,
)
from .embeddings import EmbeddingClient
from .jira import JiraDisabled, JiraError, JiraService, JiraUnavailable, build_jira_service
from .llm.client import ChatClient
from .rerank.factory import build_from_settings
from .rerank.pipeline import RerankOutcome, RerankPipeline
from .rerank.types import RankedCandidate
from .retrieval import SearchIndex, SearchService
from .settings import Settings
from .store import Store, build_store
from .vector_index import VectorIndex

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_TENANT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_DOC_TYPE_RE = re.compile(r"^[a-z0-9]{1,8}$")
_JIRA_DRAFT_ACTION_RE = re.compile(r"^/v1/jira/drafts/([0-9a-f]{32})/(confirm|reject)$")
_CONVERSATION_PATH_RE = re.compile(r"^/v1/conversations/([0-9a-f]{32})$")
_DRAFT_STATUSES = frozenset({"draft", "sent", "rejected", "failed"})

ALLOWED_FILTERS = frozenset({"version_label", "path_prefix", "doc_type", "include_deprecated"})
ALLOWED_REASON_TAGS = frozenset({"wrong_answer", "outdated", "too_vague", "not_found", "other"})
MAX_COMMENT_CHARS = 1000


class ApiError(Exception):
    """Business exception carrying an HTTP status and a stable error code."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass
class Application:
    """Process-level shared state: index, pipeline, embedding client, answerer, storage.

    All fields are assembled at startup; request handling only reads them (except for the audit
    trail), so no locking is needed under concurrency.
    """

    settings: Settings
    index: SearchIndex
    pipeline: RerankPipeline
    embedder: EmbeddingClient | None = None
    answerer: Answerer | None = None
    store: Store | None = None
    jira: JiraService | None = None
    conversations: ConversationStore | None = None
    contextualizer: Contextualizer | None = None
    static_dir: Path | None = None
    write_stderr: Callable[[str], None] = field(default=lambda message: print(message, file=sys.stderr))

    # ------------------------------------------------------------------ public operations

    def health(self) -> dict[str, Any]:
        stats = self.index.stats()
        return {
            "status": "ok",
            "as_of": stats["as_of"],
            "documents": stats["documents"],
            "chunks": stats["chunks"],
            "vector": {
                "enabled": self.settings.embed.active,
                "indexed": stats["vector"]["indexed"],
                "model": stats["vector"]["model"],
                "dim": stats["vector"]["dim"],
            },
            "answer": {
                "enabled": self.answerer is not None,
                "model": self.settings.llm.model,
                # Report only whether it is configured; never echo the key (not even a masked fragment)
                "api_key_configured": self.settings.has_api_key,
            },
            "store": {"kind": self.store.kind if self.store is not None else None},
            "jira": self.jira_status(),
            "chat": {
                "enabled": self.conversations is not None,
                # Model rewriting is optional: without it follow-ups still work via carry-over
                "rewrite": bool(self.contextualizer is not None and self.contextualizer.enabled),
            },
        }

    def jira_status(self) -> dict[str, Any]:
        """Report status and policy only; leak no credentials.

        ``enabled`` is a **runtime switch** (togglable); ``configured`` means credentials/address are
        complete.
        """
        return {
            "enabled": bool(self.jira is not None and self.jira.is_enabled),
            "configured": self.jira is not None,
            # Auto-reply is off by default; only the policy is reported here
            "auto_send": bool(self.jira is not None and self.settings.jira.auto_send),
            "projects": list(self.settings.jira.projects),
        }

    def search(self, query: str, top_k: int, filters: Mapping[str, Any]) -> dict[str, Any]:
        ranked, outcome, vector_info, took_ms = self._run(query, top_k, filters)
        return {
            "items": [self._item(item) for item in ranked],
            "stats": self._stats(outcome, vector_info, ranked, took_ms),
        }

    def ask(self, query: str, top_k: int, filters: Mapping[str, Any]) -> dict[str, Any]:
        answerer = self._require_answerer()

        ranked, outcome, vector_info, took_ms = self._run(query, top_k, filters)
        answer = answerer.answer(query, ranked)
        if answer.refused and answer.reason == "model call failed":
            raise ApiError(502, "model_error", answer.text)

        return {
            "answer": answer.to_dict(),
            "items": [self._item(item) for item in ranked],
            "stats": self._stats(outcome, vector_info, ranked, took_ms),
        }

    def documents(self, limit: int, offset: int) -> dict[str, Any]:
        if self.store is not None:
            try:
                documents = self.store.documents(limit=limit, offset=offset)
                total = self.store.count_documents()
            except Exception as exc:  # noqa: BLE001 - storage errors are uniformly converted to 503
                raise ApiError(503, "store_error", f"failed to read the document catalog: {type(exc).__name__}") from exc
            return {"documents": documents, "count": total, "offset": offset}

        # Without storage, aggregate from the index: this keeps the document catalog visible in
        # deployments that only built the index
        summaries: dict[str, dict[str, Any]] = {}
        for chunk in self.index.chunks:
            path = str(chunk.get("doc_path") or "")
            if not path:
                continue
            item = summaries.setdefault(
                path,
                {
                    "path": path,
                    "title": str(chunk.get("doc_title") or ""),
                    "version_label": chunk.get("version_label"),
                    "deprecated": False,
                    "url": str(chunk.get("url") or ""),
                    "chunk_count": 0,
                },
            )
            item["chunk_count"] += 1
            item["deprecated"] = item["deprecated"] or bool(chunk.get("deprecated"))
        ordered = [summaries[path] for path in sorted(summaries)]
        return {"documents": ordered[offset : offset + limit], "count": len(ordered), "offset": offset}

    def feedback(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        rating = payload.get("rating")
        if rating not in (-1, 1) or isinstance(rating, bool):
            raise ApiError(400, "invalid_rating", "rating can only be 1 or -1")

        request_id = str(payload.get("request_id") or "").strip()
        if not _REQUEST_ID_RE.match(request_id):
            raise ApiError(400, "invalid_request_id", "request_id is missing or malformed")

        reason_tag = payload.get("reason_tag")
        if reason_tag is not None and reason_tag not in ALLOWED_REASON_TAGS:
            raise ApiError(400, "invalid_reason_tag", f"reason_tag can only be {sorted(ALLOWED_REASON_TAGS)}")

        comment = payload.get("comment")
        if comment is not None:
            if not isinstance(comment, str) or len(comment) > MAX_COMMENT_CHARS:
                raise ApiError(400, "invalid_comment", f"comment must be a string of at most {MAX_COMMENT_CHARS} characters")

        chunk_ids = payload.get("chunk_ids") or []
        if not isinstance(chunk_ids, list) or len(chunk_ids) > 20 or not all(
            isinstance(item, str) and len(item) <= 200 for item in chunk_ids
        ):
            raise ApiError(400, "invalid_chunk_ids", "chunk_ids must be an array of at most 20 strings")

        if self.store is None:
            raise ApiError(503, "store_unavailable", "storage is not enabled, so feedback cannot be recorded")
        try:
            self.store.record_feedback(
                {
                    "request_id": request_id,
                    "rating": int(rating),
                    "reason_tag": reason_tag,
                    "comment": comment,
                    "chunk_ids": chunk_ids,
                }
            )
        except Exception as exc:  # noqa: BLE001
            self.write_stderr(f"[feedback] write failed: {type(exc).__name__}: {exc}")
            raise ApiError(503, "store_error", "failed to write feedback") from exc
        return {"ok": True, "request_id": request_id}

    # ------------------------------------------------------------------ conversations

    def chat(
        self,
        conversation_id: str | None,
        query: str,
        top_k: int,
        filters: Mapping[str, Any],
        tenant_id: str | None,
        request_id: str = "",
    ) -> dict[str, Any]:
        """Ask a question that may lean on earlier turns.

        Kept separate from ``/v1/ask`` on purpose: ask stays stateless, so a caller that does not
        want a transcript never creates one, and existing integrations are unaffected.

        The order matters. History is read before retrieval (the rewrite needs it), the answer is
        generated from the material retrieved for the *rewritten* query, and only a successful turn
        is persisted -- a failed call must not poison the next follow-up with an empty answer.
        """
        answerer = self._require_answerer()
        store = self._require_conversations()
        conversation_id = conversation_id or new_conversation_id()

        try:
            history = store.turns(conversation_id, tenant_id=tenant_id, limit=self.settings.chat.history_turns)
        except ConversationNotFound as exc:
            raise ApiError(404, "conversation_not_found", "conversation not found") from exc

        standalone = (
            self.contextualizer.resolve(query, history)
            if self.contextualizer is not None
            else StandaloneQuery(query)
        )

        ranked, outcome, vector_info, took_ms = self._run(standalone.query, top_k, filters)
        answer = answerer.answer(query, ranked, history=[(turn.query, turn.answer) for turn in history])
        if answer.refused and answer.reason == "model call failed":
            raise ApiError(502, "model_error", answer.text)

        stored = True
        try:
            store.append(
                conversation_id,
                Turn(
                    query=query,
                    answer=answer.text,
                    retrieval_query=standalone.query,
                    rewrite=standalone.strategy,
                    citations=tuple(citation.path for citation in answer.citations),
                    chunk_ids=tuple(citation.chunk_id for citation in answer.citations),
                    refused=answer.refused,
                    request_id=request_id,
                ),
                tenant_id=tenant_id,
            )
        except OSError as exc:
            # The user already has a valid answer; losing memory is an inconvenience, returning a
            # 500 for it is not. Surface it in the response instead of pretending it was stored.
            self.write_stderr(f"[chat] failed to persist turn: {type(exc).__name__}: {exc}")
            stored = False

        return {
            "conversation_id": conversation_id,
            "question": query,
            "retrieval_query": standalone.to_dict(),
            "history_turns": len(history),
            "stored": stored,
            "answer": answer.to_dict(),
            "items": [self._item(item) for item in ranked],
            "stats": self._stats(outcome, vector_info, ranked, took_ms),
        }

    def conversation(self, conversation_id: str, tenant_id: str | None) -> dict[str, Any]:
        store = self._require_conversations()
        if not store.exists(conversation_id, tenant_id=tenant_id):
            raise ApiError(404, "conversation_not_found", "conversation not found")
        turns = store.turns(conversation_id, tenant_id=tenant_id, limit=0)
        return {"conversation_id": conversation_id, "turns": [turn.to_dict() for turn in turns], "count": len(turns)}

    def delete_conversation(self, conversation_id: str, tenant_id: str | None) -> dict[str, Any]:
        """Delete a transcript.

        Deliberately not a soft delete: "forget this conversation" has to be true, otherwise the
        retention claim in the docs is not the behaviour.
        """
        store = self._require_conversations()
        try:
            store.delete(conversation_id, tenant_id=tenant_id)
        except ConversationNotFound as exc:
            raise ApiError(404, "conversation_not_found", "conversation not found") from exc
        return {"deleted": True, "conversation_id": conversation_id}

    def _require_conversations(self) -> ConversationStore:
        if self.conversations is None:
            raise ApiError(
                503,
                "chat_disabled",
                "conversation memory is disabled: set chat.enabled to true to use /v1/chat",
            )
        return self.conversations

    def _require_answerer(self) -> Answerer:
        if self.answerer is None:
            raise ApiError(
                503,
                "model_unavailable",
                "No LLM API key is configured, so only retrieval mode is available. Set "
                "llm.api_key in config/settings.local.yaml or set the LLM_API_KEY environment variable.",
            )
        return self.answerer

    # ------------------------------------------------------------------ Jira tickets

    def jira_sync(self, payload: Mapping[str, Any], tenant_id: str | None) -> dict[str, Any]:
        """Fetch tickets and generate drafts. ``auto_send`` only means "allowed to try"; the master
        switch and the draft gate must still be configured."""
        service = self._require_jira()

        jql = payload.get("jql")
        if jql is not None and (not isinstance(jql, str) or len(jql) > 1000):
            raise ApiError(400, "invalid_jql", "jql must be a string of at most 1000 characters")

        limit = payload.get("limit")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100):
            raise ApiError(400, "invalid_limit", "limit must be an integer in 1..100")

        auto_send = payload.get("auto_send", False)
        if not isinstance(auto_send, bool):
            raise ApiError(400, "invalid_auto_send", "auto_send must be a boolean")

        try:
            return service.sync(jql=jql, limit=limit, auto_send=auto_send, tenant_id=tenant_id or "")
        except JiraDisabled as exc:
            raise ApiError(503, "jira_disabled", str(exc)) from exc
        except JiraUnavailable as exc:
            raise ApiError(503, "jira_unavailable", str(exc)) from exc
        except JiraError as exc:
            raise ApiError(502, "jira_error", str(exc)) from exc

    def jira_set_enabled(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Runtime switch: only requires credentials to be complete, not the switch to be on (otherwise
        it could never be turned back on once shut off)."""
        service = self._jira_service()
        enabled = payload.get("enabled")
        if not isinstance(enabled, bool):
            raise ApiError(400, "invalid_enabled", "enabled must be a boolean")
        service.set_enabled(enabled)
        return {"jira": self.jira_status()}

    def jira_drafts(self, status: str | None, limit: int) -> dict[str, Any]:
        service = self._require_jira()
        if status and status not in _DRAFT_STATUSES:
            raise ApiError(400, "invalid_status", f"status can only be {sorted(_DRAFT_STATUSES)}")
        drafts = service.list(status=status or None, limit=limit)
        return {"drafts": [draft.to_dict() for draft in drafts], "count": len(drafts)}

    def jira_confirm(self, draft_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        service = self._require_jira()
        # Manual confirmation must be explicit: this prevents an accidental frontend click or a
        # cross-site form from speaking externally
        if payload.get("confirm") is not True:
            raise ApiError(400, "confirmation_required", 'explicit confirmation is required before sending: pass {"confirm": true} in the body')
        try:
            draft = service.send(draft_id, mode="manual")
        except KeyError as exc:
            raise ApiError(404, "draft_not_found", "draft does not exist") from exc
        except ValueError as exc:
            raise ApiError(409, "draft_conflict", str(exc)) from exc
        except JiraError as exc:
            raise ApiError(502, "jira_error", str(exc)) from exc
        return {"draft": draft.to_dict()}

    def jira_reject(self, draft_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        service = self._require_jira()
        reason = payload.get("reason") or ""
        if not isinstance(reason, str) or len(reason) > 500:
            raise ApiError(400, "invalid_reason", "reason must be a string of at most 500 characters")
        try:
            draft = service.reject(draft_id, reason=reason)
        except KeyError as exc:
            raise ApiError(404, "draft_not_found", "draft does not exist") from exc
        except ValueError as exc:
            raise ApiError(409, "draft_conflict", str(exc)) from exc
        return {"draft": draft.to_dict()}

    def _jira_service(self) -> JiraService:
        if self.jira is None:
            raise ApiError(
                503,
                "jira_unavailable",
                "Jira ticket integration is not configured: jira.base_url and jira.api_token in secrets are required",
            )
        return self.jira

    def _require_jira(self) -> JiraService:
        service = self._jira_service()
        if not service.is_enabled:
            raise ApiError(
                503,
                "jira_disabled",
                'the ticket system is switched off: enable it first (POST /v1/jira/enable with body {"enabled": true})',
            )
        return service

    # ------------------------------------------------------------------ internals

    def _run(
        self, query: str, top_k: int, filters: Mapping[str, Any]
    ) -> tuple[list[RankedCandidate], RerankOutcome, dict[str, Any], int]:
        events: list[dict[str, Any]] = []
        service = SearchService(
            self.index,
            self.pipeline,
            self.settings.retrieval,
            embedder=self.embedder,
            on_event=lambda name, fields: events.append({"event": name, **dict(fields)}),
        )
        started = time.perf_counter()
        outcome, vector_info = service.search_with_meta(query, top_k=top_k)
        took_ms = int((time.perf_counter() - started) * 1000)
        ranked = [item for item in self._filter(outcome.results, filters)]
        return ranked, outcome, {"vector": vector_info, "events": events}, took_ms

    @staticmethod
    def _filter(results: Sequence[RankedCandidate], filters: Mapping[str, Any]) -> list[RankedCandidate]:
        versions = set(filters.get("version_label") or ())
        prefixes = tuple(filters.get("path_prefix") or ())
        doc_types = set(filters.get("doc_type") or ())
        include_deprecated = filters.get("include_deprecated")

        kept: list[RankedCandidate] = []
        for item in results:
            candidate = item.candidate
            if include_deprecated is False and candidate.deprecated:
                continue
            if versions and (candidate.version_label or "") not in versions:
                continue
            if prefixes and not candidate.path.startswith(prefixes):
                continue
            if doc_types and _doc_type(candidate.path) not in doc_types:
                continue
            kept.append(item)
        return kept

    @staticmethod
    def _item(item: RankedCandidate) -> dict[str, Any]:
        candidate = item.candidate
        flags: list[str] = []
        if candidate.deprecated:
            flags.append("deprecated")
        if candidate.fidelity < 0.85:
            flags.append("low_fidelity")

        return {
            "chunk_id": candidate.chunk_id,
            "doc": {
                "title": candidate.title,
                "path": candidate.path,
                "url": candidate.url,
                "version_label": candidate.version_label,
                "deprecated": candidate.deprecated,
                "fidelity": round(candidate.fidelity, 4),
            },
            "text": candidate.text,
            "scores": {
                "rrf_rank": candidate.rrf_rank,
                "rerank": round(item.score, 6),
                "tier": item.tier,
                "breakdown": {key: round(value, 6) for key, value in item.breakdown.items()},
            },
            "flags": flags,
        }

    @staticmethod
    def _stats(
        outcome: RerankOutcome,
        vector_info: Mapping[str, Any],
        ranked: Sequence[RankedCandidate],
        took_ms: int,
    ) -> dict[str, Any]:
        vector = dict(vector_info.get("vector") or {})
        return {
            "tier": outcome.tier,
            "degraded_from": outcome.degraded_from,
            "vector": vector,
            "vector_state": vector.get("state", ""),
            "candidates": len(outcome.results),
            "returned": len(ranked),
            "took_ms": took_ms,
            "events": list(vector_info.get("events") or []),
        }

    def audit(
        self,
        request_id: str,
        tenant_id: str | None,
        query: str,
        filters: Mapping[str, Any],
        payload: Mapping[str, Any],
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        """Write the retrieval audit trail. On failure only log: auditing is a side channel and must
        never affect serviceability.

        ``extra`` carries chat-only fields (conversation id, rewritten query, rewrite strategy): for
        a follow-up, the question the user typed is not the query that was searched, and an audit
        trail that hides that difference cannot explain a bad answer.
        """
        if self.store is None:
            return
        stats = payload.get("stats") or {}
        items = payload.get("items") or []
        event: dict[str, Any] = {
            "request_id": request_id,
            "tenant_id": tenant_id,
            "query": query,
            "filters": dict(filters),
            "tier": stats.get("tier", ""),
            "vector_state": stats.get("vector_state", ""),
            "per_stage_ms": {"total": stats.get("took_ms", 0)},
            "candidates": [
                {
                    "chunk_id": item.get("chunk_id"),
                    "rrf_rank": item.get("scores", {}).get("rrf_rank"),
                    "rerank": item.get("scores", {}).get("rerank"),
                    "tier": item.get("scores", {}).get("tier"),
                }
                for item in items
            ],
            "returned": [item.get("chunk_id") for item in items if item.get("chunk_id")],
        }
        if extra:
            event.update(dict(extra))
        try:
            self.store.record_search(event)
        except Exception as exc:  # noqa: BLE001
            self.write_stderr(f"[audit] write failed: {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- validation


def validate_query(raw: Any, max_chars: int) -> str:
    if not isinstance(raw, str):
        raise ApiError(400, "invalid_query", "query must be a string")
    query = raw.strip()
    if not query:
        raise ApiError(400, "invalid_query", "query must not be empty")
    if len(query) > max_chars:
        raise ApiError(400, "query_too_long", f"query exceeds the {max_chars} character limit")
    if "\x00" in query:
        raise ApiError(400, "invalid_query", "query contains illegal characters")
    return query


def validate_conversation_id(raw: Any) -> str | None:
    """Accept only ids this service generates, or ``None`` to start a new conversation.

    Validating the format here (not just at the storage layer) is what keeps the id from becoming a
    path: it goes into a file name, so ``../`` and drive letters must be rejected at the boundary.
    """
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise ApiError(400, "invalid_conversation_id", "conversation_id must be a string")
    candidate = raw.strip()
    if not is_valid_conversation_id(candidate):
        raise ApiError(
            400,
            "invalid_conversation_id",
            "conversation_id must be the 32-character lowercase hex id returned by a previous call",
        )
    return candidate


def validate_top_k(raw: Any, default: int, maximum: int) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ApiError(400, "invalid_top_k", "top_k must be an integer")
    if not 1 <= raw <= maximum:
        raise ApiError(400, "invalid_top_k", f"top_k must be in 1..{maximum}")
    return raw


def validate_filters(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ApiError(400, "invalid_filters", "filters must be an object")

    unknown = set(raw) - ALLOWED_FILTERS
    if unknown:
        # Reject unknown fields strictly: silently ignoring them makes callers believe the filter
        # took effect
        raise ApiError(400, "invalid_filters", f"unsupported filter fields: {sorted(unknown)}")

    def string_list(name: str, max_items: int, max_len: int) -> list[str]:
        value = raw.get(name)
        if value is None:
            return []
        if not isinstance(value, list) or len(value) > max_items:
            raise ApiError(400, "invalid_filters", f"{name} must be an array of at most {max_items} items")
        if not all(isinstance(item, str) and 0 < len(item) <= max_len for item in value):
            raise ApiError(400, "invalid_filters", f"{name} items must be strings of at most {max_len} characters")
        return value

    filters: dict[str, Any] = {}
    versions = string_list("version_label", 10, 32)
    if versions:
        filters["version_label"] = versions
    prefixes = string_list("path_prefix", 10, 200)
    if prefixes:
        filters["path_prefix"] = prefixes
    doc_types = string_list("doc_type", 10, 8)
    if doc_types:
        invalid = [item for item in doc_types if not _DOC_TYPE_RE.match(item)]
        if invalid:
            raise ApiError(400, "invalid_filters", f"invalid doc_type: {invalid}")
        filters["doc_type"] = doc_types

    include_deprecated = raw.get("include_deprecated")
    if include_deprecated is not None:
        if not isinstance(include_deprecated, bool):
            raise ApiError(400, "invalid_filters", "include_deprecated must be a boolean")
        filters["include_deprecated"] = include_deprecated
    return filters


def _doc_type(path: str) -> str:
    suffix = Path(path).suffix
    return suffix[1:].lower() if suffix else "md"


# --------------------------------------------------------------------------- assembly


def load_dataset(settings: Settings) -> dict[str, Any]:
    """Read the index file and load the vector file (if present) into the same payload.

    The returned structure satisfies both ``SearchIndex`` and ``Store.save_index``, so "persist at
    startup" needs no second conversion path.
    """
    index_path = settings.ingest.index_path
    if not index_path.exists():
        raise FileNotFoundError(f"index does not exist: {index_path} (run python scripts/build_index.py first)")

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    vectors_path = settings.embed.index_path
    if vectors_path.exists() and "vectors" not in payload:
        payload["vectors"] = VectorIndex.load(vectors_path).to_payload()
    return payload


def build_application(
    settings: Settings,
    *,
    index: SearchIndex | None = None,
    pipeline: RerankPipeline | None = None,
    embedder: EmbeddingClient | None = None,
    answerer: Answerer | None = None,
    store: Store | None = None,
    jira: JiraService | None = None,
    conversations: ConversationStore | None = None,
    contextualizer: Contextualizer | None = None,
    static_dir: Path | None = None,
) -> Application:
    """Assemble the runtime objects. Tests may pass in any already constructed components."""
    if store is None:
        store = build_store(settings)

    dataset: dict[str, Any] | None = None
    if store.kind != "json":
        dataset = store.load_index()
        if dataset is None:
            dataset = load_dataset(settings)
            store.save_index(dataset)

    if index is None:
        if dataset is None:
            dataset = load_dataset(settings)
        vectors_payload = dataset.get("vectors")
        vectors = VectorIndex.from_payload(vectors_payload) if vectors_payload else None
        index = SearchIndex(
            dataset.get("chunks") or [],
            date.fromisoformat(dataset["as_of"]),
            vectors=vectors,
        )

    if pipeline is None:
        pipeline = build_from_settings(settings, index.as_of)
    if embedder is None and settings.embed.active:
        embedder = EmbeddingClient.from_settings(settings)
    if answerer is None and settings.has_api_key:
        answerer = Answerer(ChatClient(settings.llm.to_model_config()), settings.answer)

    if jira is None and settings.jira.configured:
        try:
            jira = build_jira_service(
                settings,
                SearchService(index, pipeline, settings.retrieval, embedder=embedder),
                answerer,
            )
        except ValueError as exc:
            # Incomplete configuration must not prevent the whole service from starting: retrieval
            # and Q&A still work, and the ticket endpoints return 503
            print(f"[jira] invalid configuration, ticket features are disabled: {exc}", file=sys.stderr)
            jira = None

    if conversations is None and settings.chat.enabled:
        conversations = ConversationStore(settings.chat.root, max_turns=settings.chat.max_turns)
    if contextualizer is None and conversations is not None and settings.chat.rewrite:
        chat_client = answerer.chat if answerer is not None else None
        if chat_client is not None:
            contextualizer = Contextualizer(
                chat_client,
                max_chars=settings.chat.max_rewrite_chars,
                max_history_turns=settings.chat.history_turns,
                timeout_s=settings.chat.timeout_s,
            )

    return Application(
        settings=settings,
        index=index,
        pipeline=pipeline,
        embedder=embedder,
        answerer=answerer,
        store=store,
        jira=jira,
        conversations=conversations,
        contextualizer=contextualizer,
        static_dir=static_dir or settings.api.static_dir,
    )


# --------------------------------------------------------------------------- HTTP


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Browsers closing connections is normal; it should not dump a screen of stack traces and
        drown out real errors."""
        error = sys.exc_info()[1]
        if isinstance(error, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "SupportAssistant/1.0"
    # A slow connection (sending only half the request body) must not hold a thread forever; after
    # the timeout socketserver closes it
    timeout = 15
    application: Application  # bound by create_server

    # ------------------------------------------------------------------ routing

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler convention
        request_id = self._request_id()
        try:
            route = urlsplit(self.path)
            if route.path in {"/", "/index.html"}:
                self._serve_index(request_id)
            elif route.path == "/healthz":
                self._send_json(200, self.application.health(), request_id)
            elif route.path == "/v1/documents":
                self._documents(route.query, request_id)
            elif route.path == "/v1/jira/drafts":
                self._jira_drafts(route.query, request_id)
            elif _CONVERSATION_PATH_RE.match(route.path):
                conversation_id = _CONVERSATION_PATH_RE.match(route.path).group(1)  # type: ignore[union-attr]
                result = self.application.conversation(conversation_id, self._tenant())
                self._send_json(200, {**result, "request_id": request_id}, request_id)
            elif route.path == "/v1/chat":
                raise ApiError(405, "method_not_allowed", "use POST /v1/chat")
            elif route.path.startswith("/v1/conversations"):
                raise ApiError(405, "method_not_allowed", "use GET /v1/conversations/<conversation_id>")
            elif route.path == "/v1/search":
                raise ApiError(405, "method_not_allowed", "use POST /v1/search")
            elif route.path == "/v1/jira/sync":
                raise ApiError(405, "method_not_allowed", "use POST /v1/jira/sync")
            elif route.path == "/v1/jira/enable":
                raise ApiError(405, "method_not_allowed", "use POST /v1/jira/enable")
            elif route.path == "/favicon.ico":
                self._send_bytes(204, b"", "image/x-icon", request_id)
            else:
                raise ApiError(404, "not_found", "unknown path")
        except ApiError as exc:
            self._send_error(exc, request_id)
        except Exception as exc:  # noqa: BLE001 - last resort: never return a stack trace to the caller
            self.application.write_stderr(f"[api] GET {self.path} failed: {type(exc).__name__}: {exc}")
            self._send_error(ApiError(500, "internal_error", "internal service error"), request_id)

    def do_POST(self) -> None:  # noqa: N802
        request_id = self._request_id()
        try:
            route = urlsplit(self.path)
            action = _JIRA_DRAFT_ACTION_RE.match(route.path)
            if route.path not in {
                "/v1/search",
                "/v1/ask",
                "/v1/chat",
                "/v1/feedback",
                "/v1/jira/sync",
                "/v1/jira/enable",
            } and action is None:
                if route.path in {"/healthz", "/v1/documents", "/", "/v1/jira/drafts"}:
                    raise ApiError(405, "method_not_allowed", "this path only supports GET")
                raise ApiError(404, "not_found", "unknown path")

            payload = self._read_json()
            tenant_id = self._tenant()
            app = self.application

            if route.path == "/v1/search":
                query = validate_query(payload.get("query"), app.settings.api.max_query_chars)
                top_k = validate_top_k(
                    payload.get("top_k"), app.settings.api.default_top_k, app.settings.api.max_top_k
                )
                filters = validate_filters(payload.get("filters"))
                result = app.search(query, top_k, filters)
                app.audit(request_id, tenant_id, query, filters, result)
                self._send_json(200, {**result, "request_id": request_id}, request_id)
                return

            if route.path == "/v1/ask":
                query = validate_query(payload.get("query"), app.settings.api.max_query_chars)
                top_k = validate_top_k(
                    payload.get("top_k"), app.settings.api.default_top_k, app.settings.api.max_top_k
                )
                filters = validate_filters(payload.get("filters"))
                result = app.ask(query, top_k, filters)
                app.audit(request_id, tenant_id, query, filters, result)
                self._send_json(200, {**result, "request_id": request_id}, request_id)
                return

            if route.path == "/v1/chat":
                conversation_id = validate_conversation_id(payload.get("conversation_id"))
                query = validate_query(payload.get("query"), app.settings.api.max_query_chars)
                top_k = validate_top_k(
                    payload.get("top_k"), app.settings.api.default_top_k, app.settings.api.max_top_k
                )
                filters = validate_filters(payload.get("filters"))
                result = app.chat(conversation_id, query, top_k, filters, tenant_id, request_id)
                app.audit(
                    request_id,
                    tenant_id,
                    query,
                    filters,
                    result,
                    extra={
                        "conversation_id": result["conversation_id"],
                        "retrieval_query": result["retrieval_query"]["query"],
                        "rewrite": result["retrieval_query"]["strategy"],
                    },
                )
                self._send_json(200, {**result, "request_id": request_id}, request_id)
                return

            if route.path == "/v1/jira/sync":
                result = app.jira_sync(payload, tenant_id)
                self._send_json(200, {**result, "request_id": request_id}, request_id)
                return

            if route.path == "/v1/jira/enable":
                result = app.jira_set_enabled(payload)
                self._send_json(200, {**result, "request_id": request_id}, request_id)
                return

            if action is not None:
                draft_id, action_name = action.group(1), action.group(2)
                if action_name == "confirm":
                    result = app.jira_confirm(draft_id, payload)
                else:
                    result = app.jira_reject(draft_id, payload)
                self._send_json(200, {**result, "request_id": request_id}, request_id)
                return

            result = app.feedback(payload)
            self._send_json(200, result, request_id)
        except ApiError as exc:
            self._send_error(exc, request_id)
        except Exception as exc:  # noqa: BLE001
            self.application.write_stderr(f"[api] POST {self.path} failed: {type(exc).__name__}: {exc}")
            self._send_error(ApiError(500, "internal_error", "internal service error"), request_id)

    def do_DELETE(self) -> None:  # noqa: N802
        request_id = self._request_id()
        try:
            route = urlsplit(self.path)
            match = _CONVERSATION_PATH_RE.match(route.path)
            if match is None:
                if route.path.startswith("/v1/conversations"):
                    raise ApiError(405, "method_not_allowed", "DELETE takes /v1/conversations/<conversation_id>")
                raise ApiError(404, "not_found", "unknown path")
            result = self.application.delete_conversation(match.group(1), self._tenant())
            self._send_json(200, {**result, "request_id": request_id}, request_id)
        except ApiError as exc:
            self._send_error(exc, request_id)
        except Exception as exc:  # noqa: BLE001
            self.application.write_stderr(f"[api] DELETE {self.path} failed: {type(exc).__name__}: {exc}")
            self._send_error(ApiError(500, "internal_error", "internal service error"), request_id)

    # ------------------------------------------------------------------ request helpers

    def _request_id(self) -> str:
        incoming = (self.headers.get("X-Request-Id") or "").strip()
        return incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex

    def _tenant(self) -> str | None:
        header = self.application.settings.api.tenant_header
        tenant = (self.headers.get(header) or "").strip()
        if not tenant:
            return None
        if not _TENANT_RE.match(tenant):
            raise ApiError(400, "invalid_tenant", f"{header} is malformed")
        return tenant

    def _read_json(self) -> dict[str, Any]:
        limit = self.application.settings.api.max_body_bytes
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ApiError(411, "length_required", "Content-Length is missing")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ApiError(400, "bad_request", "Content-Length is invalid") from exc
        if length <= 0:
            raise ApiError(400, "bad_request", "request body is empty")
        if length > limit:
            raise ApiError(413, "payload_too_large", f"request body exceeds the {limit} byte limit")

        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type != "application/json":
            raise ApiError(415, "unsupported_media_type", "Content-Type must be application/json")

        raw = self.rfile.read(length)
        if len(raw) > limit:
            raise ApiError(413, "payload_too_large", f"request body exceeds the {limit} byte limit")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, "invalid_json", "request body is not valid JSON") from exc
        if not isinstance(parsed, dict):
            raise ApiError(400, "invalid_json", "request body must be a JSON object")
        return parsed

    # ------------------------------------------------------------------ response helpers

    def _documents(self, query: str, request_id: str) -> None:
        params = parse_qs(query)
        try:
            limit = int((params.get("limit") or ["50"])[0])
            offset = int((params.get("offset") or ["0"])[0])
        except ValueError as exc:
            raise ApiError(400, "bad_request", "limit/offset must be integers") from exc
        if not 1 <= limit <= 200 or offset < 0:
            raise ApiError(400, "bad_request", "limit must be in 1..200 and offset must be >= 0")
        self._send_json(200, self.application.documents(limit, offset), request_id)

    def _jira_drafts(self, query: str, request_id: str) -> None:
        params = parse_qs(query)
        try:
            limit = int((params.get("limit") or ["50"])[0])
        except ValueError as exc:
            raise ApiError(400, "bad_request", "limit must be an integer") from exc
        if not 1 <= limit <= 200:
            raise ApiError(400, "bad_request", "limit must be in 1..200")
        status = (params.get("status") or [""])[0].strip() or None
        self._send_json(200, self.application.jira_drafts(status, limit), request_id)

    def _serve_index(self, request_id: str) -> None:
        static_dir = self.application.static_dir
        index_file = static_dir / "index.html" if static_dir is not None else None
        if index_file is None or not index_file.exists():
            raise ApiError(404, "not_found", "the UI file does not exist (web/index.html)")
        self._send_bytes(200, index_file.read_bytes(), "text/html; charset=utf-8", request_id)

    def _send_json(self, status: int, payload: Mapping[str, Any], request_id: str) -> None:
        body = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8", request_id)

    def _send_error(self, error: ApiError, request_id: str) -> None:
        self._send_json(
            error.status,
            {"error": {"code": error.code, "message": error.message}, "request_id": request_id},
            request_id,
        )

    def _send_bytes(self, status: int, body: bytes, content_type: str, request_id: str) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", request_id)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            # No CORS headers: the UI and the API are deployed same-origin, so cross-origin requests
            # are rejected by default (docs/07)
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # A browser cancelling a request is normal; do not print a stack trace
            pass

    def log_message(self, format: str, *args: Any) -> None:
        """The default access log writes to stderr; it is kept here, minus everything but the
        millisecond timestamp noise.

        Production should switch to structured logging (docs/08); locally a single line is kept so it
        is easy to tell whether a request arrived.
        """
        self.application.write_stderr(f"[api] {self.address_string()} {format % args}")


def create_server(application: Application, host: str | None = None, port: int | None = None) -> ThreadingHTTPServer:
    """Bind to the given address. ``port=0`` is for tests (the kernel assigns a free port)."""
    settings = application.settings.api
    handler = type("BoundHandler", (_Handler,), {"application": application})
    address = (host if host is not None else settings.host, port if port is not None else settings.port)
    return _Server(address, handler)


def serve(application: Application, host: str | None = None, port: int | None = None) -> None:
    server = create_server(application, host, port)
    bound_host, bound_port = server.server_address[:2]
    print(f"API started: http://{bound_host}:{bound_port}/")
    print(f"  health:   GET  /healthz")
    print(f"  search:   POST /v1/search")
    print(f"  Q&A:      POST /v1/ask")
    print(f"  docs:     GET  /v1/documents")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\ninterrupted, shutting down...")
    finally:
        server.shutdown()
        server.server_close()
        if application.store is not None:
            application.store.close()


__all__ = [
    "ALLOWED_FILTERS",
    "ApiError",
    "Application",
    "build_application",
    "create_server",
    "load_dataset",
    "serve",
    "validate_filters",
    "validate_query",
    "validate_top_k",
]
