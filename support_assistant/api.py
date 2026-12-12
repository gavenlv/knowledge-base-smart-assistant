"""HTTP API（标准库 ``http.server``，零第三方依赖）。

契约按 docs/04 §6，安全边界按 docs/07：

- ``GET  /healthz``        进程/索引/能力状态（不探测外部端点，必须便宜）
- ``POST /v1/search``      检索（不需要模型，无 Key 也能用）
- ``POST /v1/ask``         检索 + 带引用回答（需要 LLM Key，缺失时 503 而不是假装成功）
- ``GET  /v1/documents``   文档目录（来自存储层）
- ``POST /v1/feedback``    反馈（写审计）
- ``GET  /``               单文件界面（``web/index.html``）

五条硬约束，全部在代码里强制而不是靠文档：

1. **请求体有上限**（``api.max_body_bytes``）：单进程同步处理，一个大请求就能占满一个线程；
2. **租户只认请求头**（``X-Tenant-Id``）：请求体里的 ``tenant_id`` 一律忽略，否则任何调用方
   都能通过改 JSON 越权（docs/04 §3）；
3. **不回显密钥**：``/healthz`` 只报告「是否已配置」，不返回掩码后的 Key 片段；
4. **错误不泄漏内部结构**：统一 ``{"error": {"code","message"}}``，不带堆栈与上游响应体；
5. **审计失败不影响主流程**：留痕写入异常只打日志，不能让一次检索因为磁盘满而 500。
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
_DRAFT_STATUSES = frozenset({"draft", "sent", "rejected", "failed"})

ALLOWED_FILTERS = frozenset({"version_label", "path_prefix", "doc_type", "include_deprecated"})
ALLOWED_REASON_TAGS = frozenset({"wrong_answer", "outdated", "too_vague", "not_found", "other"})
MAX_COMMENT_CHARS = 1000


class ApiError(Exception):
    """带 HTTP 状态与稳定错误码的业务异常。"""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass
class Application:
    """进程级共享状态：索引、流水线、嵌入客户端、回答器、存储。

    所有字段在启动时装配好，请求处理只读不写（审计除外），因此多线程下不需要加锁。
    """

    settings: Settings
    index: SearchIndex
    pipeline: RerankPipeline
    embedder: EmbeddingClient | None = None
    answerer: Answerer | None = None
    store: Store | None = None
    jira: JiraService | None = None
    static_dir: Path | None = None
    write_stderr: Callable[[str], None] = field(default=lambda message: print(message, file=sys.stderr))

    # ------------------------------------------------------------------ 对外操作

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
                # 只报告是否配置，绝不回显 Key（哪怕是掩码片段）
                "api_key_configured": self.settings.has_api_key,
            },
            "store": {"kind": self.store.kind if self.store is not None else None},
            "jira": self.jira_status(),
        }

    def jira_status(self) -> dict[str, Any]:
        """只报告状态与策略，不泄漏任何凭据。

        ``enabled`` 是**运行期开关**（可 toggle），``configured`` 表示凭据/地址是否齐全。
        """
        return {
            "enabled": bool(self.jira is not None and self.jira.is_enabled),
            "configured": self.jira is not None,
            # 自动回复默认关闭；这里只报告策略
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
        if self.answerer is None:
            raise ApiError(
                503,
                "model_unavailable",
                "未配置 LLM API Key，仅支持检索模式。请在 config/settings.local.yaml 填 llm.api_key"
                "或设置环境变量 LLM_API_KEY。",
            )

        ranked, outcome, vector_info, took_ms = self._run(query, top_k, filters)
        answer = self.answerer.answer(query, ranked)
        if answer.refused and answer.reason == "模型调用失败":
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
            except Exception as exc:  # noqa: BLE001 - 存储错误统一转成 503
                raise ApiError(503, "store_error", f"读取文档目录失败：{type(exc).__name__}") from exc
            return {"documents": documents, "count": total, "offset": offset}

        # 没有存储时从索引聚合：保证「只建了索引」的部署也能看到文档目录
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
            raise ApiError(400, "invalid_rating", "rating 只能是 1 或 -1")

        request_id = str(payload.get("request_id") or "").strip()
        if not _REQUEST_ID_RE.match(request_id):
            raise ApiError(400, "invalid_request_id", "request_id 缺失或格式非法")

        reason_tag = payload.get("reason_tag")
        if reason_tag is not None and reason_tag not in ALLOWED_REASON_TAGS:
            raise ApiError(400, "invalid_reason_tag", f"reason_tag 只能是 {sorted(ALLOWED_REASON_TAGS)}")

        comment = payload.get("comment")
        if comment is not None:
            if not isinstance(comment, str) or len(comment) > MAX_COMMENT_CHARS:
                raise ApiError(400, "invalid_comment", f"comment 必须是 ≤{MAX_COMMENT_CHARS} 字符的字符串")

        chunk_ids = payload.get("chunk_ids") or []
        if not isinstance(chunk_ids, list) or len(chunk_ids) > 20 or not all(
            isinstance(item, str) and len(item) <= 200 for item in chunk_ids
        ):
            raise ApiError(400, "invalid_chunk_ids", "chunk_ids 必须是不超过 20 条的字符串数组")

        if self.store is None:
            raise ApiError(503, "store_unavailable", "未启用存储，反馈无法留痕")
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
            self.write_stderr(f"[feedback] 写入失败：{type(exc).__name__}: {exc}")
            raise ApiError(503, "store_error", "反馈写入失败") from exc
        return {"ok": True, "request_id": request_id}

    # ------------------------------------------------------------------ Jira 工单

    def jira_sync(self, payload: Mapping[str, Any], tenant_id: str | None) -> dict[str, Any]:
        """拉取工单并生成草稿。``auto_send`` 只是「允许尝试」，仍需配置总开关与草稿门禁。"""
        service = self._require_jira()

        jql = payload.get("jql")
        if jql is not None and (not isinstance(jql, str) or len(jql) > 1000):
            raise ApiError(400, "invalid_jql", "jql 必须是不超过 1000 字符的字符串")

        limit = payload.get("limit")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100):
            raise ApiError(400, "invalid_limit", "limit 必须是 1..100 的整数")

        auto_send = payload.get("auto_send", False)
        if not isinstance(auto_send, bool):
            raise ApiError(400, "invalid_auto_send", "auto_send 必须是布尔值")

        try:
            return service.sync(jql=jql, limit=limit, auto_send=auto_send, tenant_id=tenant_id or "")
        except JiraDisabled as exc:
            raise ApiError(503, "jira_disabled", str(exc)) from exc
        except JiraUnavailable as exc:
            raise ApiError(503, "jira_unavailable", str(exc)) from exc
        except JiraError as exc:
            raise ApiError(502, "jira_error", str(exc)) from exc

    def jira_set_enabled(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """运行期开关：只要求凭据齐全，不要求当前是打开状态（否则关掉之后就再也打不开）。"""
        service = self._jira_service()
        enabled = payload.get("enabled")
        if not isinstance(enabled, bool):
            raise ApiError(400, "invalid_enabled", "enabled 必须是布尔值")
        service.set_enabled(enabled)
        return {"jira": self.jira_status()}

    def jira_drafts(self, status: str | None, limit: int) -> dict[str, Any]:
        service = self._require_jira()
        if status and status not in _DRAFT_STATUSES:
            raise ApiError(400, "invalid_status", f"status 只能是 {sorted(_DRAFT_STATUSES)}")
        drafts = service.list(status=status or None, limit=limit)
        return {"drafts": [draft.to_dict() for draft in drafts], "count": len(drafts)}

    def jira_confirm(self, draft_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        service = self._require_jira()
        # 人工确认必须显式：防止前端误触或跨站表单直接触发对外发言
        if payload.get("confirm") is not True:
            raise ApiError(400, "confirmation_required", '发送前必须显式确认：请求体传 {"confirm": true}')
        try:
            draft = service.send(draft_id, mode="manual")
        except KeyError as exc:
            raise ApiError(404, "draft_not_found", "草稿不存在") from exc
        except ValueError as exc:
            raise ApiError(409, "draft_conflict", str(exc)) from exc
        except JiraError as exc:
            raise ApiError(502, "jira_error", str(exc)) from exc
        return {"draft": draft.to_dict()}

    def jira_reject(self, draft_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        service = self._require_jira()
        reason = payload.get("reason") or ""
        if not isinstance(reason, str) or len(reason) > 500:
            raise ApiError(400, "invalid_reason", "reason 必须是不超过 500 字符的字符串")
        try:
            draft = service.reject(draft_id, reason=reason)
        except KeyError as exc:
            raise ApiError(404, "draft_not_found", "草稿不存在") from exc
        except ValueError as exc:
            raise ApiError(409, "draft_conflict", str(exc)) from exc
        return {"draft": draft.to_dict()}

    def _jira_service(self) -> JiraService:
        if self.jira is None:
            raise ApiError(
                503,
                "jira_unavailable",
                "Jira 工单对接未配置：需要 jira.base_url 与 secrets 中的 jira.api_token",
            )
        return self.jira

    def _require_jira(self) -> JiraService:
        service = self._jira_service()
        if not service.is_enabled:
            raise ApiError(
                503,
                "jira_disabled",
                '工单系统已关闭：先打开开关（POST /v1/jira/enable，请求体 {"enabled": true}）',
            )
        return service

    # ------------------------------------------------------------------ 内部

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

    def audit(self, request_id: str, tenant_id: str | None, query: str, filters: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
        """写检索留痕。失败只打日志：审计是旁路，不能反过来影响可服务性。"""
        if self.store is None:
            return
        stats = payload.get("stats") or {}
        items = payload.get("items") or []
        try:
            self.store.record_search(
                {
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
            )
        except Exception as exc:  # noqa: BLE001
            self.write_stderr(f"[audit] 写入失败：{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- 校验


def validate_query(raw: Any, max_chars: int) -> str:
    if not isinstance(raw, str):
        raise ApiError(400, "invalid_query", "query 必须是字符串")
    query = raw.strip()
    if not query:
        raise ApiError(400, "invalid_query", "query 不能为空")
    if len(query) > max_chars:
        raise ApiError(400, "query_too_long", f"query 超过 {max_chars} 字符上限")
    if "\x00" in query:
        raise ApiError(400, "invalid_query", "query 含非法字符")
    return query


def validate_top_k(raw: Any, default: int, maximum: int) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ApiError(400, "invalid_top_k", "top_k 必须是整数")
    if not 1 <= raw <= maximum:
        raise ApiError(400, "invalid_top_k", f"top_k 必须在 1..{maximum}")
    return raw


def validate_filters(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ApiError(400, "invalid_filters", "filters 必须是对象")

    unknown = set(raw) - ALLOWED_FILTERS
    if unknown:
        # 严格拒绝未知字段：静默忽略会让调用方以为过滤生效了
        raise ApiError(400, "invalid_filters", f"不支持的过滤字段：{sorted(unknown)}")

    def string_list(name: str, max_items: int, max_len: int) -> list[str]:
        value = raw.get(name)
        if value is None:
            return []
        if not isinstance(value, list) or len(value) > max_items:
            raise ApiError(400, "invalid_filters", f"{name} 必须是不超过 {max_items} 条的数组")
        if not all(isinstance(item, str) and 0 < len(item) <= max_len for item in value):
            raise ApiError(400, "invalid_filters", f"{name} 的元素必须是不超过 {max_len} 字符的字符串")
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
            raise ApiError(400, "invalid_filters", f"doc_type 非法：{invalid}")
        filters["doc_type"] = doc_types

    include_deprecated = raw.get("include_deprecated")
    if include_deprecated is not None:
        if not isinstance(include_deprecated, bool):
            raise ApiError(400, "invalid_filters", "include_deprecated 必须是布尔值")
        filters["include_deprecated"] = include_deprecated
    return filters


def _doc_type(path: str) -> str:
    suffix = Path(path).suffix
    return suffix[1:].lower() if suffix else "md"


# --------------------------------------------------------------------------- 装配


def load_dataset(settings: Settings) -> dict[str, Any]:
    """读取索引文件，并把向量文件（若存在）一并装进同一份 payload。

    返回结构同时满足 ``SearchIndex`` 与 ``Store.save_index`` 的需要，
    因此「启动即落库」不需要第二条转换路径。
    """
    index_path = settings.ingest.index_path
    if not index_path.exists():
        raise FileNotFoundError(f"索引不存在：{index_path}（先运行 python scripts/build_index.py）")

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
    static_dir: Path | None = None,
) -> Application:
    """装配运行期对象。测试可以传入任意已构造好的组件。"""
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
            # 配置不完整时不让整个服务起不来：检索/问答仍可用，工单接口返回 503
            print(f"[jira] 配置无效，工单功能未启用：{exc}", file=sys.stderr)
            jira = None

    return Application(
        settings=settings,
        index=index,
        pipeline=pipeline,
        embedder=embedder,
        answerer=answerer,
        store=store,
        jira=jira,
        static_dir=static_dir or settings.api.static_dir,
    )


# --------------------------------------------------------------------------- HTTP


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        """浏览器关连接是常态，不该刷一屏堆栈把真正的错误淹掉。"""
        error = sys.exc_info()[1]
        if isinstance(error, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "SupportAssistant/1.0"
    # 慢连接（只发一半请求体）不能永久占住一个线程；超时后由 socketserver 关闭
    timeout = 15
    application: Application  # 由 create_server 绑定

    # ------------------------------------------------------------------ 路由

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定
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
            elif route.path == "/v1/search":
                raise ApiError(405, "method_not_allowed", "请使用 POST /v1/search")
            elif route.path == "/v1/jira/sync":
                raise ApiError(405, "method_not_allowed", "请使用 POST /v1/jira/sync")
            elif route.path == "/v1/jira/enable":
                raise ApiError(405, "method_not_allowed", "请使用 POST /v1/jira/enable")
            elif route.path == "/favicon.ico":
                self._send_bytes(204, b"", "image/x-icon", request_id)
            else:
                raise ApiError(404, "not_found", "未知路径")
        except ApiError as exc:
            self._send_error(exc, request_id)
        except Exception as exc:  # noqa: BLE001 - 兜底：绝不把堆栈返回给调用方
            self.application.write_stderr(f"[api] GET {self.path} 失败：{type(exc).__name__}: {exc}")
            self._send_error(ApiError(500, "internal_error", "服务内部错误"), request_id)

    def do_POST(self) -> None:  # noqa: N802
        request_id = self._request_id()
        try:
            route = urlsplit(self.path)
            action = _JIRA_DRAFT_ACTION_RE.match(route.path)
            if route.path not in {
                "/v1/search",
                "/v1/ask",
                "/v1/feedback",
                "/v1/jira/sync",
                "/v1/jira/enable",
            } and action is None:
                if route.path in {"/healthz", "/v1/documents", "/", "/v1/jira/drafts"}:
                    raise ApiError(405, "method_not_allowed", "该路径只支持 GET")
                raise ApiError(404, "not_found", "未知路径")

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
            self.application.write_stderr(f"[api] POST {self.path} 失败：{type(exc).__name__}: {exc}")
            self._send_error(ApiError(500, "internal_error", "服务内部错误"), request_id)

    # ------------------------------------------------------------------ 请求辅助

    def _request_id(self) -> str:
        incoming = (self.headers.get("X-Request-Id") or "").strip()
        return incoming if _REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex

    def _tenant(self) -> str | None:
        header = self.application.settings.api.tenant_header
        tenant = (self.headers.get(header) or "").strip()
        if not tenant:
            return None
        if not _TENANT_RE.match(tenant):
            raise ApiError(400, "invalid_tenant", f"{header} 格式非法")
        return tenant

    def _read_json(self) -> dict[str, Any]:
        limit = self.application.settings.api.max_body_bytes
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ApiError(411, "length_required", "缺少 Content-Length")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ApiError(400, "bad_request", "Content-Length 非法") from exc
        if length <= 0:
            raise ApiError(400, "bad_request", "请求体为空")
        if length > limit:
            raise ApiError(413, "payload_too_large", f"请求体超过 {limit} 字节上限")

        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type != "application/json":
            raise ApiError(415, "unsupported_media_type", "Content-Type 必须是 application/json")

        raw = self.rfile.read(length)
        if len(raw) > limit:
            raise ApiError(413, "payload_too_large", f"请求体超过 {limit} 字节上限")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, "invalid_json", "请求体不是合法 JSON") from exc
        if not isinstance(parsed, dict):
            raise ApiError(400, "invalid_json", "请求体必须是 JSON 对象")
        return parsed

    # ------------------------------------------------------------------ 响应辅助

    def _documents(self, query: str, request_id: str) -> None:
        params = parse_qs(query)
        try:
            limit = int((params.get("limit") or ["50"])[0])
            offset = int((params.get("offset") or ["0"])[0])
        except ValueError as exc:
            raise ApiError(400, "bad_request", "limit/offset 必须是整数") from exc
        if not 1 <= limit <= 200 or offset < 0:
            raise ApiError(400, "bad_request", "limit 必须在 1..200，offset 必须 >= 0")
        self._send_json(200, self.application.documents(limit, offset), request_id)

    def _jira_drafts(self, query: str, request_id: str) -> None:
        params = parse_qs(query)
        try:
            limit = int((params.get("limit") or ["50"])[0])
        except ValueError as exc:
            raise ApiError(400, "bad_request", "limit 必须是整数") from exc
        if not 1 <= limit <= 200:
            raise ApiError(400, "bad_request", "limit 必须在 1..200")
        status = (params.get("status") or [""])[0].strip() or None
        self._send_json(200, self.application.jira_drafts(status, limit), request_id)

    def _serve_index(self, request_id: str) -> None:
        static_dir = self.application.static_dir
        index_file = static_dir / "index.html" if static_dir is not None else None
        if index_file is None or not index_file.exists():
            raise ApiError(404, "not_found", "界面文件不存在（web/index.html）")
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
            # 不设 CORS 头：界面与 API 同源部署，跨域默认拒绝（docs/07）
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # 浏览器取消请求是正常现象，不打印堆栈
            pass

    def log_message(self, format: str, *args: Any) -> None:
        """默认访问日志会写 stderr；这里保留但去掉毫秒时间戳噪声以外的内容。

        生产应换成结构化日志（docs/08），本地保留一行便于排查请求是否到达。
        """
        self.application.write_stderr(f"[api] {self.address_string()} {format % args}")


def create_server(application: Application, host: str | None = None, port: int | None = None) -> ThreadingHTTPServer:
    """绑定到指定地址。``port=0`` 用于测试（由内核分配可用端口）。"""
    settings = application.settings.api
    handler = type("BoundHandler", (_Handler,), {"application": application})
    address = (host if host is not None else settings.host, port if port is not None else settings.port)
    return _Server(address, handler)


def serve(application: Application, host: str | None = None, port: int | None = None) -> None:
    server = create_server(application, host, port)
    bound_host, bound_port = server.server_address[:2]
    print(f"API 已启动：http://{bound_host}:{bound_port}/")
    print(f"  健康检查：GET  /healthz")
    print(f"  检索：    POST /v1/search")
    print(f"  问答：    POST /v1/ask")
    print(f"  文档：    GET  /v1/documents")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n收到中断，正在关闭…")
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
