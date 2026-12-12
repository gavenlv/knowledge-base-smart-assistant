"""工单处理服务：同步工单、生成草稿、按人工确认发送。

自动发送与人工确认走同一条 ``send`` 路径，区别只在于：
- 自动路径在同步时调用，且必须同时满足「配置总开关 + 草稿门禁」；
- 人工路径必须由 API/CLI 显式确认（API 还要求请求体 ``confirm=true``）。

失败语义：调用 Jira 发评论失败时**不把草稿标成 sent**，而是保留 draft 并写入 error。
工单回复不是幂等的，宁可让操作者重试（可能重复一次），也不能把「没发出去」记成「已发」。
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..answer import Answerer
from ..retrieval import SearchService
from ..settings import JiraSettings, Settings
from .client import JiraClient, JiraConfig, JiraError
from .queue import DraftQueue
from .triage import Draft, TicketTriager


class JiraUnavailable(RuntimeError):
    """工单功能未启用或配置不完整。"""


class JiraDisabled(JiraUnavailable):
    """配置齐全但运行期开关是关闭状态（可由界面/接口 toggle 打开）。"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_state(path: Path) -> dict[str, Any]:
    """读运行期开关；文件损坏按「没有持久化状态」处理，退回配置值而不是启动失败。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_state(path: Path, enabled: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps({"enabled": enabled, "updated_at": _now()}, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


class JiraService:
    def __init__(
        self,
        settings: JiraSettings,
        client: JiraClient,
        triager: TicketTriager,
        queue: DraftQueue,
        *,
        enabled: bool = False,
    ) -> None:
        self.settings = settings
        self.client = client
        self.triager = triager
        self.queue = queue
        self._enabled = bool(enabled)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 开关

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> bool:
        """运行期开关：关闭后所有工单接口都返回 503，不会再有工单被读取或回复。"""
        with self._lock:
            self._enabled = bool(enabled)
            try:
                _write_state(self.settings.state_path, self._enabled)
            except OSError as exc:
                # 落盘失败不回滚内存状态：本次进程内仍然生效，只是重启后回到配置值
                self.queue.record_event(
                    {"event": "jira.state_write_failed", "enabled": self._enabled, "error": str(exc)[:200]}
                )
        self.queue.record_event({"event": "jira.toggled", "enabled": self._enabled})
        return self._enabled

    def _ensure_enabled(self) -> None:
        if not self._enabled:
            raise JiraDisabled("工单系统已关闭：在界面打开开关，或运行 python scripts/jira.py on")

    # ------------------------------------------------------------------ 同步

    def sync(
        self,
        *,
        jql: str | None = None,
        limit: int | None = None,
        auto_send: bool = False,
        tenant_id: str = "",
    ) -> dict[str, Any]:
        self._ensure_enabled()
        effective_jql = (jql or self.settings.resolved_jql()).strip()
        if not effective_jql:
            raise JiraUnavailable("未配置 jira.jql 或 jira.projects，无法同步工单")

        max_results = self.settings.max_results if limit is None else max(1, min(limit, 100))
        issues = self.client.search_issues(effective_jql, max_results=max_results)

        created: list[str] = []
        skipped: list[dict[str, str]] = []
        sent: list[str] = []
        failed: list[dict[str, str]] = []

        for issue in issues:
            if issue.is_done:
                skipped.append({"issue": issue.key, "reason": "done"})
                continue

            blocking = self.queue.find_blocking(issue.key)
            if blocking is not None:
                skipped.append({"issue": issue.key, "reason": f"existing:{blocking.status}"})
                continue

            try:
                draft = self.triager.draft(issue, tenant_id=tenant_id)
            except Exception as exc:  # noqa: BLE001 - 单张工单失败不应中断整批同步
                failed.append({"issue": issue.key, "reason": f"{type(exc).__name__}: {exc}"})
                self.queue.record_event({"event": "jira.draft_failed", "issue": issue.key, "error": str(exc)[:300]})
                continue

            self.queue.add(draft)
            created.append(draft.id)

            # 自动发送需要「配置总开关 + 草稿自身门禁」同时成立；两者都默认关闭/不通过
            if auto_send and self.settings.auto_send and draft.auto_send:
                try:
                    self.send(draft.id, mode="auto")
                    sent.append(draft.id)
                except (JiraError, ValueError) as exc:
                    failed.append({"issue": issue.key, "reason": str(exc)[:300]})

        summary = {
            "jql": effective_jql,
            "scanned": len(issues),
            "created": len(created),
            "skipped": skipped,
            "sent": len(sent),
            "failed": failed,
            "draft_ids": created,
        }
        self.queue.record_event(
            {
                "event": "jira.sync",
                "jql": effective_jql,
                "scanned": summary["scanned"],
                "created": summary["created"],
                "sent": summary["sent"],
                "auto_send": bool(auto_send and self.settings.auto_send),
            }
        )
        return summary

    # ------------------------------------------------------------------ 人工操作

    def send(self, draft_id: str, *, mode: str = "manual") -> Draft:
        self._ensure_enabled()
        if mode not in {"auto", "manual"}:
            raise ValueError("mode 只能是 auto 或 manual")

        draft = self.queue.get(draft_id)
        if draft is None:
            raise KeyError(f"草稿不存在：{draft_id}")
        if draft.status != "draft":
            raise ValueError(f"草稿当前状态为 {draft.status}，不能再次发送")

        comment = draft.comment(mode)
        try:
            self.client.add_comment(draft.issue_key, comment)
        except JiraError as exc:
            # 保留 draft 状态并记录原因：失败可重试，且不会出现「标了已发其实没发」
            self.queue.update(draft_id, error=str(exc)[:500])
            self.queue.record_event(
                {"event": "jira.send_failed", "draft": draft_id, "issue": draft.issue_key, "error": str(exc)[:300]}
            )
            raise

        label_error = ""
        if self.settings.mark_label:
            try:
                self.client.add_label(draft.issue_key, self.settings.mark_label)
            except JiraError as exc:
                # 评论已经发出，打标签失败不能反过来让调用方以为回复失败
                label_error = str(exc)[:200]
                self.queue.record_event(
                    {"event": "jira.label_failed", "issue": draft.issue_key, "label": self.settings.mark_label}
                )

        updated = self.queue.update(
            draft_id,
            status="sent",
            sent_at=_now(),
            mode=mode,
            error=label_error,
        )
        self.queue.record_event(
            {"event": "jira.sent", "draft": draft_id, "issue": draft.issue_key, "mode": mode}
        )
        return updated

    def reject(self, draft_id: str, reason: str = "") -> Draft:
        self._ensure_enabled()
        draft = self.queue.get(draft_id)
        if draft is None:
            raise KeyError(f"草稿不存在：{draft_id}")
        if draft.status == "sent":
            raise ValueError("已发送的草稿不能撤销")

        updated = self.queue.update(draft_id, status="rejected", error=reason[:500])
        self.queue.record_event({"event": "jira.rejected", "draft": draft_id, "issue": draft.issue_key})
        return updated

    def list(self, *, status: str | None = None, limit: int = 50) -> list[Draft]:
        self._ensure_enabled()
        return self.queue.list(status=status, limit=limit)


def build_jira_service(
    settings: Settings,
    searcher: SearchService,
    answerer: Answerer | None,
) -> JiraService | None:
    """按配置装配；凭据不全时返回 None，调用方用 503 明确告知，而不是假装成功。

    凭据齐全时总会装配，初始开关取「持久化状态 > 配置 jira.enabled」：这样界面可以在
    不改配置文件、不重启进程的前提下打开/关闭工单系统。
    """
    if not settings.jira.configured:
        return None
    client = JiraClient(
        JiraConfig(
            base_url=settings.jira.base_url,
            auth=settings.jira.auth,
            email=settings.jira.email,
            token=settings.jira.api_token,
            api_version=settings.jira.api_version,
            timeout_s=settings.jira.timeout_s,
        )
    )
    triager = TicketTriager(
        searcher=searcher,
        answerer=answerer,
        settings=settings.jira,
        retrieval=settings.retrieval,
    )
    state = _read_state(settings.jira.state_path)
    enabled = bool(state["enabled"]) if isinstance(state.get("enabled"), bool) else settings.jira.enabled
    return JiraService(
        settings.jira,
        client,
        triager,
        DraftQueue(settings.jira.queue_path),
        enabled=enabled,
    )


__all__ = ["JiraDisabled", "JiraService", "JiraUnavailable", "build_jira_service"]
