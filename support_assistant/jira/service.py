"""Ticket handling service: sync tickets, generate drafts, send after human confirmation.

Automatic sending and manual confirmation go through the same ``send`` path; the only differences are:
- the automatic path is invoked during sync and must satisfy both the global configuration switch and
  the draft gates;
- the manual path must be explicitly confirmed through the API/CLI (the API also requires
  ``confirm=true`` in the request body).

Failure semantics: when posting the Jira comment fails, the draft is **not** marked as sent; it stays
in draft with the error recorded. Ticket replies are not idempotent, so letting the operator retry
(possibly duplicating once) is preferable to recording "not sent" as "sent".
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
    """The ticket feature is not enabled or its configuration is incomplete."""


class JiraDisabled(JiraUnavailable):
    """Configuration is complete but the runtime switch is off (it can be turned on from the UI or API)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_state(path: Path) -> dict[str, Any]:
    """Read the runtime switch; a corrupt file is treated as "no persisted state" and the code falls
    back to the configured value instead of failing at startup."""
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

    # ------------------------------------------------------------------ switch

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> bool:
        """Runtime switch: once off, every ticket endpoint returns 503 and no ticket is read or
        replied to."""
        with self._lock:
            self._enabled = bool(enabled)
            try:
                _write_state(self.settings.state_path, self._enabled)
            except OSError as exc:
                # A failed write does not roll back the in-memory state: it still applies to this
                # process and only reverts to the configured value after a restart
                self.queue.record_event(
                    {"event": "jira.state_write_failed", "enabled": self._enabled, "error": str(exc)[:200]}
                )
        self.queue.record_event({"event": "jira.toggled", "enabled": self._enabled})
        return self._enabled

    def _ensure_enabled(self) -> None:
        if not self._enabled:
            raise JiraDisabled("ticket system is off: enable the switch in the UI, or run python scripts/jira.py on")

    # ------------------------------------------------------------------ sync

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
            raise JiraUnavailable("jira.jql or jira.projects is not configured, cannot sync tickets")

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
            except Exception as exc:  # noqa: BLE001 - one failing ticket must not abort the whole sync batch
                failed.append({"issue": issue.key, "reason": f"{type(exc).__name__}: {exc}"})
                self.queue.record_event({"event": "jira.draft_failed", "issue": issue.key, "error": str(exc)[:300]})
                continue

            self.queue.add(draft)
            created.append(draft.id)

            # Automatic sending needs both the global configuration switch and the draft's own gates;
            # both are off/not passing by default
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

    # ------------------------------------------------------------------ manual operations

    def send(self, draft_id: str, *, mode: str = "manual") -> Draft:
        self._ensure_enabled()
        if mode not in {"auto", "manual"}:
            raise ValueError("mode must be auto or manual")

        draft = self.queue.get(draft_id)
        if draft is None:
            raise KeyError(f"draft not found: {draft_id}")
        if draft.status != "draft":
            raise ValueError(f"draft status is {draft.status}, it cannot be sent again")

        comment = draft.comment(mode)
        try:
            self.client.add_comment(draft.issue_key, comment)
        except JiraError as exc:
            # Keep the draft status and record the reason: the failure can be retried, and "marked as
            # sent but never sent" cannot happen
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
                # The comment has already been posted, so a failed label update must not make the
                # caller believe the reply failed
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
            raise KeyError(f"draft not found: {draft_id}")
        if draft.status == "sent":
            raise ValueError("a sent draft cannot be revoked")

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
    """Assemble from configuration; returns None when credentials are incomplete, so the caller can
    report 503 explicitly instead of pretending success.

    When credentials are complete it always assembles, and the initial switch comes from
    "persisted state > configured jira.enabled": that lets the UI turn the ticket system on and off
    without editing config files or restarting the process.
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
