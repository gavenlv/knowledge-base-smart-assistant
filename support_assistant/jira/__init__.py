"""Jira ticket assistant: read tickets -> retrieve -> draft -> manual confirmation / auto reply."""

from __future__ import annotations

from .client import JiraClient, JiraConfig, JiraError, JiraIssue, adf_text, to_adf
from .queue import DraftQueue
from .service import JiraDisabled, JiraService, JiraUnavailable, build_jira_service
from .triage import Draft, TicketTriager

__all__ = [
    "Draft",
    "DraftQueue",
    "JiraClient",
    "JiraConfig",
    "JiraDisabled",
    "JiraError",
    "JiraIssue",
    "JiraService",
    "JiraUnavailable",
    "TicketTriager",
    "adf_text",
    "build_jira_service",
    "to_adf",
]
