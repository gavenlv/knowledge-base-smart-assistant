"""Jira ticket integration (standard library only, covering just the read/write calls the ticket
assistant needs).

Design boundaries:

- **Read-only + comments (+ optional labels)**: tickets are never created or transitioned, so
  automation cannot push a ticket's state in the wrong direction;
- **No automatic retries**: a sync can be re-run, but duplicate comments are unacceptable. A failure
  must reach the caller, which decides what to do;
- **Redacted error messages**: only the status code and a summary of Jira's `errorMessages`, never
  the token;
- **ADF only needs to be "understandable"**: Jira Cloud v3 descriptions are ADF, so plain text is
  extracted recursively here; when writing comments, v3 uses a minimal ADF (paragraph + text) with no
  rich text editing.

Credentials come only from `jira.api_token` in `config/secrets.yaml` (or the environment), see the
client constructor.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping

ISSUE_FIELDS = "summary,description,status,project,labels,reporter,updated,created,issuetype"


class JiraError(RuntimeError):
    """A Jira call failed. ``status=0`` means a network-layer failure (no HTTP response received)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"Jira {status or 'network'}: {message}")
        self.status = status
        self.detail = message


def _clip(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "…"


def adf_text(node: Any) -> str:
    """Atlassian Document Format -> plain text.

    Only the node types commonly found in tickets are handled; unknown nodes have their ``content``
    extracted recursively, so a newly introduced node type can never turn a whole description into
    an empty string (losing ticket content is far worse than imperfect formatting).
    """
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, list):
        return "".join(adf_text(item) for item in node)
    if not isinstance(node, Mapping):
        return ""

    kind = node.get("type")
    if kind == "text":
        return str(node.get("text") or "")
    if kind in {"hardBreak", "rule"}:
        return "\n"
    if kind == "mention":
        return str((node.get("attrs") or {}).get("text") or "")
    if kind == "inlineCard":
        return str((node.get("attrs") or {}).get("url") or "")
    if kind == "mediaInline":
        return "[attachment]"

    body = adf_text(node.get("content") or [])
    if kind in {"paragraph", "heading", "codeBlock", "blockquote", "listItem", "tableRow", "tableCell"}:
        return body + "\n"
    return body


def _normalize_text(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.replace("\r\n", "\n").split("\n")]
    compact: list[str] = []
    for line in lines:
        if line or (compact and compact[-1]):
            compact.append(line)
    return "\n".join(compact).strip()


@dataclass(frozen=True)
class JiraConfig:
    base_url: str
    auth: str = "basic"
    email: str = ""
    token: str = field(default="", repr=False)
    api_version: int = 2
    timeout_s: float = 15.0

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(f"jira.base_url must be an http(s) URL, got {self.base_url!r}")
        if self.auth not in {"basic", "bearer", "none"}:
            raise ValueError("jira.auth must be one of basic / bearer / none")
        if self.api_version not in {2, 3}:
            raise ValueError("jira.api_version must be 2 or 3")
        if self.auth in {"basic", "bearer"} and not self.token.strip():
            raise ValueError("jira is enabled but api_token is missing (jira.api_token in config/secrets.yaml)")
        if self.auth == "basic" and not self.email.strip():
            raise ValueError("jira.email is required when jira.auth=basic")

    @property
    def rest_base(self) -> str:
        return self.base_url.rstrip("/") + f"/rest/api/{self.api_version}"

    @property
    def auth_headers(self) -> dict[str, str]:
        if self.auth == "basic":
            raw = f"{self.email}:{self.token}".encode("utf-8")
            return {"Authorization": "Basic " + base64.b64encode(raw).decode("ascii")}
        if self.auth == "bearer":
            return {"Authorization": f"Bearer {self.token}"}
        return {}


@dataclass(frozen=True)
class JiraIssue:
    key: str
    summary: str
    description: str
    status: str
    status_category: str
    project: str
    labels: tuple[str, ...]
    reporter: str
    updated: str
    url: str

    @property
    def is_done(self) -> bool:
        return self.status_category.lower() == "done"

    @property
    def query_text(self) -> str:
        """Text used for retrieval: summary + the first 800 characters of the description.

        Long descriptions are truncated instead of concatenated in full: tickets often carry large log
        dumps that would drown the actual symptom, and full text would make the retrieval cost of every
        sync unpredictable.
        """
        description = self.description.strip()
        if len(description) > 800:
            description = description[:800] + "…"
        return f"{self.summary}\n{description}".strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "summary": self.summary,
            "description": self.description,
            "status": self.status,
            "status_category": self.status_category,
            "project": self.project,
            "labels": list(self.labels),
            "reporter": self.reporter,
            "updated": self.updated,
            "url": self.url,
        }


def _parse_issue(payload: Mapping[str, Any], base_url: str) -> JiraIssue:
    key = str(payload.get("key") or "")
    fields = payload.get("fields") or {}
    if not isinstance(fields, Mapping):
        fields = {}

    description = fields.get("description")
    if isinstance(description, Mapping):
        text = _normalize_text(adf_text(description))
    else:
        text = _normalize_text(str(description or ""))

    status = fields.get("status") or {}
    status_name = str(status.get("name") or "") if isinstance(status, Mapping) else ""
    category = ""
    if isinstance(status, Mapping):
        category = str((status.get("statusCategory") or {}).get("key") or "")

    project = fields.get("project") or {}
    project_key = str(project.get("key") or "") if isinstance(project, Mapping) else ""
    reporter = fields.get("reporter") or {}
    reporter_name = ""
    if isinstance(reporter, Mapping):
        reporter_name = str(reporter.get("displayName") or reporter.get("name") or "")

    return JiraIssue(
        key=key,
        summary=str(fields.get("summary") or ""),
        description=text,
        status=status_name,
        status_category=category,
        project=project_key,
        labels=tuple(str(label) for label in (fields.get("labels") or ())),
        reporter=reporter_name,
        updated=str(fields.get("updated") or ""),
        url=f"{base_url.rstrip('/')}/browse/{key}",
    )


def to_adf(text: str) -> dict[str, Any]:
    """Wrap a plain-text comment in a minimal ADF (used for v3).

    Only paragraphs are split out; Markdown is not interpreted, since mistaking ``[1]`` or ``###``
    for formatting would actually change the content.
    """
    paragraphs: list[dict[str, Any]] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        lines = block.split("\n")
        content: list[dict[str, Any]] = []
        for index, line in enumerate(lines):
            if index:
                content.append({"type": "hardBreak"})
            if line:
                content.append({"type": "text", "text": line})
        paragraphs.append({"type": "paragraph", "content": content or [{"type": "text", "text": ""}]})
    return {"type": "doc", "version": 1, "content": paragraphs}


class JiraClient:
    """Jira REST client. Each method does exactly one thing; retries and idempotency are the caller's job."""

    def __init__(self, config: JiraConfig) -> None:
        self._config = config

    @property
    def config(self) -> JiraConfig:
        return self._config

    # ------------------------------------------------------------------ read

    def get_issue(self, key: str) -> JiraIssue:
        payload = self._request("GET", f"/issue/{urllib.parse.quote(key)}?fields={ISSUE_FIELDS}")
        return _parse_issue(payload, self._config.base_url)

    def search_issues(self, jql: str, *, max_results: int = 10) -> list[JiraIssue]:
        if not jql.strip():
            raise ValueError("JQL must not be empty (configure jira.jql or jira.projects)")
        query = urllib.parse.urlencode(
            {"jql": jql, "maxResults": max(1, min(max_results, 100)), "fields": ISSUE_FIELDS}
        )
        try:
            payload = self._request("GET", f"/search?{query}")
        except JiraError as exc:
            # Jira Cloud has retired /search; the new endpoint is /search/jql. Fall back only on
            # 404/410: authentication or syntax errors are still raised as-is, so the fallback never
            # hides a real problem.
            if exc.status not in {404, 410}:
                raise
            payload = self._request("GET", f"/search/jql?{query}")
        issues = payload.get("issues") or []
        return [_parse_issue(issue, self._config.base_url) for issue in issues]

    # ------------------------------------------------------------------ write

    def add_comment(self, key: str, body: str) -> str:
        if self._config.api_version >= 3:
            payload: dict[str, Any] = {"body": to_adf(body)}
        else:
            payload = {"body": body}
        result = self._request("POST", f"/issue/{urllib.parse.quote(key)}/comment", payload)
        return str(result.get("id") or "")

    def add_label(self, key: str, label: str) -> bool:
        """Append a label. The caller decides whether to ignore a failure: once the reply has been
        posted, a failed label update must not be reported as an error."""
        label = label.strip()
        if not label:
            return False
        current = self._request("GET", f"/issue/{urllib.parse.quote(key)}?fields=labels")
        fields = current.get("fields") or {}
        labels = [str(item) for item in (fields.get("labels") or ())]
        if label in labels:
            return True
        labels.append(label)
        self._request("PUT", f"/issue/{urllib.parse.quote(key)}", {"fields": {"labels": labels}})
        return True

    # ------------------------------------------------------------------ HTTP

    def _request(self, method: str, suffix: str, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        url = self._config.rest_base + suffix
        headers = {"Accept": "application/json", **self._config.auth_headers}
        data = None
        if payload is not None:
            data = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self._config.timeout_s) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raise JiraError(exc.code, _describe_http_error(exc)) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise JiraError(0, f"cannot connect to Jira: {_clip(str(reason), 160)}") from None

        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            raise JiraError(0, "Jira did not return JSON (check that base_url points at the Jira root path)") from None
        return parsed if isinstance(parsed, dict) else {}


def _describe_http_error(exc: urllib.error.HTTPError) -> str:
    """Extract human-readable information from an error response, with a length limit.

    Request headers are neither read nor echoed: when authentication fails, the main thing to avoid
    is leaking Authorization into the logs.
    """
    try:
        raw = exc.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - if the error body cannot be read, degrade to the status description
        return str(exc.reason or "")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return _clip(raw)

    if isinstance(payload, Mapping):
        messages = payload.get("errorMessages") or []
        errors = payload.get("errors") or {}
        parts = [str(item) for item in messages]
        if isinstance(errors, Mapping):
            parts.extend(f"{name}: {value}" for name, value in errors.items())
        if parts:
            return _clip("; ".join(parts))
    return _clip(raw)


__all__ = [
    "ISSUE_FIELDS",
    "JiraClient",
    "JiraConfig",
    "JiraError",
    "JiraIssue",
    "adf_text",
    "to_adf",
]
