"""Jira 工单对接（标准库实现，只覆盖工单助手需要的读写操作）。

设计边界：

- **只读 + 评论（+ 可选标签）**：不创建/流转工单，避免自动化把工单状态带偏；
- **不做自动重试**：同步可重跑，但重复发表评论不可接受。失败必须让调用方看到并决定；
- **错误信息脱敏**：只保留状态码与 Jira 的 `errorMessages` 摘要，绝不带 token；
- **ADF 只做「读得懂」**：Jira Cloud v3 的 description 是 ADF，这里递归抽纯文本；
  写评论时 v3 用最小 ADF（段落 + 文本），不做富文本编辑。

凭据只从 `config/secrets.yaml` 的 `jira.api_token`（或环境变量）来，见 client 构造。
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
    """Jira 调用失败。``status=0`` 表示网络层失败（未拿到 HTTP 响应）。"""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"Jira {status or 'network'}: {message}")
        self.status = status
        self.detail = message


def _clip(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "…"


def adf_text(node: Any) -> str:
    """Attassian Document Format → 纯文本。

    只处理工单里常见的节点；未知节点递归取其 ``content``，保证不会因为某个新节点
    让整段描述变成空字符串（那会导致工单内容丢失，比格式不完美严重得多）。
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
        return "[附件]"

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
            raise ValueError(f"jira.base_url 必须是 http(s) 地址，收到 {self.base_url!r}")
        if self.auth not in {"basic", "bearer", "none"}:
            raise ValueError("jira.auth 只能是 basic / bearer / none")
        if self.api_version not in {2, 3}:
            raise ValueError("jira.api_version 只能是 2 或 3")
        if self.auth in {"basic", "bearer"} and not self.token.strip():
            raise ValueError("jira 已启用但缺少 api_token（config/secrets.yaml 的 jira.api_token）")
        if self.auth == "basic" and not self.email.strip():
            raise ValueError("jira.auth=basic 时必须配置 jira.email")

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
        """给检索用的文本：标题 + 描述前 800 字符。

        描述过长时截断而不是全量拼接：工单里常有大段日志，全量会把真正的现象淹掉，
        也会让每次同步的检索成本不可控。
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
    """把纯文本评论包成最小 ADF（v3 用）。

    只拆段落，不解释 Markdown：误把 ``[1]``、``###`` 当成格式反而会改变内容。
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
    """Jira REST 客户端。每个方法只做一件事，重试与幂等由上层决定。"""

    def __init__(self, config: JiraConfig) -> None:
        self._config = config

    @property
    def config(self) -> JiraConfig:
        return self._config

    # ------------------------------------------------------------------ 读

    def get_issue(self, key: str) -> JiraIssue:
        payload = self._request("GET", f"/issue/{urllib.parse.quote(key)}?fields={ISSUE_FIELDS}")
        return _parse_issue(payload, self._config.base_url)

    def search_issues(self, jql: str, *, max_results: int = 10) -> list[JiraIssue]:
        if not jql.strip():
            raise ValueError("JQL 不能为空（配置 jira.jql 或 jira.projects）")
        query = urllib.parse.urlencode(
            {"jql": jql, "maxResults": max(1, min(max_results, 100)), "fields": ISSUE_FIELDS}
        )
        try:
            payload = self._request("GET", f"/search?{query}")
        except JiraError as exc:
            # Jira Cloud 已下线 /search，新端点是 /search/jql；仅在 404/410 时回退，
            # 鉴权/语法错误仍按原错误抛出，避免用「回退」掩盖真实问题。
            if exc.status not in {404, 410}:
                raise
            payload = self._request("GET", f"/search/jql?{query}")
        issues = payload.get("issues") or []
        return [_parse_issue(issue, self._config.base_url) for issue in issues]

    # ------------------------------------------------------------------ 写

    def add_comment(self, key: str, body: str) -> str:
        if self._config.api_version >= 3:
            payload: dict[str, Any] = {"body": to_adf(body)}
        else:
            payload = {"body": body}
        result = self._request("POST", f"/issue/{urllib.parse.quote(key)}/comment", payload)
        return str(result.get("id") or "")

    def add_label(self, key: str, label: str) -> bool:
        """追加标签。失败由调用方决定是否忽略：回复已发出时不该因为打标签失败而报错。"""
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
            raise JiraError(0, f"无法连接 Jira：{_clip(str(reason), 160)}") from None

        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            raise JiraError(0, "Jira 返回的不是 JSON（检查 base_url 是否指向 Jira 根路径）") from None
        return parsed if isinstance(parsed, dict) else {}


def _describe_http_error(exc: urllib.error.HTTPError) -> str:
    """从错误响应里提取人类可读信息，并限制长度。

    不读取也不回显请求头：鉴权失败时最需要避免的是把 Authorization 带进日志。
    """
    try:
        raw = exc.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - 读取错误体失败时退化为状态描述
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
            return _clip("；".join(parts))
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
