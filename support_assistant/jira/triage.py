"""工单分诊：把一张 Jira 工单变成「可审阅的回复草稿」，并决定能否自动发送。

这里刻意把「生成」和「是否允许自动发送」分开：
- 生成只依赖检索与回答层，任何配置下都能产出草稿（没有 LLM 时退化为候选资料清单）；
- 自动发送是一组**保守的硬门禁**，默认不可能通过：``auto_send`` 关闭、项目白名单为空、
  证据不足或引用不够都会留在 ``blockers`` 里，等人看一眼。

门禁不通过时草稿仍然保留——这让系统在没有自信时依然有用（人只需要改几行），
比直接不回复更有价值，也比硬着头皮自动回复安全得多。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from ..answer import Answer, Answerer
from ..rerank.types import RankedCandidate
from ..retrieval import SearchService
from ..settings import JiraSettings, RetrievalSettings
from .client import JiraIssue

AUTO_HEADER = "> 本回复由支持助手自动生成，依据知识库资料；如与实际情况不符，请直接回复更正。"
MANUAL_HEADER = "> 本回复由支持助手起草，已由支持人员确认后发布。"
NO_LLM_HEADER = "> 未能生成结论（未配置模型），以下是检索到的相关资料，请人工补充回复。"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _CandidateCitation:
    """没有模型时把检索结果伪装成引用结构，保证前端/队列只有一种引用形状。"""

    def __init__(self, number: int, candidate: Any) -> None:
        self.number = number
        self.chunk_id = candidate.chunk_id
        self.path = candidate.path
        self.title = candidate.title
        self.version_label = candidate.version_label
        self.deprecated = candidate.deprecated
        self.url = candidate.url

    def to_dict(self) -> dict[str, Any]:
        return {
            "number": self.number,
            "chunk_id": self.chunk_id,
            "path": self.path,
            "title": self.title,
            "version_label": self.version_label,
            "deprecated": self.deprecated,
            "url": self.url,
        }


@dataclass(frozen=True)
class Draft:
    """一条待发布的工单回复。``body`` 不含「自动/人工」声明，声明在发送时按 mode 加。"""

    id: str
    issue_key: str
    issue_url: str
    summary: str
    project: str
    body: str
    status: str = "draft"
    mode: str = "manual"
    blockers: tuple[str, ...] = ()
    auto_send: bool = False
    citations: tuple[dict[str, Any], ...] = ()
    tier: str = ""
    vector_state: str = ""
    tenant_id: str = ""
    created_at: str = ""
    sent_at: str = ""
    error: str = ""

    def comment(self, mode: str | None = None) -> str:
        effective = mode or self.mode
        if effective == "auto":
            header = AUTO_HEADER
        elif self.body.startswith(NO_LLM_HEADER):
            header = ""
        else:
            header = MANUAL_HEADER
        marker = f"<!-- support-assistant:{self.id} -->"
        return "\n\n".join(part for part in (header, self.body, marker) if part)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "issue_key": self.issue_key,
            "issue_url": self.issue_url,
            "summary": self.summary,
            "project": self.project,
            "body": self.body,
            "status": self.status,
            "mode": self.mode,
            "blockers": list(self.blockers),
            "auto_send": self.auto_send,
            "citations": list(self.citations),
            "tier": self.tier,
            "vector_state": self.vector_state,
            "tenant_id": self.tenant_id,
            "created_at": self.created_at,
            "sent_at": self.sent_at,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Draft":
        return cls(
            id=str(payload.get("id") or ""),
            issue_key=str(payload.get("issue_key") or ""),
            issue_url=str(payload.get("issue_url") or ""),
            summary=str(payload.get("summary") or ""),
            project=str(payload.get("project") or ""),
            body=str(payload.get("body") or ""),
            status=str(payload.get("status") or "draft"),
            mode=str(payload.get("mode") or "manual"),
            blockers=tuple(str(item) for item in (payload.get("blockers") or ())),
            auto_send=bool(payload.get("auto_send")),
            citations=tuple(dict(item) for item in (payload.get("citations") or ())),
            tier=str(payload.get("tier") or ""),
            vector_state=str(payload.get("vector_state") or ""),
            tenant_id=str(payload.get("tenant_id") or ""),
            created_at=str(payload.get("created_at") or ""),
            sent_at=str(payload.get("sent_at") or ""),
            error=str(payload.get("error") or ""),
        )


@dataclass
class TicketTriager:
    """检索 + 回答 + 门禁。构造后无状态，可在请求间共享。"""

    searcher: SearchService
    answerer: Answerer | None
    settings: JiraSettings
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)

    def draft(self, issue: JiraIssue, *, tenant_id: str = "") -> Draft:
        query = issue.query_text
        outcome, vector_info = self.searcher.search_with_meta(query, top_k=self.retrieval.top_k)
        ranked = list(outcome.results)

        answer: Answer | None = None
        if self.answerer is not None and ranked:
            answer = self.answerer.answer(f"工单 {issue.key}：{query}", ranked)

        citations = self._citations(answer, ranked)
        body = self._compose(answer, citations)
        blockers = self._blockers(issue, ranked, answer, citations, body, answer.text if answer else "")
        auto_send = bool(self.settings.auto_send and not blockers)

        return Draft(
            id=uuid.uuid4().hex,
            issue_key=issue.key,
            issue_url=issue.url,
            summary=issue.summary,
            project=issue.project,
            body=body,
            blockers=tuple(blockers),
            auto_send=auto_send,
            citations=tuple(citation.to_dict() for citation in citations),
            tier=outcome.tier,
            vector_state=str(vector_info.get("state") or ""),
            tenant_id=tenant_id or self.settings.tenant_id,
            created_at=_now(),
        )

    # ------------------------------------------------------------------ 组装

    def _citations(self, answer: Answer | None, ranked: Sequence[RankedCandidate]) -> list[Any]:
        if answer is not None and answer.citations:
            return list(answer.citations)
        # 没有模型时用检索结果的前几条当「候选资料」，结构保持一致便于前端复用
        return [_CandidateCitation(index, item.candidate) for index, item in enumerate(ranked[:5], start=1)]

    def _compose(self, answer: Answer | None, citations: Sequence[Any]) -> str:
        if answer is None:
            text = NO_LLM_HEADER
        else:
            text = answer.text.strip()
            if answer.refused and answer.reason != "没有检索到可用资料":
                # 模型失败与「证据不足」要区分：前者是运维问题，后者是知识缺口
                text = f"> 自动生成失败（{answer.reason}），以下为检索到的相关资料，请人工补充。\n\n{text}"

        references = []
        seen: set[str] = set()
        for citation in citations:
            if citation.path in seen:
                continue
            seen.add(citation.path)
            flag = "（已废弃）" if citation.deprecated else ""
            version = f" [{citation.version_label}]" if citation.version_label else ""
            location = citation.url or citation.path
            references.append(f"{citation.number}. {citation.title}{version}{flag} — {location}")
            if len(references) >= 5:
                break

        body = text
        if references:
            body = f"{body}\n\n参考资料：\n" + "\n".join(references)
        return self._truncate(body)

    def _truncate(self, body: str) -> str:
        limit = max(self.settings.max_draft_chars, 200)
        if len(body) <= limit:
            return body
        # 先砍参考资料（列表尾部），尽量保留结论本身
        head, separator, _ = body.partition("\n\n参考资料：\n")
        if separator and len(head) < limit:
            return head
        return body[: limit - 12].rstrip() + "\n…（已截断）"

    def _blockers(
        self,
        issue: JiraIssue,
        ranked: Sequence[RankedCandidate],
        answer: Answer | None,
        citations: Sequence[Any],
        body: str,
        answer_text: str,
    ) -> list[str]:
        blockers: list[str] = []
        if not ranked:
            blockers.append("no_evidence")
        if self.answerer is None:
            blockers.append("no_llm")
        elif answer is not None and answer.refused:
            blockers.append(f"refused:{answer.reason or '模型拒答'}")
        elif answer is not None and answer.uncited:
            blockers.append("uncited")

        if len(citations) < self.settings.min_citations:
            blockers.append("few_citations")
        if self.settings.require_no_deprecated and ranked and ranked[0].candidate.deprecated:
            blockers.append("deprecated_top")
        if not self.settings.projects:
            # 没有项目白名单就永远不自动发送：宁可多一次人工确认
            blockers.append("no_project_allowlist")
        elif issue.project not in self.settings.projects:
            blockers.append("project_not_allowed")
        if len(answer_text) > self.settings.max_draft_chars or len(body) >= self.settings.max_draft_chars:
            blockers.append("too_long")
        return blockers


__all__ = ["AUTO_HEADER", "MANUAL_HEADER", "Draft", "TicketTriager"]
