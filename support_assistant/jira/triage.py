"""Ticket triage: turn a Jira ticket into "a reviewable reply draft" and decide whether it may be sent
automatically.

Generation and "may be sent automatically" are deliberately kept apart:
- generation depends only on the retrieval and answer layers and always produces a draft (with no LLM
  it degrades to a list of candidate references);
- automatic sending is a set of **conservative hard gates** that by default cannot pass: ``auto_send``
  is off, the project allowlist is empty, and insufficient evidence or too few citations all stay in
  ``blockers`` until a human takes a look.

When a gate does not pass the draft is still kept - that keeps the system useful when it is not
confident (a human only has to edit a few lines), which is more valuable than not replying at all and
far safer than forcing an automatic reply.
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
from .confidence import score_confidence

AUTO_HEADER = "> This reply was generated automatically by the support assistant based on knowledge base material. If it does not match the actual situation, please reply directly with a correction."
MANUAL_HEADER = "> This reply was drafted by the support assistant and published after confirmation by support staff."
NO_LLM_HEADER = "> No conclusion could be generated (no model configured). The related material found is listed below; please complete the reply manually."


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _CandidateCitation:
    """With no model, present the retrieval results in the citation structure so the frontend and the
    queue only ever see one citation shape."""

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
    """A ticket reply waiting to be published. ``body`` does not include the "auto/manual" notice; that
    is added at send time according to mode."""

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
    # How safe it is to send this draft as-is, and why (0..1 plus a per-factor breakdown). Kept next
    # to the body so a reviewer reads the number and the reason together, not in two places.
    confidence: float = 0.0
    confidence_level: str = ""
    confidence_factors: dict[str, float] = field(default_factory=dict)
    confidence_notes: tuple[str, ...] = ()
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
            "confidence": self.confidence,
            "confidence_level": self.confidence_level,
            "confidence_factors": dict(self.confidence_factors),
            "confidence_notes": list(self.confidence_notes),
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
            confidence=float(payload.get("confidence") or 0.0),
            confidence_level=str(payload.get("confidence_level") or ""),
            confidence_factors={str(k): float(v) for k, v in (payload.get("confidence_factors") or {}).items()},
            confidence_notes=tuple(str(item) for item in (payload.get("confidence_notes") or ())),
            tenant_id=str(payload.get("tenant_id") or ""),
            created_at=str(payload.get("created_at") or ""),
            sent_at=str(payload.get("sent_at") or ""),
            error=str(payload.get("error") or ""),
        )


@dataclass
class TicketTriager:
    """Retrieval + answer + gates. Stateless after construction, so it can be shared across requests."""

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
            answer = self.answerer.answer(f"ticket {issue.key}: {query}", ranked)

        citations = self._citations(answer, ranked)
        body = self._compose(answer, citations)
        blockers = self._blockers(issue, ranked, answer, citations, body, answer.text if answer else "")
        confidence = score_confidence(
            citations=citations,
            ranked=ranked,
            answer=answer,
            has_answerer=self.answerer is not None,
            tier=outcome.tier,
        )
        # Confidence is a separate, graded axis from the binary policy gates: a draft must pass both
        # to be sent without a human. When everything else is fine, say *why* the number blocked it.
        confident_enough = confidence.score >= self.settings.auto_send_min_confidence
        if self.settings.auto_send and not blockers and not confident_enough:
            blockers.append(f"low_confidence:{confidence.score:.2f}")
        auto_send = bool(self.settings.auto_send and not blockers and confident_enough)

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
            confidence=confidence.score,
            confidence_level=confidence.level,
            confidence_factors=dict(confidence.factors),
            confidence_notes=confidence.notes,
            tenant_id=tenant_id or self.settings.tenant_id,
            created_at=_now(),
        )

    # ------------------------------------------------------------------ compose

    def _citations(self, answer: Answer | None, ranked: Sequence[RankedCandidate]) -> list[Any]:
        if answer is not None and answer.citations:
            return list(answer.citations)
        # With no model, use the top retrieval results as "candidate references"; keeping the same
        # structure lets the frontend reuse it
        return [_CandidateCitation(index, item.candidate) for index, item in enumerate(ranked[:5], start=1)]

    def _compose(self, answer: Answer | None, citations: Sequence[Any]) -> str:
        if answer is None:
            text = NO_LLM_HEADER
        else:
            text = answer.text.strip()
            if answer.refused and answer.reason != "no usable material was retrieved":
                # A model failure and "insufficient evidence" must be told apart: the first is an
                # operations problem, the second a knowledge gap
                text = f"> Automatic generation failed ({answer.reason}); the related material found is listed below, please complete it manually.\n\n{text}"

        references = []
        seen: set[str] = set()
        for citation in citations:
            if citation.path in seen:
                continue
            seen.add(citation.path)
            flag = " (deprecated)" if citation.deprecated else ""
            version = f" [{citation.version_label}]" if citation.version_label else ""
            location = citation.url or citation.path
            references.append(f"{citation.number}. {citation.title}{version}{flag} - {location}")
            if len(references) >= 5:
                break

        body = text
        if references:
            body = f"{body}\n\nReferences:\n" + "\n".join(references)
        return self._truncate(body)

    def _truncate(self, body: str) -> str:
        limit = max(self.settings.max_draft_chars, 200)
        if len(body) <= limit:
            return body
        # Drop the references first (the tail of the list) to keep the conclusion itself as far as possible
        head, separator, _ = body.partition("\n\nReferences:\n")
        if separator and len(head) < limit:
            return head
        return body[: limit - 12].rstrip() + "\n...(truncated)"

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
            blockers.append(f"refused:{answer.reason or 'model refused'}")
        elif answer is not None and answer.uncited:
            blockers.append("uncited")

        if len(citations) < self.settings.min_citations:
            blockers.append("few_citations")
        if self.settings.require_no_deprecated and ranked and ranked[0].candidate.deprecated:
            blockers.append("deprecated_top")
        if not self.settings.projects:
            # Without a project allowlist we never send automatically: one extra manual confirmation is fine
            blockers.append("no_project_allowlist")
        elif issue.project not in self.settings.projects:
            blockers.append("project_not_allowed")
        if len(answer_text) > self.settings.max_draft_chars or len(body) >= self.settings.max_draft_chars:
            blockers.append("too_long")
        return blockers


__all__ = ["AUTO_HEADER", "MANUAL_HEADER", "Draft", "TicketTriager"]
