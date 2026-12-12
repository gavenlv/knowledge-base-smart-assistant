"""Ticket triage tests: draft generation and the "may be sent automatically" gates.

The point is not "is the answer good" but that **the gates never open by mistake**: no model,
insufficient evidence, too few citations, the top hit being a deprecated document, the project not
being allowlisted, or the body being too long -- any one of them must keep ``auto_send`` False.

At the same time the draft must still be produced (a human only needs to make small edits), which
is the precondition for the system to remain valuable at low confidence.
"""

from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from support_assistant.answer import Answer, Citation  # noqa: E402
from support_assistant.jira import Draft, JiraIssue, TicketTriager  # noqa: E402
from support_assistant.jira.triage import AUTO_HEADER, MANUAL_HEADER, NO_LLM_HEADER  # noqa: E402
from support_assistant.rerank.l3 import L3Reranker  # noqa: E402
from support_assistant.rerank.pipeline import RerankPipeline  # noqa: E402
from support_assistant.retrieval import SearchIndex, SearchService  # noqa: E402
from support_assistant.settings import JiraSettings, RetrievalSettings  # noqa: E402

AS_OF = date(2026, 11, 22)


def chunk(
    index: int,
    path: str,
    title: str,
    heading: str,
    text: str,
    *,
    deprecated: bool = False,
    version: str | None = None,
) -> dict:
    return {
        "id": f"{path}#{index}",
        "doc_path": path,
        "doc_title": title,
        "heading": heading,
        "text": text,
        "order": index,
        "identifiers": [],
        "version_label": version,
        "deprecated": deprecated,
        "fidelity": 1.0,
        "updated": "2026-11-01",
        "url": f"https://docs.internal.example/{path}",
    }


CHUNKS = [
    chunk(
        0,
        "corpus/docs/ops/probe.mdx",
        "可观测性",
        "就绪探针失败",
        "readiness 探针失败时检查 /healthz 与 initialDelaySeconds，容器不会重启，只会摘除流量",
    ),
    chunk(
        1,
        "corpus/docs/network/egress.mdx",
        "网络访问",
        "允许清单",
        "在允许清单里登记目标域名，例如 api.example.com",
    ),
]

DEPRECATED_ONLY = [
    chunk(
        0,
        "corpus/docs/archive/v1-probe.mdx",
        "旧版探针",
        "v1 readiness",
        "readiness probe 在 v1 的旧配置方式",
        deprecated=True,
        version="v1",
    )
]


def issue(
    key: str = "SUP-1",
    summary: str = "就绪探针一直失败",
    description: str = "readiness probe 一直失败，healthz 返回 500",
    project: str = "SUP",
) -> JiraIssue:
    return JiraIssue(
        key=key,
        summary=summary,
        description=description,
        status="Open",
        status_category="new",
        project=project,
        labels=(),
        reporter="tester",
        updated="2026-12-01T00:00:00.000+0000",
        url=f"https://jira.example/browse/{key}",
    )


class StubAnswerer:
    def __init__(
        self,
        text: str = "检查 initialDelaySeconds，并确认 /healthz 返回 200 [1]",
        *,
        refused: bool = False,
        reason: str = "",
        uncited: bool = False,
        citations: int = 1,
    ) -> None:
        self.text = text
        self.refused = refused
        self.reason = reason
        self.uncited = uncited
        self.citations = citations

    def answer(self, question: str, results) -> Answer:
        cited = []
        for index, item in enumerate(results[: self.citations], start=1):
            candidate = item.candidate
            cited.append(
                Citation(
                    number=index,
                    chunk_id=candidate.chunk_id,
                    path=candidate.path,
                    title=candidate.title,
                    version_label=candidate.version_label,
                    deprecated=candidate.deprecated,
                    url=candidate.url,
                )
            )
        return Answer(
            text=self.text,
            citations=tuple(cited),
            refused=self.refused,
            reason=self.reason,
            uncited=self.uncited,
            tier=results[0].tier if results else "",
        )


class TicketTriagerTest(unittest.TestCase):
    def triager(self, *, answerer, chunks=None, settings: JiraSettings | None = None) -> TicketTriager:
        index = SearchIndex(chunks if chunks is not None else CHUNKS, AS_OF)
        pipeline = RerankPipeline(L3Reranker(as_of=AS_OF))
        searcher = SearchService(index, pipeline, RetrievalSettings(top_k=3))
        # Confidence gate left at its 0.70 default: this stub's L3-only draft scores 0.74, i.e. exactly
        # the "solid but heuristic-only" case that is allowed to auto-send by default
        jira_settings = settings or JiraSettings(projects=("SUP",), auto_send=True)
        return TicketTriager(searcher, answerer, jira_settings, RetrievalSettings(top_k=3))

    def test_draft_with_evidence_can_auto_send(self) -> None:
        draft = self.triager(answerer=StubAnswerer()).draft(issue())

        self.assertEqual(draft.status, "draft")
        self.assertEqual(draft.blockers, ())
        self.assertTrue(draft.auto_send)
        self.assertTrue(draft.citations)
        self.assertIn("References:", draft.body)
        self.assertIn("https://docs.internal.example/corpus/docs/ops/probe.mdx", draft.body)

    def test_draft_reports_confidence_and_its_factors(self) -> None:
        draft = self.triager(answerer=StubAnswerer()).draft(issue())

        self.assertGreaterEqual(draft.confidence, 0.0)
        self.assertLessEqual(draft.confidence, 1.0)
        self.assertEqual(draft.confidence_level, "medium", "an L3-only draft must not claim high confidence")
        self.assertEqual(
            set(draft.confidence_factors),
            {"evidence", "directness", "retrieval", "ranking", "freshness"},
            "the breakdown is part of the contract: a reviewer must see why the number is what it is",
        )
        self.assertEqual(draft.confidence, round(draft.confidence, 3))

    def test_default_threshold_lets_a_solid_draft_through(self) -> None:
        """0.74 >= 0.70: an L3-only deployment must still be able to auto-send a well-evidenced draft."""
        draft = self.triager(answerer=StubAnswerer()).draft(issue())

        self.assertTrue(draft.auto_send)
        self.assertGreaterEqual(draft.confidence, 0.70)
        self.assertFalse([item for item in draft.blockers if item.startswith("low_confidence:")])

    def test_raised_threshold_keeps_the_same_draft_in_human_review(self) -> None:
        """The same 0.74 draft is refused once the operator asks for high-confidence only."""
        settings = JiraSettings(projects=("SUP",), auto_send=True, auto_send_min_confidence=0.75)
        draft = self.triager(answerer=StubAnswerer(), settings=settings).draft(issue())

        self.assertFalse(draft.auto_send)
        self.assertEqual(draft.confidence_level, "medium")
        self.assertTrue(any(item.startswith("low_confidence:") for item in draft.blockers), draft.blockers)

    def test_confidence_survives_the_queue_roundtrip(self) -> None:
        draft = self.triager(answerer=StubAnswerer()).draft(issue())
        restored = Draft.from_dict(draft.to_dict())

        self.assertEqual(restored.confidence, draft.confidence)
        self.assertEqual(restored.confidence_level, draft.confidence_level)
        self.assertEqual(restored.confidence_factors, draft.confidence_factors)
        self.assertEqual(restored.confidence_notes, draft.confidence_notes)

    def test_without_llm_only_candidates_and_no_auto_send(self) -> None:
        draft = self.triager(answerer=None).draft(issue())

        self.assertIn("no_llm", draft.blockers)
        self.assertFalse(draft.auto_send)
        self.assertTrue(draft.body.startswith(NO_LLM_HEADER))
        self.assertTrue(draft.citations)

    def test_no_evidence_blocks_even_with_model(self) -> None:
        draft = self.triager(answerer=StubAnswerer(), chunks=[]).draft(issue())

        self.assertIn("no_evidence", draft.blockers)
        self.assertFalse(draft.auto_send)

    def test_refused_answer_blocks(self) -> None:
        answerer = StubAnswerer(
            text="现有文档未覆盖。",
            refused=True,
            reason="no usable material was retrieved",
            citations=0,
        )
        draft = self.triager(answerer=answerer).draft(issue())

        self.assertIn("refused:no usable material was retrieved", draft.blockers)
        self.assertFalse(draft.auto_send)

    def test_uncited_answer_blocks(self) -> None:
        draft = self.triager(answerer=StubAnswerer(uncited=True)).draft(issue())
        self.assertIn("uncited", draft.blockers)
        self.assertFalse(draft.auto_send)

    def test_min_citations_blocks(self) -> None:
        settings = JiraSettings(projects=("SUP",), auto_send=True, min_citations=2)
        draft = self.triager(answerer=StubAnswerer(citations=1), settings=settings).draft(issue())
        self.assertIn("few_citations", draft.blockers)
        self.assertFalse(draft.auto_send)

    def test_project_allowlist_is_required(self) -> None:
        no_allowlist = JiraSettings(projects=(), auto_send=True)
        draft = self.triager(answerer=StubAnswerer(), settings=no_allowlist).draft(issue())
        self.assertIn("no_project_allowlist", draft.blockers)
        self.assertFalse(draft.auto_send)

        other_project = JiraSettings(projects=("OPS",), auto_send=True)
        draft = self.triager(answerer=StubAnswerer(), settings=other_project).draft(issue(project="SUP"))
        self.assertIn("project_not_allowed", draft.blockers)
        self.assertFalse(draft.auto_send)

    def test_deprecated_top_blocks(self) -> None:
        draft = self.triager(answerer=StubAnswerer(), chunks=DEPRECATED_ONLY).draft(
            issue(summary="v1 readiness probe 旧配置", description="旧版探针怎么配")
        )
        self.assertIn("deprecated_top", draft.blockers)
        self.assertFalse(draft.auto_send)

    def test_auto_send_master_switch_off(self) -> None:
        settings = JiraSettings(projects=("SUP",), auto_send=False)
        draft = self.triager(answerer=StubAnswerer(), settings=settings).draft(issue())
        self.assertFalse(draft.auto_send)
        self.assertEqual(draft.blockers, ())

    def test_long_answer_is_truncated_and_blocked(self) -> None:
        settings = JiraSettings(projects=("SUP",), auto_send=True, max_draft_chars=200)
        long_text = "很长的结论。" * 100
        draft = self.triager(answerer=StubAnswerer(text=long_text), settings=settings).draft(issue())

        self.assertIn("too_long", draft.blockers)
        self.assertFalse(draft.auto_send)
        self.assertLessEqual(len(draft.body), 210)

    def test_comment_headers_and_marker(self) -> None:
        manual = Draft(
            id="a" * 32,
            issue_key="SUP-1",
            issue_url="https://jira.example/browse/SUP-1",
            summary="x",
            project="SUP",
            body="正文",
        )
        self.assertIn(MANUAL_HEADER, manual.comment("manual"))
        self.assertIn(AUTO_HEADER, manual.comment("auto"))
        self.assertIn("<!-- support-assistant:aaaaaaaa", manual.comment("manual"))

    def test_tenant_id_is_recorded(self) -> None:
        draft = self.triager(answerer=StubAnswerer()).draft(issue(), tenant_id="t-8f2c")
        self.assertEqual(draft.tenant_id, "t-8f2c")


if __name__ == "__main__":
    unittest.main()
