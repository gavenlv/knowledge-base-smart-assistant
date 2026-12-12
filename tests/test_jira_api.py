"""End-to-end test of the Jira ticket API (real HTTP + fake Jira + file queue).

Covers the two modes the user asked for:
- **draft + human confirmation**: sync only creates drafts and never touches Jira comments; the
  comment is posted only after confirmation;
- **automatic reply**: off by default; when enabled it still requires both the project allowlist
  and the draft gates to hold.

It also verifies the failure semantics: when commenting fails the draft stays ``draft`` and can be
retried, instead of being marked as sent.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fake_jira import FakeJira  # noqa: E402

from support_assistant.answer import Answer, Citation  # noqa: E402
from support_assistant.api import Application, create_server  # noqa: E402
from support_assistant.ingest import ingest_all  # noqa: E402
from support_assistant.jira import (  # noqa: E402
    DraftQueue,
    JiraClient,
    JiraConfig,
    JiraService,
    TicketTriager,
)
from support_assistant.jira.triage import AUTO_HEADER, MANUAL_HEADER  # noqa: E402
from support_assistant.rerank.l3 import L3Reranker  # noqa: E402
from support_assistant.rerank.pipeline import RerankPipeline  # noqa: E402
from support_assistant.retrieval import SearchIndex, SearchService  # noqa: E402
from support_assistant.settings import ApiSettings, IngestSettings, JiraSettings, RetrievalSettings, Settings  # noqa: E402


class StubAnswerer:
    def answer(self, question: str, results) -> Answer:
        citations = []
        if results:
            candidate = results[0].candidate
            citations.append(
                Citation(
                    number=1,
                    chunk_id=candidate.chunk_id,
                    path=candidate.path,
                    title=candidate.title,
                    version_label=candidate.version_label,
                    deprecated=candidate.deprecated,
                    url=candidate.url,
                )
            )
        return Answer(
            text="根据资料，检查配置项与错误码 [1]",
            citations=tuple(citations),
            tier=results[0].tier if results else "",
        )


class _JiraHarness:
    """Shared assembly (not a TestCase, so the base class itself is not executed again as a test group)."""

    auto_send = False

    @classmethod
    def setUpClass(cls) -> None:
        cls.ingest = ingest_all(IngestSettings())
        payload = cls.ingest.to_json()
        cls.index = SearchIndex(payload["chunks"], cls.ingest.as_of)
        cls.pipeline = RerankPipeline(L3Reranker(as_of=cls.ingest.as_of))

        cls.fake = FakeJira().start()
        cls.fake.add_issue("SUP-1", "就绪探针一直失败", "readiness probe 一直失败，healthz 返回 500")
        cls.fake.add_issue("SUP-2", "出站白名单怎么配", "需要在允许清单里登记 api.example.com")
        cls.fake.add_issue("SUP-3", "已完成的老工单", "已经解决", status="Done", status_category="done")

        cls.tmp = tempfile.TemporaryDirectory()
        cls.queue_path = Path(cls.tmp.name) / "drafts.jsonl"
        cls.jira_settings = JiraSettings(
            enabled=True,
            base_url=cls.fake.base_url,
            auth="none",
            projects=("SUP",),
            auto_send=cls.auto_send,
            queue_path=cls.queue_path,
            state_path=Path(cls.tmp.name) / "state.json",
            min_citations=1,
            # These tests exercise the send path, so the confidence gate is set permissively here; the
            # gate itself (including the 0.75 default) is covered by test_jira_confidence and
            # test_jira_triage
            auto_send_min_confidence=0.6,
        )
        cls.settings = replace(
            Settings(),
            jira=cls.jira_settings,
            api=replace(ApiSettings(), static_dir=ROOT / "web"),
        )

        searcher = SearchService(cls.index, cls.pipeline, RetrievalSettings())
        cls.answerer = StubAnswerer()
        triager = TicketTriager(searcher, cls.answerer, cls.jira_settings, RetrievalSettings())
        cls.service = JiraService(
            cls.jira_settings,
            JiraClient(JiraConfig(base_url=cls.fake.base_url, auth="none", api_version=2)),
            triager,
            DraftQueue(cls.queue_path),
            enabled=True,
        )
        cls.application = Application(
            settings=cls.settings,
            index=cls.index,
            pipeline=cls.pipeline,
            answerer=cls.answerer,
            store=None,
            jira=cls.service,
            static_dir=ROOT / "web",
            write_stderr=lambda message: None,
        )
        cls.server = create_server(cls.application, "127.0.0.1", 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address[:2]
        cls.base = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.fake.stop()
        cls.tmp.cleanup()

    def setUp(self) -> None:
        if self.queue_path.exists():
            self.queue_path.unlink()
        self.fake.comments.clear()
        self.fake.comment_status = 201
        self.addCleanup(setattr, self.fake, "comment_status", 201)

    # ------------------------------------------------------------------ helpers

    def call(self, path: str, method: str = "GET", body: object | None = None) -> tuple[int, dict]:
        data = None
        headers: dict[str, str] = {}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                raw = response.read().decode("utf-8")
                return response.status, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            return exc.code, json.loads(raw) if raw else {}

    def sync(self, body: dict | None = None) -> dict:
        status, payload = self.call("/v1/jira/sync", "POST", body or {"jql": "project = SUP", "limit": 10})
        self.assertEqual(status, 200, payload)
        return payload

    def drafts(self, status: str = "") -> list[dict]:
        suffix = f"?status={status}" if status else ""
        code, payload = self.call(f"/v1/jira/drafts{suffix}")
        self.assertEqual(code, 200, payload)
        return payload["drafts"]

    # ------------------------------------------------------------------ cases

    def test_health_reports_jira_state(self) -> None:
        code, payload = self.call("/healthz")
        self.assertEqual(code, 200)
        self.assertTrue(payload["jira"]["enabled"])
        self.assertTrue(payload["jira"]["configured"])
        self.assertEqual(payload["jira"]["projects"], ["SUP"])
        self.assertNotIn("api_token", json.dumps(payload))

    def test_sync_creates_drafts_without_posting(self) -> None:
        summary = self.sync()
        self.assertEqual(summary["scanned"], 3)
        self.assertEqual(summary["created"], 2)
        self.assertEqual(summary["sent"], 0)
        self.assertIn({"issue": "SUP-3", "reason": "done"}, summary["skipped"])

        self.assertEqual(len(self.drafts()), 2)
        self.assertEqual(self.fake.comments, {})

    def test_sync_is_idempotent_for_open_drafts(self) -> None:
        self.sync()
        second = self.sync()

        self.assertEqual(second["created"], 0)
        reasons = {item["reason"] for item in second["skipped"]}
        self.assertIn("existing:draft", reasons)
        self.assertIn("done", reasons)
        self.assertEqual(len(self.drafts()), 2)

    def test_confirm_requires_explicit_flag_then_posts_comment(self) -> None:
        self.sync()
        draft = self.drafts()[0]

        code, payload = self.call(f"/v1/jira/drafts/{draft['id']}/confirm", "POST", {})
        self.assertEqual(code, 400)
        self.assertEqual(payload["error"]["code"], "confirmation_required")

        code, payload = self.call(f"/v1/jira/drafts/{draft['id']}/confirm", "POST", {"confirm": True})
        self.assertEqual(code, 200)
        self.assertEqual(payload["draft"]["status"], "sent")

        bodies = self.fake.comment_bodies(draft["issue_key"])
        self.assertEqual(len(bodies), 1)
        self.assertIn(MANUAL_HEADER, bodies[0])
        self.assertIn(f"<!-- support-assistant:{draft['id']} -->", bodies[0])
        self.assertIn("References:", bodies[0])

        # The comment must not be posted twice
        code, _ = self.call(f"/v1/jira/drafts/{draft['id']}/confirm", "POST", {"confirm": True})
        self.assertEqual(code, 409)

    def test_reject_marks_without_posting(self) -> None:
        self.sync()
        draft = self.drafts()[0]

        code, payload = self.call(f"/v1/jira/drafts/{draft['id']}/reject", "POST", {"reason": "不适用"})
        self.assertEqual(code, 200)
        self.assertEqual(payload["draft"]["status"], "rejected")
        self.assertEqual(self.fake.comment_bodies(draft["issue_key"]), [])
        self.assertEqual(len(self.drafts("draft")), 1)

    def test_comment_failure_keeps_draft_retryable(self) -> None:
        self.sync()
        draft = self.drafts()[0]
        self.fake.comment_status = 500

        code, payload = self.call(f"/v1/jira/drafts/{draft['id']}/confirm", "POST", {"confirm": True})
        self.assertEqual(code, 502)
        self.assertEqual(payload["error"]["code"], "jira_error")
        self.assertIn(draft["id"], [item["id"] for item in self.drafts("draft")])

        self.fake.comment_status = 201
        code, payload = self.call(f"/v1/jira/drafts/{draft['id']}/confirm", "POST", {"confirm": True})
        self.assertEqual(code, 200)
        self.assertEqual(payload["draft"]["status"], "sent")

    def test_unknown_and_malformed_draft_ids(self) -> None:
        code, payload = self.call(f"/v1/jira/drafts/{'0' * 32}/confirm", "POST", {"confirm": True})
        self.assertEqual(code, 404)
        self.assertEqual(payload["error"]["code"], "draft_not_found")

        code, payload = self.call("/v1/jira/drafts/not-a-draft/confirm", "POST", {"confirm": True})
        self.assertEqual(code, 404)
        self.assertEqual(payload["error"]["code"], "not_found")

    def test_auto_send_cannot_bypass_master_switch(self) -> None:
        if self.auto_send:
            self.skipTest("automatic sending is enabled; this case only covers the disabled path")
        summary = self.sync({"jql": "project = SUP", "auto_send": True})
        self.assertEqual(summary["sent"], 0)
        self.assertEqual(self.fake.comments, {})

    def test_get_sync_is_method_not_allowed(self) -> None:
        code, payload = self.call("/v1/jira/sync")
        self.assertEqual(code, 405)
        self.assertEqual(payload["error"]["code"], "method_not_allowed")

    def test_invalid_limit_and_jql(self) -> None:
        code, payload = self.call("/v1/jira/sync", "POST", {"limit": 0})
        self.assertEqual(code, 400)
        self.assertEqual(payload["error"]["code"], "invalid_limit")

        code, payload = self.call("/v1/jira/sync", "POST", {"jql": "x" * 1200})
        self.assertEqual(code, 400)
        self.assertEqual(payload["error"]["code"], "invalid_jql")


class JiraDraftFlowTest(_JiraHarness, unittest.TestCase):
    """Default mode: only create drafts, reply after human confirmation."""

    auto_send = False


class JiraAutoSendTest(_JiraHarness, unittest.TestCase):
    """The automatic reply path once ``auto_send`` is explicitly enabled."""

    auto_send = True

    def test_auto_send_posts_when_policy_allows(self) -> None:
        summary = self.sync({"jql": "project = SUP", "auto_send": True})

        self.assertEqual(summary["sent"], 2)
        drafts = self.drafts("sent")
        self.assertEqual(len(drafts), 2)
        for draft in drafts:
            bodies = self.fake.comment_bodies(draft["issue_key"])
            self.assertEqual(len(bodies), 1)
            self.assertIn(AUTO_HEADER, bodies[0])

    def test_auto_send_requires_request_flag_too(self) -> None:
        summary = self.sync({"jql": "project = SUP"})
        self.assertEqual(summary["sent"], 0)
        self.assertEqual(self.fake.comments, {})


if __name__ == "__main__":
    unittest.main()
