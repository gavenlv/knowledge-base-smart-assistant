"""Ticket system runtime toggle (on/off) tests.

Covers three things:
- once disabled, every ticket endpoint immediately returns 503 and nothing is ever written to Jira;
- the on/off state is persisted to ``jira.state_path`` and survives a process restart;
- when credentials are incomplete the service is not assembled, and the toggle endpoint returns 503
  instead of pretending to succeed.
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

from support_assistant.api import ApiError, Application, create_server  # noqa: E402
from support_assistant.ingest import ingest_all  # noqa: E402
from support_assistant.jira import JiraDisabled, build_jira_service  # noqa: E402
from support_assistant.rerank.l3 import L3Reranker  # noqa: E402
from support_assistant.rerank.pipeline import RerankPipeline  # noqa: E402
from support_assistant.retrieval import SearchIndex, SearchService  # noqa: E402
from support_assistant.settings import ApiSettings, IngestSettings, JiraSettings, RetrievalSettings, Settings  # noqa: E402

from test_jira_api import StubAnswerer  # noqa: E402


class _ToggleHarness:
    """Shared assembly (not a TestCase, so the base class itself is not executed again as a test group)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ingest = ingest_all(IngestSettings())
        payload = cls.ingest.to_json()
        cls.index = SearchIndex(payload["chunks"], cls.ingest.as_of)
        cls.pipeline = RerankPipeline(L3Reranker(as_of=cls.ingest.as_of))

        cls.fake = FakeJira().start()
        cls.fake.add_issue("SUP-9", "就绪探针一直失败", "readiness probe 失败，healthz 返回 500")

        cls.tmp = tempfile.TemporaryDirectory()
        cls.queue_path = Path(cls.tmp.name) / "drafts.jsonl"
        cls.state_path = Path(cls.tmp.name) / "state.json"
        cls.jira_settings = JiraSettings(
            # Config defaults to off: the service must still be assembled, and the initial switch
            # state comes from the persisted state
            enabled=False,
            base_url=cls.fake.base_url,
            auth="none",
            projects=("SUP",),
            queue_path=cls.queue_path,
            state_path=cls.state_path,
            min_citations=1,
        )
        cls.settings = replace(
            Settings(),
            jira=cls.jira_settings,
            api=replace(ApiSettings(), static_dir=ROOT / "web"),
        )
        cls.searcher = SearchService(cls.index, cls.pipeline, RetrievalSettings())
        cls.answerer = StubAnswerer()

        cls.service = build_jira_service(cls.settings, cls.searcher, cls.answerer)
        assert cls.service is not None
        cls.service.set_enabled(True)  # equivalent to flipping the switch in the UI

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
        self.service.set_enabled(True)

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

    def create_draft(self) -> dict:
        code, payload = self.call("/v1/jira/sync", "POST", {"jql": "project = SUP"})
        self.assertEqual(code, 200, payload)
        code, listing = self.call("/v1/jira/drafts")
        self.assertEqual(code, 200, listing)
        return listing["drafts"][0]

    # ------------------------------------------------------------------ cases

    def test_service_is_built_even_when_config_defaults_to_off(self) -> None:
        self.assertIsNotNone(self.service)
        self.assertTrue(self.service.is_enabled)

    def test_disabled_blocks_every_ticket_endpoint(self) -> None:
        draft = self.create_draft()
        self.assertFalse(self.service.set_enabled(False))

        code, payload = self.call("/v1/jira/drafts")
        self.assertEqual((code, payload["error"]["code"]), (503, "jira_disabled"))

        code, payload = self.call("/v1/jira/sync", "POST", {"jql": "project = SUP"})
        self.assertEqual((code, payload["error"]["code"]), (503, "jira_disabled"))

        code, payload = self.call(f"/v1/jira/drafts/{draft['id']}/confirm", "POST", {"confirm": True})
        self.assertEqual((code, payload["error"]["code"]), (503, "jira_disabled"))

        code, payload = self.call(f"/v1/jira/drafts/{draft['id']}/reject", "POST", {})
        self.assertEqual((code, payload["error"]["code"]), (503, "jira_disabled"))

        # A disabled state must never let a comment out
        self.assertEqual(self.fake.comments, {})

    def test_enable_endpoint_round_trip(self) -> None:
        code, payload = self.call("/v1/jira/enable", "POST", {"enabled": False})
        self.assertEqual(code, 200, payload)
        self.assertFalse(payload["jira"]["enabled"])
        self.assertTrue(payload["jira"]["configured"])

        code, health = self.call("/healthz")
        self.assertEqual(code, 200)
        self.assertFalse(health["jira"]["enabled"])

        code, payload = self.call("/v1/jira/enable", "POST", {"enabled": True})
        self.assertEqual(code, 200, payload)
        self.assertTrue(payload["jira"]["enabled"])

        code, summary = self.call("/v1/jira/sync", "POST", {"jql": "project = SUP"})
        self.assertEqual(code, 200, summary)
        self.assertEqual(summary["created"], 1)

    def test_enable_requires_boolean(self) -> None:
        code, payload = self.call("/v1/jira/enable", "POST", {"enabled": "yes"})
        self.assertEqual(code, 400)
        self.assertEqual(payload["error"]["code"], "invalid_enabled")

    def test_get_enable_is_method_not_allowed(self) -> None:
        code, payload = self.call("/v1/jira/enable")
        self.assertEqual(code, 405)
        self.assertEqual(payload["error"]["code"], "method_not_allowed")

    def test_state_persists_for_next_process(self) -> None:
        self.service.set_enabled(False)
        saved = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.assertIs(saved["enabled"], False)
        self.assertIn("updated_at", saved)

        rebuilt = build_jira_service(self.settings, self.searcher, self.answerer)
        self.assertIsNotNone(rebuilt)
        self.assertFalse(rebuilt.is_enabled)

        self.service.set_enabled(True)
        rebuilt = build_jira_service(self.settings, self.searcher, self.answerer)
        self.assertIsNotNone(rebuilt)
        self.assertTrue(rebuilt.is_enabled)

    def test_service_methods_guard_themselves(self) -> None:
        """Guard even without going through the API: the CLI and background jobs use the same gate."""
        self.service.set_enabled(False)
        with self.assertRaises(JiraDisabled):
            self.service.sync(jql="project = SUP")
        with self.assertRaises(JiraDisabled):
            self.service.list()


class JiraToggleTest(_ToggleHarness, unittest.TestCase):
    """The enable/disable endpoints and the persistence behaviour."""


class JiraNotConfiguredTest(unittest.TestCase):
    def test_toggle_reports_503_when_not_configured(self) -> None:
        ingest = ingest_all(IngestSettings())
        payload = ingest.to_json()
        application = Application(
            settings=Settings(),
            index=SearchIndex(payload["chunks"], ingest.as_of),
            pipeline=RerankPipeline(L3Reranker(as_of=ingest.as_of)),
            store=None,
            jira=None,
            write_stderr=lambda message: None,
        )
        with self.assertRaises(ApiError) as ctx:
            application.jira_set_enabled({"enabled": True})
        self.assertEqual(ctx.exception.status, 503)
        self.assertEqual(ctx.exception.code, "jira_unavailable")


if __name__ == "__main__":
    unittest.main()
