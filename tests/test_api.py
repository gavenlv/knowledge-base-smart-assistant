"""HTTP API tests (docs/04 §6 contract, docs/07 security boundary).

Everything goes over real HTTP: a server listens on a random port and the standard-library client
sends the requests. That covers URL joining, headers, status codes, Content-Length and error bodies
-- the parts a mock cannot reach, which normally show up as a front end spinning forever instead of
a red test.

Assertion focus:
- without a key ``/v1/ask`` must return 503 instead of a fake "model call failed" answer;
- the tenant comes from the request header only; a tenant_id in the body must be ignored (a
  privilege-escalation entry point);
- request body, query and top_k all have limits, and the error codes are stable;
- responses never contain a fragment of the API key.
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

from fake_gateway import FakeGateway  # noqa: E402

from support_assistant.answer import Answerer  # noqa: E402
from support_assistant.api import Application, create_server  # noqa: E402
from support_assistant.ingest import ingest_all  # noqa: E402
from support_assistant.llm.client import ChatClient  # noqa: E402
from support_assistant.llm.config import ModelConfig  # noqa: E402
from support_assistant.rerank.l3 import L3Reranker  # noqa: E402
from support_assistant.rerank.pipeline import RerankPipeline  # noqa: E402
from support_assistant.retrieval import SearchIndex  # noqa: E402
from support_assistant.settings import ApiSettings, AnswerSettings, IngestSettings, LLMSettings, Settings  # noqa: E402
from support_assistant.store import JsonStore  # noqa: E402


class _Harness(unittest.TestCase):
    gateway: FakeGateway | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.ingest = ingest_all(IngestSettings())
        cls.payload = cls.ingest.to_json()
        cls.index = SearchIndex(cls.payload["chunks"], cls.ingest.as_of)
        cls.pipeline = RerankPipeline(L3Reranker(as_of=cls.ingest.as_of))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.store = JsonStore(Path(cls.tmp.name), index_path=Path(cls.tmp.name) / "index.json")
        cls.store.save_index(cls.payload)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    @classmethod
    def start_server(cls, application: Application) -> str:
        cls.server = create_server(application, "127.0.0.1", 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address[:2]
        return f"http://{host}:{port}"

    @classmethod
    def stop_server(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def call(
        self,
        path: str,
        method: str = "GET",
        body: object | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict, dict]:
        data = None
        merged = dict(headers or {})
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            merged.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(self.base + path, data=data, headers=merged, method=method)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                raw = response.read().decode("utf-8")
                return response.status, json.loads(raw) if raw else {}, dict(response.headers)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            return exc.code, json.loads(raw) if raw else {}, dict(exc.headers)

    def audit_lines(self, name: str) -> list[dict]:
        path = Path(self.tmp.name) / name
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ReadOnlyApiTest(_Harness):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        settings = replace(
            Settings(),
            api=replace(ApiSettings(), static_dir=ROOT / "web", max_body_bytes=4096),
        )
        cls.application = Application(
            settings=settings,
            index=cls.index,
            pipeline=cls.pipeline,
            store=cls.store,
            static_dir=ROOT / "web",
            write_stderr=lambda message: None,
        )
        cls.base = cls.start_server(cls.application)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stop_server()
        super().tearDownClass()

    # ------------------------------------------------------------------ health check

    def test_healthz_reports_state_without_secrets(self) -> None:
        status, payload, _ = self.call("/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["chunks"], len(self.index))
        self.assertGreaterEqual(payload["documents"], 20)
        self.assertFalse(payload["vector"]["indexed"])
        self.assertFalse(payload["answer"]["enabled"])
        self.assertEqual(payload["store"]["kind"], "json")
        self.assertNotIn("sk-", json.dumps(payload))

    # ------------------------------------------------------------------ retrieval

    def test_search_returns_contract_shape(self) -> None:
        status, payload, headers = self.call("/v1/search", "POST", {"query": "ERR_NET_4150 怎么排查", "top_k": 3})
        self.assertEqual(status, 200)
        self.assertLessEqual(len(payload["items"]), 3)
        self.assertTrue(payload["items"])
        item = payload["items"][0]
        self.assertEqual(
            {"chunk_id", "doc", "text", "scores", "flags"},
            set(item),
        )
        self.assertIn("path", item["doc"])
        self.assertIn("tier", item["scores"])
        self.assertEqual(payload["stats"]["tier"], "L3")
        self.assertIn(payload["stats"]["vector_state"], {"disabled", "no_index"})
        self.assertGreaterEqual(payload["stats"]["took_ms"], 0)
        self.assertEqual(headers.get("X-Request-Id"), payload["request_id"])

    def test_search_accepts_valid_filters(self) -> None:
        status, payload, _ = self.call(
            "/v1/search",
            "POST",
            {
                "query": "v1 的 deploy.yaml 怎么写",
                "top_k": 12,
                "filters": {"include_deprecated": False, "path_prefix": ["corpus/docs/"]},
            },
        )
        self.assertEqual(status, 200)
        for item in payload["items"]:
            self.assertFalse(item["doc"]["deprecated"])
            self.assertTrue(item["doc"]["path"].startswith("corpus/docs/"))

    def test_search_rejects_bad_input(self) -> None:
        cases = [
            ({"query": ""}, "invalid_query"),
            ({"query": "x" * 2100}, "query_too_long"),
            ({"query": "部署", "top_k": 0}, "invalid_top_k"),
            ({"query": "部署", "top_k": 999}, "invalid_top_k"),
            ({"query": "部署", "filters": {"tenant_id": "t-1"}}, "invalid_filters"),
            ({"query": "部署", "filters": {"include_deprecated": "no"}}, "invalid_filters"),
        ]
        for body, code in cases:
            with self.subTest(body=str(body)[:60]):
                status, payload, _ = self.call("/v1/search", "POST", body)
                self.assertEqual(status, 400)
                self.assertEqual(payload["error"]["code"], code)

    def test_request_body_limit_and_content_type(self) -> None:
        status, payload, _ = self.call("/v1/search", "POST", {"query": "x" * 5000})
        self.assertEqual(status, 413)
        self.assertEqual(payload["error"]["code"], "payload_too_large")

        status, payload, _ = self.call(
            "/v1/search", "POST", {"query": "部署"}, headers={"Content-Type": "text/plain"}
        )
        self.assertEqual(status, 415)
        self.assertEqual(payload["error"]["code"], "unsupported_media_type")

    def test_invalid_json_and_routing(self) -> None:
        request = urllib.request.Request(
            self.base + "/v1/search",
            data=b"{not json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(request, timeout=10)
        self.assertEqual(context.exception.code, 400)

        status, payload, _ = self.call("/v1/nope")
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")

        status, payload, _ = self.call("/v1/search")
        self.assertEqual(status, 405)
        self.assertEqual(payload["error"]["code"], "method_not_allowed")

    def test_request_id_is_echoed_and_audited(self) -> None:
        status, payload, headers = self.call(
            "/v1/search",
            "POST",
            {"query": "resources.requests.cpu", "tenant_id": "t-evil"},
            headers={"X-Request-Id": "req-abc-123", "X-Tenant-Id": "t-8f2c"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("X-Request-Id"), "req-abc-123")

        events = self.audit_lines("retrieval_events.jsonl")
        self.assertTrue(events)
        last = events[-1]
        self.assertEqual(last["request_id"], "req-abc-123")
        # The tenant can only come from the request header: tenant_id in the body must be ignored
        self.assertEqual(last["tenant_id"], "t-8f2c")
        self.assertEqual(last["query"], "resources.requests.cpu")

    def test_invalid_tenant_header_is_rejected(self) -> None:
        status, payload, _ = self.call(
            "/v1/search", "POST", {"query": "部署"}, headers={"X-Tenant-Id": "bad tenant!"}
        )
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "invalid_tenant")

    # ------------------------------------------------------------------ documents and feedback

    def test_documents_listing(self) -> None:
        status, payload, _ = self.call("/v1/documents?limit=5&offset=0")
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["documents"]), 5)
        self.assertGreaterEqual(payload["count"], 20)
        self.assertIn("path", payload["documents"][0])

    def test_feedback_is_recorded(self) -> None:
        _, search_payload, _ = self.call("/v1/search", "POST", {"query": "就绪探针"})
        request_id = search_payload["request_id"]
        chunk_ids = [item["chunk_id"] for item in search_payload["items"][:2]]

        status, payload, _ = self.call(
            "/v1/feedback",
            "POST",
            {"request_id": request_id, "rating": 1, "reason_tag": "other", "chunk_ids": chunk_ids},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])

        lines = self.audit_lines("feedback.jsonl")
        self.assertEqual(lines[-1]["request_id"], request_id)
        self.assertEqual(lines[-1]["rating"], 1)

        status, payload, _ = self.call("/v1/feedback", "POST", {"request_id": request_id, "rating": 0})
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "invalid_rating")

    # ------------------------------------------------------------------ answering and UI

    def test_ask_without_key_returns_503(self) -> None:
        status, payload, _ = self.call("/v1/ask", "POST", {"query": "ERR_NET_4150 怎么排查"})
        self.assertEqual(status, 503)
        self.assertEqual(payload["error"]["code"], "model_unavailable")

    def test_ui_is_served(self) -> None:
        request = urllib.request.Request(self.base + "/", method="GET")
        with urllib.request.urlopen(request, timeout=10) as response:
            html = response.read().decode("utf-8")
            self.assertEqual(response.status, 200)
            self.assertIn("text/html", response.headers.get("Content-Type", ""))
        self.assertIn("Platform Knowledge Assistant", html)
        # Single-file UI: no external CDN may be required, otherwise an intranet deployment shows a blank page
        self.assertNotIn("cdn.", html)


class AskApiTest(_Harness):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.gateway = FakeGateway().start()
        cls.gateway.chat_content = "根据资料 [1]，需要在允许清单中登记目标域名；另外 [9] 是越界引用。"
        settings = replace(
            Settings(),
            llm=LLMSettings(base_url=cls.gateway.base_url, model="deepseek-chat", api_key="sk-test"),
            answer=AnswerSettings(min_candidates=1),
        )
        answerer = Answerer(
            ChatClient(ModelConfig(model="deepseek-chat", base_url=cls.gateway.base_url, api_key="sk-test")),
            AnswerSettings(min_candidates=1),
        )
        application = Application(
            settings=settings,
            index=cls.index,
            pipeline=cls.pipeline,
            answerer=answerer,
            store=cls.store,
            static_dir=ROOT / "web",
            write_stderr=lambda message: None,
        )
        cls.base = cls.start_server(application)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stop_server()
        cls.gateway.stop()
        super().tearDownClass()

    def test_ask_returns_answer_with_citations_and_no_secret(self) -> None:
        status, payload, headers = self.call(
            "/v1/ask", "POST", {"query": "出站白名单怎么申请", "top_k": 4}
        )
        self.assertEqual(status, 200)
        answer = payload["answer"]
        self.assertTrue(answer["text"])
        self.assertEqual(answer["tier"], "L3")
        self.assertTrue(answer["citations"])
        self.assertEqual(answer["citations"][0]["number"], 1)
        self.assertTrue(answer["citations"][0]["url"].startswith("https://"))
        # Out-of-range citations are removed and do not stay in the answer text
        self.assertEqual(answer["invalid_citations"], [9])
        self.assertNotIn("[9]", answer["text"])
        self.assertNotIn("sk-test", json.dumps(payload))

        # Ask requests are audited too, so "was it recall or generation that went wrong" is attributable
        events = [json.loads(line) for line in (Path(self.tmp.name) / "retrieval_events.jsonl").read_text(
            encoding="utf-8"
        ).splitlines() if line.strip()]
        self.assertEqual(events[-1]["request_id"], payload["request_id"])
        self.assertTrue(events[-1]["returned"])
        self.assertEqual(headers.get("X-Request-Id"), payload["request_id"])


class VectorApiTest(_Harness):
    """API-layer vector path: proves the wiring (index + client + healthz) is intact, not only that
    the service layer runs in isolation."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        from support_assistant.embeddings import EmbeddingClient, EmbeddingConfig
        from support_assistant.vector_index import VectorIndex

        cls.gateway = FakeGateway().start()
        settings = replace(
            Settings(),
            api=replace(ApiSettings(), static_dir=ROOT / "web"),
            llm=LLMSettings(api_key=""),
        )
        client = EmbeddingClient(
            EmbeddingConfig(model="hash-embed", base_url=cls.gateway.base_url, timeout_s=5.0, batch_size=64)
        )
        vectors = VectorIndex.build(client, cls.payload["chunks"])
        cls.index = SearchIndex(cls.payload["chunks"], cls.ingest.as_of, vectors=vectors)
        application = Application(
            settings=settings,
            index=cls.index,
            pipeline=cls.pipeline,
            embedder=client,
            store=cls.store,
            static_dir=ROOT / "web",
            write_stderr=lambda message: None,
        )
        cls.base = cls.start_server(application)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.stop_server()
        cls.gateway.stop()
        super().tearDownClass()

    def test_healthz_reports_vector_index(self) -> None:
        status, payload, _ = self.call("/healthz")
        self.assertEqual(status, 200)
        self.assertTrue(payload["vector"]["indexed"])
        self.assertEqual(payload["vector"]["dim"], self.gateway.embedding_dim)

    def test_search_uses_vector_route(self) -> None:
        status, payload, _ = self.call("/v1/search", "POST", {"query": "出站白名单怎么配", "top_k": 5})
        self.assertEqual(status, 200)
        self.assertEqual(payload["stats"]["vector_state"], "used")
        self.assertIn("retrieval.vector", [event.get("event") for event in payload["stats"]["events"]])
        self.assertTrue(payload["items"])


if __name__ == "__main__":
    unittest.main()
