"""HTTP API 测试（docs/04 §6 契约、docs/07 安全边界）。

全部走真实 HTTP：起一个监听随机端口的服务，再用标准库客户端请求。
这样能覆盖 URL 拼接、请求头、状态码、Content-Length 与错误体这些「mock 掉就测不到」
的部分——它们出错时通常表现为前端一直转圈，而不是测试变红。

断言重点：
- 无 Key 时 ``/v1/ask`` 必须 503，而不是返回一段「模型调用失败」的假回答；
- 租户只认请求头，请求体里的 tenant_id 必须被忽略（越权入口）；
- 请求体、query、top_k 都有上限，且错误码稳定；
- 响应里绝不出现 API Key 片段。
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

    # ------------------------------------------------------------------ 健康检查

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

    # ------------------------------------------------------------------ 检索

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
        # 租户只能来自请求头：请求体里的 tenant_id 必须被忽略
        self.assertEqual(last["tenant_id"], "t-8f2c")
        self.assertEqual(last["query"], "resources.requests.cpu")

    def test_invalid_tenant_header_is_rejected(self) -> None:
        status, payload, _ = self.call(
            "/v1/search", "POST", {"query": "部署"}, headers={"X-Tenant-Id": "bad tenant!"}
        )
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "invalid_tenant")

    # ------------------------------------------------------------------ 文档与反馈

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

    # ------------------------------------------------------------------ 问答与界面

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
        self.assertIn("平台知识助手", html)
        # 单文件界面：不允许依赖外部 CDN，否则内网部署会白屏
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
        # 越界引用被剔除，不留在回答正文里
        self.assertEqual(answer["invalid_citations"], [9])
        self.assertNotIn("[9]", answer["text"])
        self.assertNotIn("sk-test", json.dumps(payload))

        # 问答同样留痕，便于归因「是召回错还是生成错」
        events = [json.loads(line) for line in (Path(self.tmp.name) / "retrieval_events.jsonl").read_text(
            encoding="utf-8"
        ).splitlines() if line.strip()]
        self.assertEqual(events[-1]["request_id"], payload["request_id"])
        self.assertTrue(events[-1]["returned"])
        self.assertEqual(headers.get("X-Request-Id"), payload["request_id"])


class VectorApiTest(_Harness):
    """接口层的向量路：证明装配（索引 + 客户端 + healthz）没有断，而不只是服务层能跑。"""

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
