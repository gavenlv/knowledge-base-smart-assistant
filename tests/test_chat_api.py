"""Conversation memory over HTTP: ``/v1/chat`` and the transcript endpoints.

Assertion focus:
- the second turn is answered from a rewritten query, and the original question is what the model
  sees -- the two fields must not be conflated;
- the transcript is tenant-scoped and deletion is real;
- stateless ``/v1/ask`` keeps working and creates no transcript, so existing integrations do not
  start writing files just because memory exists;
- missing key and disabled memory are reported as 503 with distinct codes, never as a fake answer.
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
from support_assistant.conversation import ConversationStore  # noqa: E402
from support_assistant.conversation.context import Contextualizer  # noqa: E402
from support_assistant.ingest import ingest_all  # noqa: E402
from support_assistant.llm.client import ChatClient  # noqa: E402
from support_assistant.llm.config import ModelConfig  # noqa: E402
from support_assistant.rerank.l3 import L3Reranker  # noqa: E402
from support_assistant.rerank.pipeline import RerankPipeline  # noqa: E402
from support_assistant.retrieval import SearchIndex  # noqa: E402
from support_assistant.settings import AnswerSettings, ChatSettings, IngestSettings, Settings  # noqa: E402
from support_assistant.store import JsonStore  # noqa: E402

FIRST_ANSWER = "Register the target domain in the allowlist [1]."
SECOND_ANSWER = "Wildcards only match one level, so x.y.a.example is not covered [1]."
# The rewrite call must return JSON; the answer call returns prose. Order matters because one
# request can make both calls.
SCRIPT = [FIRST_ANSWER, '{"question": "network.egress.allow wildcard subdomain"}', SECOND_ANSWER]

FOLLOW_UP = "and how about that?"


class ChatApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ingest = ingest_all(IngestSettings())
        cls.payload = cls.ingest.to_json()
        cls.index = SearchIndex(cls.payload["chunks"], cls.ingest.as_of)
        cls.pipeline = RerankPipeline(L3Reranker(as_of=cls.ingest.as_of))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.store = JsonStore(cls.root, index_path=cls.root / "index.json")
        cls.store.save_index(cls.payload)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def setUp(self) -> None:
        self.gateway = FakeGateway().start()
        self.gateway.chat_contents = list(SCRIPT)
        self.conversations = ConversationStore(Path(tempfile.mkdtemp(dir=self.root)), max_turns=10)
        self.settings = replace(
            Settings(),
            answer=AnswerSettings(min_candidates=1),
            chat=ChatSettings(enabled=True, history_turns=4, max_turns=10),
        )
        self.application = self._build(self.settings)
        self.base = self._serve(self.application)

    def tearDown(self) -> None:
        self._stop()
        self.gateway.stop()

    # ------------------------------------------------------------------ helpers

    def _build(self, settings: Settings, *, with_key: bool = True, with_memory: bool = True) -> Application:
        answerer = None
        contextualizer = None
        if with_key:
            chat = ChatClient(
                ModelConfig(model="deepseek-chat", base_url=self.gateway.base_url, api_key="sk-test"),
            )
            answerer = Answerer(chat, AnswerSettings(min_candidates=1))
            contextualizer = Contextualizer(chat, max_chars=300)
        return Application(
            settings=settings,
            index=self.index,
            pipeline=self.pipeline,
            answerer=answerer,
            store=self.store,
            conversations=self.conversations if with_memory else None,
            contextualizer=contextualizer if with_memory else None,
            static_dir=ROOT / "web",
            write_stderr=lambda message: None,
        )

    def _serve(self, application: Application) -> str:
        self.server = create_server(application, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def _stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def call(
        self,
        path: str,
        method: str = "GET",
        body: object | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict]:
        data = None
        merged = dict(headers or {})
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            merged.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(self.base + path, data=data, headers=merged, method=method)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                raw = response.read().decode("utf-8")
                return response.status, json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            return exc.code, json.loads(raw) if raw else {}

    def ask(self, query: str, headers: dict[str, str] | None = None, **body: object) -> tuple[int, dict]:
        payload: dict[str, object] = {"query": query, "top_k": 3}
        payload.update(body)
        return self.call("/v1/chat", "POST", payload, headers=headers)

    # ------------------------------------------------------------------ conversation flow

    def test_follow_up_is_answered_from_the_rewritten_query(self) -> None:
        status, first = self.ask("ERR_NET_4150")
        self.assertEqual(status, 200, first)
        conversation_id = first["conversation_id"]
        self.assertEqual(len(conversation_id), 32)
        self.assertEqual(first["history_turns"], 0)
        self.assertEqual(first["retrieval_query"]["strategy"], "none", "the first turn has no history to resolve")

        status, second = self.ask(FOLLOW_UP, conversation_id=conversation_id)
        self.assertEqual(status, 200, second)
        self.assertEqual(second["conversation_id"], conversation_id, "the conversation must continue")
        self.assertEqual(second["history_turns"], 1)
        self.assertEqual(second["retrieval_query"]["strategy"], "model")
        self.assertEqual(second["retrieval_query"]["query"], "network.egress.allow wildcard subdomain")
        self.assertEqual(second["question"], FOLLOW_UP, "the user's own wording is echoed unchanged")
        self.assertTrue(second["stored"])

        # The model must receive the earlier turn *and* the original wording, not the rewrite alone
        prompt = self.gateway.last_chat_payload["messages"][1]["content"]
        self.assertIn("Earlier turns in this conversation", prompt)
        self.assertIn("ERR_NET_4150", prompt)
        self.assertIn(FOLLOW_UP, prompt)

    def test_transcript_endpoint_returns_both_turns(self) -> None:
        _, first = self.ask("ERR_NET_4150")
        conversation_id = first["conversation_id"]
        self.ask(FOLLOW_UP, conversation_id=conversation_id)

        status, payload = self.call(f"/v1/conversations/{conversation_id}")
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["count"], 2)
        self.assertEqual(payload["turns"][0]["query"], "ERR_NET_4150")
        self.assertEqual(payload["turns"][1]["retrieval_query"], "network.egress.allow wildcard subdomain")
        self.assertTrue(payload["turns"][1]["citations"], "the transcript keeps what the answer cited")

    def test_unknown_conversation_is_404(self) -> None:
        status, payload = self.call("/v1/conversations/" + "f" * 32)
        self.assertEqual(status, 404, payload)
        self.assertEqual(payload["error"]["code"], "conversation_not_found")

    def test_malformed_conversation_id_is_rejected_before_touching_the_filesystem(self) -> None:
        for bad in ("../../etc/passwd", "not-a-hex-id", "0" * 31):
            status, payload = self.ask("ERR_NET_4150", conversation_id=bad)
            self.assertEqual(status, 400, payload)
            self.assertEqual(payload["error"]["code"], "invalid_conversation_id")
        self.assertEqual(self.conversations.count(), 0)

    def test_another_tenant_cannot_read_or_delete(self) -> None:
        mine = {"X-Tenant-Id": "tenant-a"}
        other = {"X-Tenant-Id": "tenant-b"}
        status, first = self.ask("ERR_NET_4150", headers=mine)
        self.assertEqual(status, 200, first)
        conversation_id = first["conversation_id"]

        status, payload = self.call(f"/v1/conversations/{conversation_id}", headers=mine)
        self.assertEqual(status, 200, payload)

        status, payload = self.call(f"/v1/conversations/{conversation_id}", headers=other)
        self.assertEqual(status, 404, "a foreign conversation must not be distinguishable from a missing one")
        status, payload = self.call(f"/v1/conversations/{conversation_id}", "DELETE", headers=other)
        self.assertEqual(status, 404)

        status, payload = self.call(f"/v1/conversations/{conversation_id}", headers=mine)
        self.assertEqual(status, 200, payload)

    def test_delete_forgets_the_transcript(self) -> None:
        _, first = self.ask("ERR_NET_4150")
        conversation_id = first["conversation_id"]
        status, payload = self.call(f"/v1/conversations/{conversation_id}", "DELETE")
        self.assertEqual(status, 200, payload)
        self.assertTrue(payload["deleted"])
        status, payload = self.call(f"/v1/conversations/{conversation_id}")
        self.assertEqual(status, 404, payload)
        self.assertEqual(self.conversations.count(), 0)

    def test_the_next_turn_after_deletion_starts_fresh(self) -> None:
        _, first = self.ask("ERR_NET_4150")
        conversation_id = first["conversation_id"]
        self.call(f"/v1/conversations/{conversation_id}", "DELETE")

        status, payload = self.ask(FOLLOW_UP, conversation_id=conversation_id)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["history_turns"], 0, "a deleted transcript must not be resurrected")

    # ------------------------------------------------------------------ boundaries

    def test_stateless_ask_creates_no_transcript(self) -> None:
        status, payload = self.call("/v1/ask", "POST", {"query": "ERR_NET_4150"})
        self.assertEqual(status, 200, payload)
        self.assertNotIn("conversation_id", payload)
        self.assertEqual(self.conversations.count(), 0)

    def test_chat_without_a_key_returns_503(self) -> None:
        self._stop()
        self.application = self._build(self.settings, with_key=False)
        self.base = self._serve(self.application)
        status, payload = self.ask("ERR_NET_4150")
        self.assertEqual(status, 503, payload)
        self.assertEqual(payload["error"]["code"], "model_unavailable")

    def test_chat_with_memory_disabled_returns_503(self) -> None:
        self._stop()
        self.application = self._build(self.settings, with_memory=False)
        self.base = self._serve(self.application)
        status, payload = self.ask("ERR_NET_4150")
        self.assertEqual(status, 503, payload)
        self.assertEqual(payload["error"]["code"], "chat_disabled")

    def test_health_reports_memory_state(self) -> None:
        status, payload = self.call("/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(payload["chat"], {"enabled": True, "rewrite": True})


if __name__ == "__main__":
    unittest.main()
