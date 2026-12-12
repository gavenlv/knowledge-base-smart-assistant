"""LLM client tests: protocol boundaries covered by a real-HTTP fake gateway."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fake_gateway import FakeGateway  # noqa: E402

from support_assistant.llm.client import (  # noqa: E402
    ChatClient,
    LLMError,
    LLMResponseError,
    LLMTimeout,
    parse_json_object,
    strip_code_fence,
)
from support_assistant.llm.config import ModelConfig  # noqa: E402


class ChatClientTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = FakeGateway().start()
        self.addCleanup(self.gateway.stop)

    def make_client(self, timeout_s: float = 5.0, json_mode: bool = True) -> ChatClient:
        return ChatClient(
            ModelConfig(
                model="deepseek-chat",
                base_url=self.gateway.base_url,
                api_key="sk-test",
                timeout_s=timeout_s,
                json_mode=json_mode,
            )
        )

    def test_returns_content_and_sends_expected_payload(self) -> None:
        client = self.make_client()
        content = client.complete_json("系统", "用户问题")
        self.assertIn("order", content)

        payload = self.gateway.last_chat_payload
        assert payload is not None
        self.assertEqual(payload["model"], "deepseek-chat")
        self.assertEqual(payload["stream"], False)
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual([m["role"] for m in payload["messages"]], ["system", "user"])

    def test_json_mode_can_be_disabled(self) -> None:
        client = self.make_client()
        client.complete_json("系统", "用户", json_mode=False)
        assert self.gateway.last_chat_payload is not None
        self.assertNotIn("response_format", self.gateway.last_chat_payload)

    def test_http_error_maps_to_llm_error(self) -> None:
        self.gateway.chat_behaviors = "error"
        with self.assertRaises(LLMError) as ctx:
            self.make_client().complete_json("系统", "用户")
        self.assertEqual(ctx.exception.status, 503)
        self.assertTrue(ctx.exception.retryable)

    def test_timeout_maps_to_llm_timeout(self) -> None:
        self.gateway.delay_s = 0.5
        with self.assertRaises(LLMTimeout):
            self.make_client(timeout_s=0.1).complete_json("系统", "用户")

    def test_truncated_output_detected(self) -> None:
        # With finish_reason=length the JSON is guaranteed to be incomplete; failing here early is
        # clearer than letting the parser report a syntax error
        self.gateway.chat_behaviors = "truncated"
        with self.assertRaises(LLMResponseError) as ctx:
            self.make_client().complete_json("系统", "用户")
        self.assertIn("truncated", str(ctx.exception))

    def test_gateway_without_json_mode_returns_400(self) -> None:
        self.gateway.chat_behaviors = "no_json_mode"
        with self.assertRaises(LLMError) as ctx:
            self.make_client(json_mode=True).complete_json("系统", "用户")
        self.assertEqual(ctx.exception.status, 400)
        # With json_mode off the same gateway works -- this is the fallback path capability probing takes
        self.assertIn("order", self.make_client(json_mode=False).complete_json("系统", "用户"))


class JsonParsingTest(unittest.TestCase):
    def test_strip_code_fence(self) -> None:
        self.assertEqual(strip_code_fence('```json\n{"a": 1}\n```'), '{"a": 1}')
        self.assertEqual(strip_code_fence('{"a": 1}'), '{"a": 1}')

    def test_parse_fenced_and_wrapped(self) -> None:
        self.assertEqual(parse_json_object('```json\n{"order": [1, 2]}\n```'), {"order": [1, 2]})
        self.assertEqual(parse_json_object('排序如下：{"order": [2, 1]} 以上。'), {"order": [2, 1]})

    def test_parse_rejects_non_json(self) -> None:
        with self.assertRaises(LLMResponseError):
            parse_json_object("抱歉我无法完成")
        with self.assertRaises(LLMResponseError):
            parse_json_object("[1, 2, 3]")


if __name__ == "__main__":
    unittest.main()
