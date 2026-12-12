"""Capability probing and degradation pipeline tests.

Covers the two rules of docs/10 §6.1:
- an L1 failure goes straight to L3 (skipping the slower L2)
- degradation is invisible to the user, but must emit an event (otherwise a service stuck on L3
  forever goes unnoticed)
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

from fake_gateway import FakeGateway  # noqa: E402

from support_assistant.llm.client import ChatClient  # noqa: E402
from support_assistant.llm.config import ModelConfig, RerankEndpointConfig  # noqa: E402
from support_assistant.rerank.capability import Capability, CapabilityProbe  # noqa: E402
from support_assistant.rerank.l1 import CrossEncoderReranker  # noqa: E402
from support_assistant.rerank.l2 import ListwiseConfig, ListwiseReranker  # noqa: E402
from support_assistant.rerank.l3 import L3Reranker  # noqa: E402
from support_assistant.rerank.pipeline import RerankPipeline  # noqa: E402
from support_assistant.rerank.types import Candidate  # noqa: E402

TODAY = date(2026, 12, 12)


def make_candidates(count: int) -> list[Candidate]:
    return [
        Candidate(chunk_id=f"c{i}", path=f"d{i}.mdx", title=f"标题{i}", text=f"片段{i}", rrf_rank=i + 1)
        for i in range(count)
    ]


class StubProbe:
    def __init__(self, capability: Capability) -> None:
        self._capability = capability

    def get(self, force: bool = False) -> Capability:
        return self._capability


def capability(rerank: bool, chat_json: bool) -> Capability:
    from datetime import datetime, timezone

    return Capability(rerank=rerank, chat_json=chat_json, probed_at=datetime.now(timezone.utc))


class CapabilityProbeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = FakeGateway().start()
        self.addCleanup(self.gateway.stop)
        self.chat = ChatClient(
            ModelConfig(model="deepseek-chat", base_url=self.gateway.base_url, api_key="sk-test", timeout_s=5.0)
        )

    def make_rerank(self, timeout_s: float = 2.0) -> CrossEncoderReranker:
        return CrossEncoderReranker(
            RerankEndpointConfig(url=self.gateway.base_url + "/rerank", model="bge", timeout_s=timeout_s)
        )

    def test_all_capabilities_present(self) -> None:
        probe = CapabilityProbe(self.chat, self.make_rerank())
        cap = probe.get()
        self.assertTrue(cap.rerank)
        self.assertTrue(cap.chat_json)
        self.assertEqual(cap.best_tier(), "L1")

    def test_rerank_absent_falls_to_l2(self) -> None:
        self.gateway.rerank_behaviors = "error"
        cap = CapabilityProbe(self.chat, self.make_rerank()).get()
        self.assertFalse(cap.rerank)
        self.assertTrue(cap.chat_json)
        self.assertEqual(cap.best_tier(), "L2")
        self.assertIn("rerank endpoint unavailable", cap.detail["rerank"])

    def test_no_rerank_client_configured(self) -> None:
        cap = CapabilityProbe(self.chat, None).get()
        self.assertFalse(cap.rerank)
        self.assertEqual(cap.detail["rerank"], "no endpoint configured")

    def test_gateway_without_json_mode_still_usable(self) -> None:
        # Some self-hosted gateways reject response_format with 400; the capability layer degrades to
        # a prompt-only constraint and probes once more
        self.gateway.chat_behaviors = "no_json_mode"
        cap = CapabilityProbe(self.chat, None).get()
        self.assertTrue(cap.chat_json)
        self.assertIn("response_format", cap.detail["chat_json"])

    def test_chat_failure_marks_unavailable(self) -> None:
        self.gateway.chat_behaviors = "malformed"
        cap = CapabilityProbe(self.chat, None).get()
        self.assertFalse(cap.chat_json)
        self.assertEqual(cap.best_tier(), "L3")

    def test_timeout_marks_unavailable(self) -> None:
        self.gateway.delay_s = 0.4
        cap = CapabilityProbe(self.chat, None, probe_timeout_s=0.1).get()
        self.assertFalse(cap.chat_json)

    def test_ttl_caches_and_force_reprobes(self) -> None:
        now = [1000.0]
        probe = CapabilityProbe(self.chat, None, ttl_s=60.0, clock=lambda: now[0])
        probe.get()
        calls_after_first = self.gateway.chat_calls

        probe.get()
        self.assertEqual(self.gateway.chat_calls, calls_after_first)

        now[0] += 61.0  # past the TTL
        probe.get()
        self.assertGreater(self.gateway.chat_calls, calls_after_first)

        calls_before_force = self.gateway.chat_calls
        probe.get(force=True)
        self.assertGreater(self.gateway.chat_calls, calls_before_force)

    def test_to_dict_is_log_friendly(self) -> None:
        payload = CapabilityProbe(self.chat, None).get().to_dict()
        self.assertEqual(payload["best_tier"], "L2")
        self.assertIn("probed_at", payload)
        self.assertIn("detail", payload)


class PipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = FakeGateway().start()
        self.addCleanup(self.gateway.stop)
        self.events: list[tuple[str, dict]] = []
        self.chat = ChatClient(
            ModelConfig(model="deepseek-chat", base_url=self.gateway.base_url, api_key="sk-test", timeout_s=5.0)
        )
        self.l3 = L3Reranker(as_of=TODAY)

    def make_l1(self) -> CrossEncoderReranker:
        return CrossEncoderReranker(
            RerankEndpointConfig(url=self.gateway.base_url + "/rerank", model="bge", timeout_s=2.0)
        )

    def make_l2(self) -> ListwiseReranker:
        return ListwiseReranker(self.chat, ListwiseConfig(timeout_s=5.0))

    def pipeline(self, *, l1=None, l2=None, cap: Capability | None = None) -> RerankPipeline:
        return RerankPipeline(
            self.l3,
            l1=l1,
            l2=l2,
            capability=StubProbe(cap) if cap else None,
            on_event=lambda name, fields: self.events.append((name, dict(fields))),
        )

    def test_uses_l1_when_available(self) -> None:
        outcome = self.pipeline(l1=self.make_l1(), l2=self.make_l2(), cap=capability(True, True)).rerank(
            "问题", make_candidates(4)
        )
        self.assertEqual(outcome.tier, "L1")
        self.assertIsNone(outcome.degraded_from)
        self.assertEqual(self.gateway.chat_calls, 0)  # with L1 available, no extra LLM call may be spent

    def test_l1_failure_jumps_to_l3_not_l2(self) -> None:
        self.gateway.rerank_behaviors = "error"
        outcome = self.pipeline(l1=self.make_l1(), l2=self.make_l2(), cap=capability(True, True)).rerank(
            "问题", make_candidates(4)
        )
        self.assertEqual(outcome.tier, "L3")
        self.assertEqual(outcome.degraded_from, "L1")
        self.assertEqual(self.gateway.chat_calls, 0)  # key point: after an L1 failure the slower L2 must not be tried
        self.assertIn("rerank.degraded", [name for name, _ in self.events])

    def test_uses_l2_when_no_rerank_endpoint(self) -> None:
        outcome = self.pipeline(l1=None, l2=self.make_l2(), cap=capability(False, True)).rerank(
            "问题", make_candidates(3)
        )
        self.assertEqual(outcome.tier, "L2")
        self.assertEqual(self.gateway.chat_calls, 1)

    def test_l2_failure_degrades_to_l3(self) -> None:
        self.gateway.chat_behaviors = "malformed"
        outcome = self.pipeline(l1=None, l2=self.make_l2(), cap=capability(False, True)).rerank(
            "问题", make_candidates(3)
        )
        self.assertEqual(outcome.tier, "L3")
        self.assertEqual(outcome.degraded_from, "L2")
        self.assertEqual(len(outcome.results), 3)

    def test_capability_saying_chat_broken_skips_l2(self) -> None:
        outcome = self.pipeline(l1=None, l2=self.make_l2(), cap=capability(False, False)).rerank(
            "问题", make_candidates(3)
        )
        self.assertEqual(outcome.tier, "L3")
        self.assertEqual(self.gateway.chat_calls, 0)

    def test_l3_only(self) -> None:
        outcome = self.pipeline().rerank("问题", make_candidates(3))
        self.assertEqual(outcome.tier, "L3")
        self.assertIsNone(outcome.degraded_from)

    def test_empty_candidates(self) -> None:
        outcome = self.pipeline(l1=self.make_l1(), l2=self.make_l2()).rerank("问题", [])
        self.assertEqual(outcome.results, [])
        self.assertEqual(self.gateway.rerank_calls, 0)

    def test_top_k_applies_to_every_tier(self) -> None:
        outcome = self.pipeline(l1=None, l2=self.make_l2(), cap=capability(False, True)).rerank(
            "问题", make_candidates(5), top_k=2
        )
        self.assertEqual(len(outcome.results), 2)

    def test_outcome_is_serialisable(self) -> None:
        payload = self.pipeline().rerank("问题", make_candidates(2)).to_dict()
        self.assertEqual(payload["tier"], "L3")
        self.assertIn("results", payload)
        self.assertEqual(payload["results"][0]["tier"], "L3")


if __name__ == "__main__":
    unittest.main()
