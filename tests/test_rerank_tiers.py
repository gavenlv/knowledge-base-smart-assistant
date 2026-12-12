"""L1 / L2 rerank tests.

Both tiers are exercised through a real HTTP fake gateway, focusing on the realistic case where
"the model does not follow the rules": fenced output, missing indices, prose instead of JSON,
timeouts, and endpoints with an unexpected shape.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fake_gateway import FakeGateway  # noqa: E402

from support_assistant.llm.client import ChatClient  # noqa: E402
from support_assistant.llm.config import ModelConfig, RerankEndpointConfig  # noqa: E402
from support_assistant.rerank.l1 import CrossEncoderConfig, CrossEncoderReranker  # noqa: E402
from support_assistant.rerank.l2 import ListwiseConfig, ListwiseReranker  # noqa: E402
from support_assistant.rerank.types import Candidate, RerankUnavailable  # noqa: E402


def make_candidates(count: int, *, text: str = "片段内容", version: str | None = None, deprecated: bool = False) -> list[Candidate]:
    return [
        Candidate(
            chunk_id=f"c{i}",
            path=f"corpus/docs/d{i}.mdx",
            title=f"标题{i}",
            text=f"{text}{i}",
            rrf_rank=i + 1,
            version_label=version,
            deprecated=deprecated,
        )
        for i in range(count)
    ]


class L1Test(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = FakeGateway().start()
        self.addCleanup(self.gateway.stop)

    def reranker(self, *, top_n: int = 12, direction: str = "higher", ranking: CrossEncoderConfig | None = None) -> CrossEncoderReranker:
        config = RerankEndpointConfig(
            url=self.gateway.base_url + "/rerank",
            model="bge-reranker",
            timeout_s=2.0,
            top_n=top_n,
            score_direction=direction,
        )
        return CrossEncoderReranker(config, ranking)

    def test_sorts_by_relevance(self) -> None:
        results = self.reranker().rerank("就绪探针超时", make_candidates(5))
        self.assertEqual([r.candidate.chunk_id for r in results][0], "c0")
        self.assertEqual(results[0].tier, "L1")
        self.assertAlmostEqual(results[0].score, 1.0)
        self.assertAlmostEqual(results[-1].score, 0.0)
        self.assertIn("rerank", results[0].breakdown)

    def test_sends_documents_and_top_n(self) -> None:
        self.reranker(top_n=3).rerank("问题", make_candidates(5))
        payload = self.gateway.last_rerank_payload
        assert payload is not None
        self.assertEqual(len(payload["documents"]), 5)
        self.assertEqual(payload["top_n"], 3)
        self.assertEqual(payload["model"], "bge-reranker")

    def test_score_direction_lower_is_inverted(self) -> None:
        self.gateway.rerank_behaviors = "lower"
        results = self.reranker(direction="lower").rerank("问题", make_candidates(4))
        # Distance-style score: index 0 has the smallest distance, so it is the most relevant
        self.assertEqual(results[0].candidate.chunk_id, "c0")
        self.assertAlmostEqual(results[0].score, 1.0)

    def test_accepts_score_key(self) -> None:
        self.gateway.rerank_behaviors = "score_key"
        results = self.reranker().rerank("问题", make_candidates(3))
        self.assertEqual(results[0].candidate.chunk_id, "c0")

    def test_missing_candidates_are_kept_at_bottom(self) -> None:
        # The endpoint may return only top_n items; dropping the unreturned candidates would make
        # the fallback material vanish out of thin air
        self.gateway.rerank_behaviors = "sparse"
        results = self.reranker().rerank("问题", make_candidates(4))
        self.assertEqual(len(results), 4)
        self.assertTrue(results[-1].breakdown.get("unscored"))
        self.assertEqual(results[-1].score, 0.0)

    def test_endpoint_missing_raises_unavailable(self) -> None:
        self.gateway.rerank_behaviors = "error"
        with self.assertRaises(RerankUnavailable):
            self.reranker().rerank("问题", make_candidates(3))

    def test_broken_payload_raises_unavailable(self) -> None:
        self.gateway.rerank_behaviors = "broken"
        with self.assertRaises(RerankUnavailable):
            self.reranker().rerank("问题", make_candidates(3))

    def test_candidate_k_and_max_chars_are_respected(self) -> None:
        candidates = make_candidates(40, text="很长的片段" * 100)
        self.reranker(ranking=CrossEncoderConfig(candidate_k=10, max_chars=100)).rerank("问题", candidates)
        payload = self.gateway.last_rerank_payload
        assert payload is not None
        self.assertEqual(len(payload["documents"]), 10)
        self.assertLessEqual(max(len(d) for d in payload["documents"]), 100)


class L2Test(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = FakeGateway().start()
        self.addCleanup(self.gateway.stop)
        self.events: list[tuple[str, dict]] = []
        self.client = ChatClient(
            ModelConfig(model="deepseek-chat", base_url=self.gateway.base_url, api_key="sk-test", timeout_s=5.0)
        )

    def reranker(self, **overrides) -> ListwiseReranker:
        config = ListwiseConfig(timeout_s=overrides.pop("timeout_s", 5.0), **overrides)
        return ListwiseReranker(self.client, config, on_event=lambda name, fields: self.events.append((name, dict(fields))))

    def test_follows_model_order(self) -> None:
        # The fake gateway always returns the reverse order, verifying that the result really follows
        # the order given by the model and not the RRF rank
        results = self.reranker().rerank("问题", make_candidates(3))
        self.assertEqual([r.candidate.chunk_id for r in results], ["c2", "c1", "c0"])
        self.assertEqual(results[0].tier, "L2")
        self.assertAlmostEqual(results[0].score, 1.0)
        self.assertAlmostEqual(results[-1].score, 1 / 3)

    def test_prompt_carries_version_and_deprecation(self) -> None:
        candidates = make_candidates(2, version="v1.8", deprecated=True)
        self.reranker().rerank("旧版怎么写", candidates)
        payload = self.gateway.last_chat_payload
        assert payload is not None
        user_text = payload["messages"][1]["content"]
        self.assertIn("version=v1.8", user_text)
        self.assertIn("deprecated=yes", user_text)
        self.assertIn("Candidate passages (2 in total)", user_text)

    def test_partial_order_fills_missing_and_emits_event(self) -> None:
        self.gateway.chat_behaviors = "partial"
        results = self.reranker().rerank("问题", make_candidates(4))
        self.assertEqual(len(results), 4)
        self.assertIn("listwise_partial", [name for name, _ in self.events])
        # Missing items are appended at the end in original RRF order; positions are never guessed
        self.assertEqual([r.candidate.chunk_id for r in results], ["c3", "c2", "c0", "c1"])

    def test_retries_once_then_succeeds(self) -> None:
        self.gateway.chat_behaviors = ["malformed", "ok"]
        results = self.reranker().rerank("问题", make_candidates(2))
        self.assertEqual(len(results), 2)
        self.assertEqual(self.gateway.chat_calls, 2)
        self.assertIn("listwise_retry", [name for name, _ in self.events])

    def test_two_malformed_outputs_degrade(self) -> None:
        self.gateway.chat_behaviors = "malformed"
        with self.assertRaises(RerankUnavailable):
            self.reranker().rerank("问题", make_candidates(2))
        self.assertEqual(self.gateway.chat_calls, 2)  # first attempt + 1 retry

    def test_timeout_does_not_retry(self) -> None:
        # Retrying on timeout only doubles the first-token latency; must degrade immediately
        self.gateway.delay_s = 0.4
        with self.assertRaises(RerankUnavailable):
            self.reranker(timeout_s=0.1).rerank("问题", make_candidates(2))
        self.assertEqual(self.gateway.chat_calls, 1)

    def test_accepts_fenced_and_alt_key_shapes(self) -> None:
        for behavior in ("wrapped", "alt_key"):
            self.gateway.chat_behaviors = behavior
            results = self.reranker().rerank("问题", make_candidates(3))
            self.assertEqual([r.candidate.chunk_id for r in results], ["c2", "c1", "c0"])

    def test_shortlist_caps_candidates(self) -> None:
        results = self.reranker(shortlist=5).rerank("问题", make_candidates(40))
        self.assertEqual(len(results), 5)
        payload = self.gateway.last_chat_payload
        assert payload is not None
        self.assertIn("Candidate passages (5 in total)", payload["messages"][1]["content"])

    def test_empty_input(self) -> None:
        self.assertEqual(self.reranker().rerank("问题", []), [])
        self.assertEqual(self.gateway.chat_calls, 0)


class L2RealCorpusTest(unittest.TestCase):
    """Verify with the real corpus that the prompt can be built and its size stays under control --
    this is the easiest thing to trip over before going live."""

    def setUp(self) -> None:
        self.gateway = FakeGateway().start()
        self.addCleanup(self.gateway.stop)
        self.client = ChatClient(
            ModelConfig(model="deepseek-chat", base_url=self.gateway.base_url, api_key="sk-test", timeout_s=5.0)
        )

    def test_prompt_fits_budget_and_carries_labels(self) -> None:
        from test_l3_rerank import load_corpus_candidates

        candidates = load_corpus_candidates()
        reranker = ListwiseReranker(self.client, ListwiseConfig(timeout_s=5.0, shortlist=20))
        results = reranker.rerank("ERR_DEPLOY_3308 怎么排查", candidates)

        self.assertEqual(len(results), 20)
        payload = self.gateway.last_chat_payload
        assert payload is not None
        prompt = payload["messages"][1]["content"]

        # 20 documents x 160 characters + metadata should be well below the context budget; exceeding
        # it means the truncation config has been broken
        self.assertLess(len(prompt), 6000)
        for candidate in candidates[:20]:
            self.assertIn(f"path={candidate.path}", prompt)
        # Deprecated documents must carry the marker, otherwise the model ranks the old v1 wording first
        self.assertIn("deprecated=yes", prompt)
        self.assertIn("version=v1.8", prompt)


if __name__ == "__main__":
    unittest.main()
