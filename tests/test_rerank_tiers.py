"""L1 / L2 重排测试。

两者都通过真 HTTP 假网关验证，重点覆盖「模型不按规矩输出」的真实情况：
代码块包裹、少给编号、输出散文、超时、端点结构不符。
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
        # 距离型分数：index 0 距离最小 → 最相关
        self.assertEqual(results[0].candidate.chunk_id, "c0")
        self.assertAlmostEqual(results[0].score, 1.0)

    def test_accepts_score_key(self) -> None:
        self.gateway.rerank_behaviors = "score_key"
        results = self.reranker().rerank("问题", make_candidates(3))
        self.assertEqual(results[0].candidate.chunk_id, "c0")

    def test_missing_candidates_are_kept_at_bottom(self) -> None:
        # 端点可能只回 top_n 条；丢掉未返回的候选会让兜底信息凭空消失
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
        # 假网关固定返回逆序，验证结果确实按模型给的顺序而不是按 RRF 名次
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
        self.assertIn("deprecated=已废弃", user_text)
        self.assertIn("共 2 条", user_text)

    def test_partial_order_fills_missing_and_emits_event(self) -> None:
        self.gateway.chat_behaviors = "partial"
        results = self.reranker().rerank("问题", make_candidates(4))
        self.assertEqual(len(results), 4)
        self.assertIn("listwise_partial", [name for name, _ in self.events])
        # 缺失项按 RRF 原序补在末尾，不做位置猜测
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
        self.assertEqual(self.gateway.chat_calls, 2)  # 首次 + 1 次重试

    def test_timeout_does_not_retry(self) -> None:
        # 超时重试只会让首 token 延迟翻倍，必须直接降级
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
        self.assertIn("共 5 条", payload["messages"][1]["content"])

    def test_empty_input(self) -> None:
        self.assertEqual(self.reranker().rerank("问题", []), [])
        self.assertEqual(self.gateway.chat_calls, 0)


class L2RealCorpusTest(unittest.TestCase):
    """用真实语料验证提示词可构造、体积可控——这是上线前最容易踩的一脚。"""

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

        # 20 篇 × 160 字符 + 元数据，应显著低于上下文预算；超了说明截断配置被改坏
        self.assertLess(len(prompt), 6000)
        for candidate in candidates[:20]:
            self.assertIn(f"path={candidate.path}", prompt)
        # 废弃文档必须带标记，否则模型会把 v1 的旧写法排到前面
        self.assertIn("deprecated=已废弃", prompt)
        self.assertIn("version=v1.8", prompt)


if __name__ == "__main__":
    unittest.main()
