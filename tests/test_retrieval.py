"""检索的测试（docs/06 §3）。

断言来源：``testdata/golden/expectations.yaml`` 的 ``retrieval`` 段。
这里不接模型（pipeline 只装 L3），因此测试完全离线、确定性、毫秒级——
「标识符召回」和「废弃降权」本来就不该依赖模型能力，否则网关抖动会让回归结果随机变红。

重点：
- 错误码/字段名这类查询，靠精确匹配必须进前 K；
- 显式问 v1 时必须能捞出废弃文档（降权 ≠ 删除）；
- 问当前版本时，v1 文档不得占住前 3；
- 同一查询必须给出同一排序（评测可复现的前提）。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from support_assistant.ingest import ingest_all  # noqa: E402
from support_assistant.rerank.l3 import L3Reranker  # noqa: E402
from support_assistant.rerank.pipeline import RerankPipeline  # noqa: E402
from support_assistant.retrieval import SearchIndex, SearchService, format_hits  # noqa: E402
from support_assistant.settings import IngestSettings, RetrievalSettings  # noqa: E402

EXPECTATIONS_PATH = ROOT / "testdata" / "golden" / "expectations.yaml"


class RetrievalContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.expectations = yaml.safe_load(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
        cls.ingest = ingest_all(IngestSettings())
        payload = cls.ingest.to_json()
        cls.index = SearchIndex(payload["chunks"], cls.ingest.as_of)
        # 只装 L3：测试要验证的是检索与先验加权，不能因为模型端点不可用就整组失败
        cls.pipeline = RerankPipeline(L3Reranker(as_of=cls.ingest.as_of))
        cls.service = SearchService(cls.index, cls.pipeline, RetrievalSettings())

    def search_paths(self, query: str, top_k: int) -> list[str]:
        outcome = self.service.search(query, top_k=top_k)
        return [item.candidate.path for item in outcome.results]

    # ------------------------------------------------------------------ 契约

    def test_identifier_recall_matches_expectations(self) -> None:
        for case in self.expectations["retrieval"]["identifierRecall"]:
            with self.subTest(query=case["query"]):
                paths = self.search_paths(case["query"], case["topK"])
                self.assertLessEqual(len(paths), case["topK"])
                for expected in case["must_hit"]:
                    self.assertIn(expected, paths)

    def test_version_filter_excludes_legacy_for_current_question(self) -> None:
        for case in self.expectations["retrieval"]["versionFilter"]:
            if "must_not_hit_top" not in case:
                continue
            with self.subTest(query=case["query"]):
                paths = self.search_paths(case["query"], case["must_not_hit_top"])
                for excluded in case["excluded"]:
                    self.assertNotIn(excluded, paths)

    def test_explicit_v1_question_finds_legacy_docs(self) -> None:
        for case in self.expectations["retrieval"]["versionFilter"]:
            if not case.get("must_hit"):
                continue
            with self.subTest(query=case["query"]):
                paths = self.search_paths(case["query"], case["topK"])
                for expected in case["must_hit"]:
                    self.assertIn(expected, paths)

    def test_deprecation_ranking_keeps_current_first(self) -> None:
        case = self.expectations["retrieval"]["deprecationRanking"][0]
        current, deprecated = case["orderedBefore"]["current"], case["orderedBefore"]["deprecated"]

        outcome = self.service.search(case["query"], top_k=12)
        paths = [item.candidate.path for item in outcome.results]
        self.assertIn(current, paths, "当前版本文档必须被检索到")
        if deprecated in paths:
            self.assertLess(paths.index(current), paths.index(deprecated), "废弃文档不得排在当前版本之前")

        stale = next((item for item in self.service.search("旧版 values 里 resources.cpu 怎么写", top_k=5).results
                      if item.candidate.path == deprecated), None)
        self.assertIsNotNone(stale, "显式问旧版时必须捞得到废弃文档（降权 ≠ 删除）")
        assert stale is not None
        self.assertTrue(stale.candidate.deprecated, f"必须带废弃标记，前端才能显示「{case['requireBadge']}」")

    def test_legacy_query_lifts_deprecated_chunk_to_top(self) -> None:
        # 不问旧版时旧文档被压到后面；明确问 v1 时它必须回到前面，否则等于删掉这部分知识
        current_top = self.search_paths("deploy.yaml 怎么写", 3)
        self.assertNotIn("corpus/docs/v1/deploy-legacy.mdx", current_top)

        legacy_top = self.search_paths("v1 的 deploy.yaml 怎么写", 3)
        self.assertIn("corpus/docs/v1/deploy-legacy.mdx", legacy_top)

    # ------------------------------------------------------------------ 检索本身

    def test_index_contains_only_ingested_chunks(self) -> None:
        paths = {chunk["doc_path"] for chunk in self.index.chunks}
        self.assertNotIn("adversarial/secret-leak.yaml", paths)
        self.assertEqual(len(self.index), len(self.ingest.chunks))

    def test_stats_report_documents_and_snapshot(self) -> None:
        stats = self.index.stats()
        self.assertEqual(stats["as_of"], self.ingest.as_of.isoformat())
        self.assertGreaterEqual(stats["documents"], 20)
        self.assertGreater(stats["vocabulary"], 0)

    def test_identifier_route_alone_is_enough(self) -> None:
        # 关掉关键词与三元组，只靠标识符路：这是「错误码查询不能被语义检索稀释」的底线
        greedy = self.index.recall("ERR_NET_4150", limit=10, use_keyword=False, use_trigram=False)
        paths = [candidate.path for candidate in greedy]
        # 错误码总表与专页都必须在前排
        self.assertIn("corpus/docs/network/egress-allowlist.mdx", paths[:5])
        self.assertIn("corpus/docs/ops/troubleshooting-index.mdx", paths[:3])
        # 顺带提及该错误码的运行平台页不能排到专页前面
        compute = [index for index, path in enumerate(paths) if path.startswith("corpus/docs/compute/")]
        self.assertTrue(compute, "运行平台页应被召回（它们确实提到了该错误码）")
        self.assertLess(paths.index("corpus/docs/network/egress-allowlist.mdx"), min(compute))

    def test_keyword_route_handles_chinese(self) -> None:
        # 词面对齐的查询（用户用的词和文档一致）不依赖标识符也应当命中。
        # 纯同义改写（「出站白名单怎么配」vs 文档里的「允许清单」）需要向量路，见 docs/10 §3。
        candidates = self.index.recall("允许清单怎么登记", limit=10, use_identifier=False, use_trigram=False)
        paths = [candidate.path for candidate in candidates]
        self.assertEqual(paths[:3], ["corpus/docs/network/egress-allowlist.mdx"] * 3)

    def test_recall_limit_is_respected(self) -> None:
        for limit in (1, 5, 40):
            self.assertLessEqual(len(self.index.recall("部署", limit=limit)), limit)

    def test_empty_and_nonsense_queries(self) -> None:
        for query in ("", "   ", "zzzz-不存在的词-qqqq"):
            outcome = self.service.search(query, top_k=5)
            self.assertEqual(outcome.tier, "L3")
            # 无候选时必须返回空结果而不是抛异常，问答层据此走拒答
            self.assertIsInstance(outcome.results, list)

    def test_results_are_deterministic(self) -> None:
        first = [(i.candidate.path, i.candidate.title, round(i.score, 9)) for i in self.service.search("就绪探针", top_k=8).results]
        second = [(i.candidate.path, i.candidate.title, round(i.score, 9)) for i in self.service.search("就绪探针", top_k=8).results]
        self.assertEqual(first, second)

    def test_top_k_is_honoured_by_service(self) -> None:
        outcome = self.service.search("错误码", top_k=3)
        self.assertLessEqual(len(outcome.results), 3)

    def test_candidates_carry_metadata_for_answering(self) -> None:
        outcome = self.service.search("resources.requests.cpu", top_k=3)
        top = outcome.results[0].candidate
        self.assertTrue(top.chunk_id)
        self.assertTrue(top.path.startswith("corpus/docs/"))
        self.assertGreater(top.rrf_rank, 0)
        self.assertIsNotNone(top.updated)

    def test_format_hits_marks_deprecated(self) -> None:
        outcome = self.service.search("v1 的 deploy.yaml 怎么写", top_k=12)
        lines = list(format_hits(outcome, limit=12))
        self.assertTrue(lines)
        self.assertTrue(any("[废弃]" in line for line in lines), "废弃文档必须在展示层有标记")
        self.assertTrue(all("score=" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
