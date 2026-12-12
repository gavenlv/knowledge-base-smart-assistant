"""Retrieval tests (docs/06 §3).

Assertion source: the ``retrieval`` section of ``testdata/golden/expectations.yaml``.
No model is involved here (the pipeline only has L3), so the tests are fully offline, deterministic
and take milliseconds -- "identifier recall" and "deprecation down-weighting" should never depend on
model capability, otherwise gateway jitter would turn the regression red at random.

Focus:
- for error-code/field-name style queries, exact matching must land the document in the top K;
- an explicit v1 question must still surface deprecated documents (down-weighting != deletion);
- for a current-version question, v1 documents must not occupy the top 3;
- the same query must produce the same ranking (a prerequisite for reproducible evaluation).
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
        # L3 only: the test verifies retrieval and prior weighting, so it must not fail as a whole
        # just because a model endpoint is unavailable
        cls.pipeline = RerankPipeline(L3Reranker(as_of=cls.ingest.as_of))
        cls.service = SearchService(cls.index, cls.pipeline, RetrievalSettings())

    def search_paths(self, query: str, top_k: int) -> list[str]:
        outcome = self.service.search(query, top_k=top_k)
        return [item.candidate.path for item in outcome.results]

    # ------------------------------------------------------------------ contract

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
        self.assertIn(current, paths, "the current-version document must be retrieved")
        if deprecated in paths:
            self.assertLess(paths.index(current), paths.index(deprecated), "a deprecated document must not rank ahead of the current version")

        stale = next((item for item in self.service.search("旧版 values 里 resources.cpu 怎么写", top_k=5).results
                      if item.candidate.path == deprecated), None)
        self.assertIsNotNone(stale, "an explicit old-version question must still find deprecated documents (down-weighting != deletion)")
        assert stale is not None
        self.assertTrue(stale.candidate.deprecated, f"the flag must be present, otherwise the front end cannot show '{case['requireBadge']}'")

    def test_legacy_query_lifts_deprecated_chunk_to_top(self) -> None:
        # Without asking about the old version the old document is pushed back; an explicit v1
        # question must bring it forward, otherwise that part of the knowledge is effectively deleted
        current_top = self.search_paths("deploy.yaml 怎么写", 3)
        self.assertNotIn("corpus/docs/v1/deploy-legacy.mdx", current_top)

        legacy_top = self.search_paths("v1 的 deploy.yaml 怎么写", 3)
        self.assertIn("corpus/docs/v1/deploy-legacy.mdx", legacy_top)

    # ------------------------------------------------------------------ retrieval itself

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
        # Turn off keyword and trigram recall, leaving only the identifier path: this is the floor for
        # "an error-code query must not be diluted by semantic retrieval"
        greedy = self.index.recall("ERR_NET_4150", limit=10, use_keyword=False, use_trigram=False)
        paths = [candidate.path for candidate in greedy]
        # The error-code index page and the dedicated page must both be near the top
        self.assertIn("corpus/docs/network/egress-allowlist.mdx", paths[:5])
        self.assertIn("corpus/docs/ops/troubleshooting-index.mdx", paths[:3])
        # A runtime-platform page that merely mentions the error code must not rank above the dedicated page
        compute = [index for index, path in enumerate(paths) if path.startswith("corpus/docs/compute/")]
        self.assertTrue(compute, "runtime-platform pages should be recalled (they do mention the error code)")
        self.assertLess(paths.index("corpus/docs/network/egress-allowlist.mdx"), min(compute))

    def test_keyword_route_handles_chinese(self) -> None:
        # A lexically aligned query (the user's words match the document) must hit even without the
        # identifier path.
        # Pure synonym rewrites ("出站白名单怎么配" vs "允许清单" in the document) need the vector path,
        # see docs/10 §3.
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
            # With no candidates it must return an empty result instead of raising; the answering
            # layer relies on that to refuse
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
        self.assertTrue(any("[deprecated]" in line for line in lines), "deprecated documents must carry a display-layer marker")
        self.assertTrue(all("score=" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
