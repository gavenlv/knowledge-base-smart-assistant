"""Vector recall tests: both the with-vector and without-vector paths must hold (docs/06 §3, docs/10 §2.3/§3).

Verified at two levels:

1. **Mechanics layer** (synthetic small corpus + stub embedder): only the vector path can surface a
   passage that is synonymous but shares no words; with the vector path off it cannot be found --
   which proves the fourth path really works instead of being hit incidentally by the other three;
2. **Regression layer** (real corpus + fake-gateway hashed vectors): with the vector path enabled,
   identifier recall and version rules in the golden set must still hold. The fourth path may only
   complement, never dilute the floor of "pasting an error code must hit".
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import yaml  # noqa: E402

from fake_gateway import FakeGateway  # noqa: E402

from support_assistant.embeddings import EmbeddingClient, EmbeddingConfig, normalize  # noqa: E402
from support_assistant.ingest import ingest_all  # noqa: E402
from support_assistant.rerank.l3 import L3Reranker  # noqa: E402
from support_assistant.rerank.pipeline import RerankPipeline  # noqa: E402
from support_assistant.retrieval import SearchIndex, SearchService  # noqa: E402
from support_assistant.settings import IngestSettings, RetrievalSettings  # noqa: E402
from support_assistant.vector_index import VectorDimMismatch, VectorIndex  # noqa: E402

EXPECTATIONS_PATH = ROOT / "testdata" / "golden" / "expectations.yaml"
AS_OF = date(2026, 11, 22)


def _chunk(index: int, path: str, title: str, heading: str, text: str) -> dict:
    return {
        "id": f"{path}#{index}",
        "doc_path": path,
        "doc_title": title,
        "heading": heading,
        "text": text,
        "order": index,
        "identifiers": [],
        "version_label": None,
        "deprecated": False,
        "fidelity": 1.0,
        "updated": "2026-11-01",
        "url": f"https://docs.internal.example/{path}",
    }


SYNTHETIC = [
    _chunk(0, "docs/network/egress.mdx", "网络访问", "允许清单", "在允许清单里登记目标域名，例如 api.example.com"),
    _chunk(1, "docs/deploy/resources.mdx", "资源规格", "OOM 排查", "容器内存超过 limits.memory 时会被 OOMKilled"),
    _chunk(2, "docs/ops/probe.mdx", "可观测性", "readiness", "readiness 探针失败时不会重启容器，只会摘除流量"),
    _chunk(3, "docs/billing/invoice.mdx", "计费", "账单", "账单按小时结算，跨月按自然日拆分"),
]


class SynonymEmbedder:
    """Stub embedder: map synonyms onto the same concept axis.

    What a real model does for "白名单 ≈ 允许清单" is simulated here with a small table. It serves the
    test only: it verifies that the fusion formula really counts the vector rank in, not that the
    vectors are any good.
    """

    model = "stub-embed-v1"
    GROUPS = (
        {"白名单", "允许清单", "egress", "出站"},
        {"内存", "oom", "oomkilled", "内存不足"},
        {"探针", "readiness", "就绪"},
    )

    def embed(self, texts):
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        vector = [0.0] * len(self.GROUPS)
        for index, group in enumerate(self.GROUPS):
            vector[index] = float(sum(lowered.count(word) for word in group))
        if not any(vector):
            return [0.0] * len(self.GROUPS)  # unrelated text gets a zero vector, so cosine 0 is not read as weak relevance
        return normalize(vector)


class VectorRecallMechanicsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.embedder = SynonymEmbedder()
        self.vectors = VectorIndex(
            model=SynonymEmbedder.model,
            dim=len(SynonymEmbedder.GROUPS),
            vectors={chunk["id"]: tuple(self.embedder.embed([chunk["text"]])[0]) for chunk in SYNTHETIC},
        )
        self.index = SearchIndex(SYNTHETIC, AS_OF, vectors=self.vectors)
        self.pipeline = RerankPipeline(L3Reranker(as_of=AS_OF))
        self.events: list[tuple[str, dict]] = []

    def service(self, *, embedder=None, index=None) -> SearchService:
        return SearchService(
            index or self.index,
            self.pipeline,
            RetrievalSettings(top_k=3, candidate_k=10, vector=True),
            embedder=self.embedder if embedder is None else embedder,
            on_event=lambda name, fields: self.events.append((name, dict(fields))),
        )

    def test_vector_route_finds_synonym_without_lexical_overlap(self) -> None:
        query = "出站白名单怎么配"
        query_vector = self.embedder.embed([query])[0]

        # Precondition: the three lexical paths really cannot find this document (otherwise the test
        # proves nothing about the vector path)
        lexical = self.index.recall(query, limit=10, use_vector=False)
        self.assertNotIn("docs/network/egress.mdx", [candidate.path for candidate in lexical])

        with_vector = self.index.recall(query, limit=10, use_vector=True, query_vector=query_vector)
        self.assertEqual(with_vector[0].path, "docs/network/egress.mdx")

    def test_service_reports_vector_used(self) -> None:
        outcome, info = self.service().search_with_meta("出站白名单怎么配")
        self.assertEqual(info["state"], "used")
        self.assertIn("docs/network/egress.mdx", [item.candidate.path for item in outcome.results])
        self.assertIn("retrieval.vector", [name for name, _ in self.events])

    def test_dimension_mismatch_degrades_to_lexical(self) -> None:
        class WrongDim:
            model = SynonymEmbedder.model

            def embed(self, texts):
                return [[1.0, 0.0, 0.0, 0.0, 0.0] for _ in texts]  # 5 dims vs 3 in the index

        outcome, info = self.service(embedder=WrongDim()).search_with_meta("出站白名单怎么配")
        self.assertEqual(info["state"], "index_mismatch")
        self.assertIn("retrieval.vector_skipped", [name for name, _ in self.events])
        self.assertNotIn("docs/network/egress.mdx", [item.candidate.path for item in outcome.results])

    def test_model_mismatch_degrades_to_lexical(self) -> None:
        class OtherModel(SynonymEmbedder):
            model = "another-embed"

        outcome, info = self.service(embedder=OtherModel()).search_with_meta("出站白名单怎么配")
        self.assertEqual(info["state"], "index_mismatch")
        self.assertIn("index model", info["detail"])
        self.assertIn("another-embed", info["detail"])

    def test_missing_index_reports_no_index(self) -> None:
        index = SearchIndex(SYNTHETIC, AS_OF)  # no vectors
        _, info = self.service(index=index).search_with_meta("出站白名单怎么配")
        self.assertEqual(info["state"], "no_index")
        self.assertIn("retrieval.vector_skipped", [name for name, _ in self.events])

    def test_missing_client_reports_no_client(self) -> None:
        service = SearchService(
            self.index,
            self.pipeline,
            RetrievalSettings(top_k=3, candidate_k=10, vector=True),
            on_event=lambda name, fields: self.events.append((name, dict(fields))),
        )
        _, info = service.search_with_meta("出站白名单怎么配")
        self.assertEqual(info["state"], "no_client")

    def test_embedding_failure_is_visible_but_not_fatal(self) -> None:
        class Broken:
            model = SynonymEmbedder.model

            def __init__(self, gateway_url: str) -> None:
                self.client = EmbeddingClient(
                    EmbeddingConfig(model="stub", base_url=gateway_url, timeout_s=2.0, batch_size=4)
                )

            def embed(self, texts):
                return self.client.embed(texts)

        with FakeGateway() as gateway:
            gateway.embeddings_behaviors = "error"
            outcome, info = self.service(embedder=Broken(gateway.base_url)).search_with_meta("OOMKilled 怎么办")

        self.assertEqual(info["state"], "embed_error")
        self.assertIsInstance(outcome.results, list)
        self.assertIn("retrieval.vector_skipped", [name for name, _ in self.events])

    def test_vector_payload_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.json"
            self.vectors.save(path)
            loaded = VectorIndex.load(path)

        self.assertEqual(loaded.model, self.vectors.model)
        self.assertEqual(loaded.dim, self.vectors.dim)
        self.assertEqual(set(loaded.vectors), set(self.vectors.vectors))

    def test_search_rejects_bad_dimension_instead_of_scoring_noise(self) -> None:
        with self.assertRaises(VectorDimMismatch):
            self.vectors.search([1.0, 0.0], ["docs/network/egress.mdx#0"])


class VectorRecallRegressionTest(unittest.TestCase):
    """Identifier recall from the golden set must still hold with the vector path enabled."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.gateway = FakeGateway().start()
        cls.expectations = yaml.safe_load(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
        cls.ingest = ingest_all(IngestSettings())
        chunks = cls.ingest.to_json()["chunks"]
        # Generate vectors through a real HTTP fake gateway: this also verifies the seam between the
        # client, the on-disk structure and retrieval
        client = EmbeddingClient(
            EmbeddingConfig(
                model="hash-embed",
                base_url=cls.gateway.base_url,
                timeout_s=5.0,
                batch_size=64,
            )
        )
        cls.vectors = VectorIndex.build(client, chunks)
        cls.index = SearchIndex(chunks, cls.ingest.as_of, vectors=cls.vectors)
        cls.pipeline = RerankPipeline(L3Reranker(as_of=cls.ingest.as_of))
        cls.embedder = client

    @classmethod
    def tearDownClass(cls) -> None:
        cls.gateway.stop()

    def test_identifier_recall_expectations_hold_with_vector_route(self) -> None:
        service = SearchService(
            self.index,
            self.pipeline,
            RetrievalSettings(),
            embedder=self.embedder,
        )
        for case in self.expectations["retrieval"]["identifierRecall"]:
            with self.subTest(query=case["query"]):
                outcome, info = service.search_with_meta(case["query"], top_k=case["topK"])
                self.assertEqual(info["state"], "used")
                paths = [item.candidate.path for item in outcome.results]
                for expected in case["must_hit"]:
                    self.assertIn(expected, paths)

    def test_vector_route_keeps_current_version_ahead_of_deprecated(self) -> None:
        case = self.expectations["retrieval"]["deprecationRanking"][0]
        service = SearchService(self.index, self.pipeline, RetrievalSettings(), embedder=self.embedder)
        paths = [item.candidate.path for item in service.search(case["query"], top_k=12).results]
        current, deprecated = case["orderedBefore"]["current"], case["orderedBefore"]["deprecated"]
        self.assertIn(current, paths)
        if deprecated in paths:
            self.assertLess(paths.index(current), paths.index(deprecated))

    def test_vectors_cover_every_indexed_chunk(self) -> None:
        self.assertEqual(len(self.vectors), len(self.index))
        self.assertEqual(self.vectors.dim, self.gateway.embedding_dim)

    def test_vector_results_are_deterministic(self) -> None:
        service = SearchService(self.index, self.pipeline, RetrievalSettings(), embedder=self.embedder)
        first = [(i.candidate.path, round(i.score, 9)) for i in service.search("就绪探针", top_k=8).results]
        second = [(i.candidate.path, round(i.score, 9)) for i in service.search("就绪探针", top_k=8).results]
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
