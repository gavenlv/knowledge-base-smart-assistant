"""Embedding client tests (docs/10 §2.1 / §2.3).

Covers four things that really do break:
- batching and order: the returned order must be restored by ``index``, otherwise vectors get
  attached to the wrong chunk;
- normalization: only unit vectors may be stored in the index, otherwise a dot product is not a cosine;
- dimension inconsistency: a configured known dimension, and one endpoint returning two different
  dimensions, must both raise instead of computing anyway;
- gateway failures: non-2xx, missing data, one entry short -- all must collapse into a degradable error.
"""

from __future__ import annotations

import sys
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fake_gateway import FakeGateway  # noqa: E402

from support_assistant.embeddings import (  # noqa: E402
    EmbeddingClient,
    EmbeddingConfig,
    LLMError,
    LLMResponseError,
    cosine,
    normalize,
)
from support_assistant.settings import Settings  # noqa: E402


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


class EmbeddingClientTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = FakeGateway().start()
        self.addCleanup(self.gateway.stop)

    def client(self, *, dim: int = 0, batch_size: int = 32) -> EmbeddingClient:
        return EmbeddingClient(
            EmbeddingConfig(
                model="bge-test",
                base_url=self.gateway.base_url,
                api_key="sk-test",
                timeout_s=5.0,
                batch_size=batch_size,
                dim=dim,
            )
        )

    def test_returns_one_unit_vector_per_text(self) -> None:
        vectors = self.client().embed(["允许清单", "OOMKilled", "deploy.yaml"])
        self.assertEqual(len(vectors), 3)
        for vector in vectors:
            self.assertEqual(len(vector), self.gateway.embedding_dim)
            self.assertAlmostEqual(dot(vector, vector), 1.0, places=6)

    def test_batching_preserves_order(self) -> None:
        texts = ["a1", "b2", "c3", "d4", "e5"]
        batched = self.client(batch_size=2).embed(texts)
        self.assertEqual(self.gateway.embeddings_calls, 3)  # 2 + 2 + 1

        self.gateway.embeddings_calls = 0
        single = self.client(batch_size=32).embed(texts)
        self.assertEqual(self.gateway.embeddings_calls, 1)

        for left, right in zip(batched, single):
            self.assertEqual([round(value, 9) for value in left], [round(value, 9) for value in right])

    def test_empty_input_makes_no_request(self) -> None:
        self.assertEqual(self.client().embed([]), [])
        self.assertEqual(self.gateway.embeddings_calls, 0)

    def test_dim_is_locked_after_first_call(self) -> None:
        client = self.client()
        self.assertEqual(client.dim, 0)
        client.embed(["x"])
        self.assertEqual(client.dim, self.gateway.embedding_dim)

    def test_configured_dim_mismatch_is_rejected(self) -> None:
        with self.assertRaises(LLMResponseError) as context:
            self.client(dim=8).embed(["x"])
        self.assertIn("dimensions do not match configuration", str(context.exception))

    def test_gateway_error_surfaces_as_llm_error(self) -> None:
        self.gateway.embeddings_behaviors = "error"
        with self.assertRaises(LLMError) as context:
            self.client().embed(["x"])
        self.assertEqual(context.exception.status, 500)

    def test_missing_entry_is_rejected(self) -> None:
        self.gateway.embeddings_behaviors = "partial"
        with self.assertRaises(LLMResponseError):
            self.client().embed(["x", "y"])

    def test_response_dimension_drift_is_rejected(self) -> None:
        client = self.client()
        client.embed(["first"])  # lock the dimension
        self.gateway.embeddings_behaviors = "dim"
        with self.assertRaises(LLMResponseError) as context:
            client.embed(["second"])
        self.assertIn("inconsistent vector dimensions", str(context.exception))

    def test_normalize_and_cosine(self) -> None:
        self.assertEqual(normalize([0.0, 0.0]), [0.0, 0.0])
        self.assertAlmostEqual(cosine([1.0, 0.0], [2.0, 0.0]), 1.0, places=9)
        self.assertAlmostEqual(cosine([1.0, 0.0], [0.0, 3.0]), 0.0, places=9)
        with self.assertRaises(ValueError):
            cosine([1.0], [1.0, 2.0])


class EmbeddingSettingsTest(unittest.TestCase):
    def test_config_sections_are_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.yaml"
            path.write_text(
                "\n".join(
                    [
                        "llm:",
                        "  base_url: http://127.0.0.1:9/v1",
                        "  model: chat-test",
                        "  api_key: sk-local",
                        "embed:",
                        "  enabled: true",
                        "  model: embed-test",
                        "  dim: 8",
                        "  batch_size: 4",
                        "store:",
                        "  kind: json",
                        "  root: data/tmp/store",
                        "api:",
                        "  port: 9099",
                        "retrieval:",
                        "  recall:",
                        "    vector: false",
                    ]
                ),
                encoding="utf-8",
            )
            # Hermetic: point SA_SECRETS at a file that does not exist, otherwise a developer's real
            # config/secrets.yaml overrides these values and the test asserts on their key
            missing = str(Path(directory) / "no-secrets.yaml")
            with mock.patch.dict(os.environ, {"SA_SECRETS": missing}):
                settings = Settings.load(path)

        self.assertTrue(settings.embed.active)
        self.assertEqual(settings.embed.model, "embed-test")
        self.assertEqual(settings.embed.dim, 8)
        self.assertEqual(settings.embed.batch_size, 4)
        # Without a separate embedding key the LLM key is reused, so one secret is maintained once
        self.assertEqual(settings.embed.resolved_api_key(), "sk-local")
        self.assertEqual(settings.embed.base_url, "http://127.0.0.1:9/v1")
        self.assertEqual(settings.store.kind, "json")
        self.assertTrue(settings.store.root.is_absolute())
        self.assertEqual(settings.api.port, 9099)
        self.assertFalse(settings.retrieval.vector)


if __name__ == "__main__":
    unittest.main()
