"""Vector index: ``chunk_id -> unit vector`` plus single-file persistence.

Deliberately separated from ``retrieval.py``:
- the retrieval module owns "how multiple rankings are fused" and needs no knowledge of where
  vectors come from;
- the vector index only owns "given a query vector, produce a similarity ranking" and references
  no retrieval structure.

Therefore the same ``VectorIndex`` can come either from the file written by
``scripts/build_vectors.py`` or from PostgreSQL (``store/pg_store.py`` rebuilds the same payload),
and the retrieval code stays untouched.

The storage format is JSON rather than binary: at this project's scale (155 chunks) the payload is
only a few hundred KB, and in exchange it can be diffed directly, read and written with the
standard library, and needs no numpy. Real scale should move to pgvector.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .embeddings import EmbeddingClient, normalize

PAYLOAD_VERSION = 1


class VectorDimMismatch(RuntimeError):
    """The query vector and the index dimensions do not match.

    This is not "no vectors" but "vectors exist and cannot be used". Callers must degrade
    explicitly and emit metrics; they must never compute with the wrong dimension -- that yields a
    syntactically valid ranking that is pure noise (docs/10 §2.3).
    """


def embed_text(chunk: Mapping[str, Any]) -> str:
    """Assemble the text sent for embedding.

    Kept consistent with the term scope of the keyword path (title + heading + body); otherwise
    "vectors can find it, keywords cannot" becomes a corpus difference between two conventions,
    which cannot be attributed during evaluation. Writing the title twice is intentional: section
    headings are usually the very words users search with, and repetition raises their weight.
    """
    title = str(chunk.get("doc_title") or "")
    heading = str(chunk.get("heading") or "")
    text = str(chunk.get("text") or "")
    prefix = " · ".join(part for part in (title, heading) if part)
    return f"{prefix}\n{text}".strip() if prefix else text.strip()


@dataclass(frozen=True)
class VectorIndex:
    """Read-only vector collection. ``vectors`` must be unit vectors (guaranteed by ``EmbeddingClient``)."""

    model: str
    dim: int
    vectors: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    built_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("a vector index must record the embedding model name")
        if self.dim <= 0:
            raise ValueError(f"vector index dimension must be positive, got {self.dim}")
        for chunk_id, vector in self.vectors.items():
            if len(vector) != self.dim:
                raise VectorDimMismatch(f"{chunk_id}: vector dimension {len(vector)} != index dimension {self.dim}")

    def __len__(self) -> int:
        return len(self.vectors)

    def has(self, chunk_id: str) -> bool:
        return chunk_id in self.vectors

    def get(self, chunk_id: str) -> tuple[float, ...] | None:
        return self.vectors.get(chunk_id)

    # ------------------------------------------------------------------ search

    def search(
        self,
        query_vector: Sequence[float],
        chunk_ids: Iterable[str] | None = None,
        *,
        limit: int = 40,
    ) -> list[tuple[str, float]]:
        """Return ``(chunk_id, score)`` in descending cosine similarity order.

        Vectors are already normalized, so cosine equals the dot product. Negative and zero scores
        are dropped outright: they are not "weakly related" but "opposite/unrelated", and feeding
        them into RRF would only bring noise into the fused result.
        """
        if len(query_vector) != self.dim:
            raise VectorDimMismatch(
                f"query vector dimension {len(query_vector)} != index dimension {self.dim} (model {self.model})"
            )
        if limit <= 0:
            return []

        unit_query = normalize(query_vector)
        scored: list[tuple[str, float]] = []
        for chunk_id in chunk_ids if chunk_ids is not None else self.vectors.keys():
            vector = self.vectors.get(chunk_id)
            if vector is None:
                continue
            score = sum(a * b for a, b in zip(unit_query, vector))
            if score > 0.0:
                scored.append((chunk_id, score))

        # Break ties by chunk_id: the same query must produce the same order, otherwise evaluation
        # cannot be reproduced
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:limit]

    # ------------------------------------------------------------------ serialization

    def to_payload(self) -> dict[str, Any]:
        return {
            "version": PAYLOAD_VERSION,
            "model": self.model,
            "dim": self.dim,
            "built_at": self.built_at.isoformat(timespec="seconds"),
            "count": len(self.vectors),
            "vectors": {chunk_id: [round(value, 6) for value in vector] for chunk_id, vector in self.vectors.items()},
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "VectorIndex":
        version = payload.get("version", PAYLOAD_VERSION)
        if version != PAYLOAD_VERSION:
            raise ValueError(f"unsupported vector index version: {version}")

        raw = payload.get("vectors")
        if not isinstance(raw, Mapping):
            raise ValueError("vector index is missing the vectors field")

        dim = int(payload.get("dim") or 0)
        vectors: dict[str, tuple[float, ...]] = {}
        for chunk_id, values in raw.items():
            if not isinstance(values, list) or not values:
                raise ValueError(f"{chunk_id}: vector must be a non-empty array")
            vector = tuple(float(value) for value in values)
            if dim == 0:
                dim = len(vector)
            vectors[str(chunk_id)] = vector

        if dim == 0:
            raise ValueError("vector index is empty and declares no dimension")
        built_at = payload.get("built_at")
        return cls(
            model=str(payload.get("model") or ""),
            dim=dim,
            vectors=vectors,
            built_at=datetime.fromisoformat(built_at) if isinstance(built_at, str) else datetime.now(timezone.utc),
        )

    @classmethod
    def load(cls, path: str | Path) -> "VectorIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_payload(payload)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_payload(), ensure_ascii=False), encoding="utf-8")
        return target

    # ------------------------------------------------------------------ build

    @classmethod
    def build(
        cls,
        client: EmbeddingClient,
        chunks: Sequence[Mapping[str, Any]],
        *,
        progress: Any = None,
    ) -> "VectorIndex":
        """Embed every chunk through the embedding endpoint.

        Failures are not swallowed: with half the chunks missing from the vector index,
        "some queries find nothing" is harder to diagnose than "the whole batch failed", so the
        caller decides whether to rerun or simply not enable vectors.
        """
        texts = [embed_text(chunk) for chunk in chunks]
        vectors = client.embed(texts)
        if len(vectors) != len(chunks):
            raise VectorDimMismatch(f"returned vector count {len(vectors)} != chunk count {len(chunks)}")

        dims = {len(vector) for vector in vectors}
        if len(dims) > 1:
            raise VectorDimMismatch(f"inconsistent dimensions within one batch of vectors: {sorted(dims)}")
        dim = dims.pop() if dims else client.dim
        if dim <= 0:
            raise VectorDimMismatch("there are no vectors to persist")

        mapping: dict[str, tuple[float, ...]] = {}
        for chunk, vector in zip(chunks, vectors):
            chunk_id = str(chunk.get("id") or "")
            if not chunk_id:
                raise ValueError("chunk is missing id, cannot build the vector mapping")
            mapping[chunk_id] = tuple(vector)
            if progress is not None:
                progress(chunk_id)

        return cls(model=client.model, dim=dim, vectors=mapping)


__all__ = ["VectorDimMismatch", "VectorIndex", "embed_text"]
