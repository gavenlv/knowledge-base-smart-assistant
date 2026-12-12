"""Retrieval (the offline version of docs/06 §3).

Four recall paths + RRF fusion: ``identifier`` / ``keyword`` / ``trigram`` / ``vector``.
The first three need no external service at all and are the foundation of the platform support
scenario (error codes, configuration fields); the fourth (vector) joins only when the embedding
endpoint is available and an index has been built, and when it is missing behavior is exactly the
same as with three paths.

The vector path is built as "an optional fourth ranking" rather than "a replacement for the first
three" for the reason in docs/10 §3: missing vectors is not a disaster, missing identifier recall
is. RRF only consumes ranks, so adding a path needs no change to the fusion formula.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .llm.client import LLMError
from .rerank.l3 import extract_identifiers, tokenize
from .rerank.pipeline import RerankOutcome, RerankPipeline
from .rerank.types import Candidate
from .settings import RetrievalSettings
from .vector_index import VectorDimMismatch, VectorIndex


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _trigrams(text: str) -> frozenset[str]:
    compact = "".join(text.split())
    if len(compact) < 3:
        return frozenset([compact]) if compact else frozenset()
    return frozenset(compact[i : i + 3] for i in range(len(compact) - 2))


# Trigram recall contributes noise on half of all queries: every trigram of a short query is too
# generic, and a long document always has a matching fragment. Halved rather than disabled, because
# it still works for fuzzy cases such as "a synonym with one character misspelled".
_TRIGRAM_WEIGHT = 0.5

# When the query contains an error code or configuration field, the identifier path's rank is
# nearly equal to factual correctness (docs/06 §3 rule 1); doubling lets it outrank documents that
# merely mention the field in passing, without outranking documents that genuinely match.
_IDENTIFIER_WEIGHT = 2.0

# The vector path handles "no lexical overlap but same meaning" questions (e.g. "outbound
# allowlist" vs "allow list" in the docs). It carries the same weight as the keyword path: it is
# more reliable than trigrams but must never outrank identifiers -- error codes are almost random
# in semantic space, and raising the vector weight directly erodes the most important guarantee,
# "paste the error code and hit".
_VECTOR_WEIGHT = 1.0


def _identifier_weight(query: str) -> float:
    return _IDENTIFIER_WEIGHT if extract_identifiers(query) else 1.0


@dataclass(frozen=True)
class RecallHit:
    index: int
    score: float


class SearchIndex:
    """In-memory index.

    The structure is deliberately simple: at the scale of 155 chunks, a linear scan is faster than
    any inverted structure and carries no state. Real scale (hundreds of thousands of chunks)
    should move to pgvector + GIN with an unchanged interface.
    """

    def __init__(
        self,
        chunks: Sequence[Mapping[str, Any]],
        as_of: date,
        vectors: VectorIndex | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self.as_of = as_of
        self._vectors = vectors
        self._ids = [str(chunk.get("id") or "") for chunk in self._chunks]
        self._positions = {chunk_id: index for index, chunk_id in enumerate(self._ids) if chunk_id}
        self._terms = [tokenize(f"{c.get('doc_title', '')} {c.get('heading', '')} {c.get('text', '')}") for c in self._chunks]
        self._trigrams = [_trigrams(f"{c.get('heading', '')}{c.get('text', '')}") for c in self._chunks]
        self._df: dict[str, int] = {}
        for terms in self._terms:
            for term in terms:
                self._df[term] = self._df.get(term, 0) + 1
        self._n = max(len(self._chunks), 1)

        # How many chunks each document has: the identifier path uses this to convert "mention
        # count" into "how much this document revolves around the field"
        self._doc_chunks: dict[str, int] = {}
        for chunk in self._chunks:
            doc = str(chunk.get("doc_path", ""))
            self._doc_chunks[doc] = self._doc_chunks.get(doc, 0) + 1

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(cls, path: Path, *, vectors: VectorIndex | None = None) -> "SearchIndex":
        import json

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload.get("chunks", []), date.fromisoformat(payload["as_of"]), vectors=vectors)

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Mapping[str, Any]]:
        return self._chunks

    @property
    def vectors(self) -> VectorIndex | None:
        return self._vectors

    @property
    def has_vectors(self) -> bool:
        return self._vectors is not None and len(self._vectors) > 0

    def attach_vectors(self, vectors: VectorIndex | None) -> None:
        """Replace the vectors (e.g. hot reload after the index is rebuilt).

        This is a whole replacement, never an incremental merge: once the chunk-to-vector mapping
        mixes two batches, dimensions or models may disagree, and that kind of error is silent at
        retrieval time (docs/10 §2.3).
        """
        self._vectors = vectors

    # ------------------------------------------------------------------ three-path recall

    def _identifier_ranking(self, query: str) -> list[RecallHit]:
        """Exact identifier match.

        Many documents "mention the same field name in passing" (each mentions it once on a runtime
        platform page, once in the error code master table), while the dedicated page that really
        covers the field may mention it only as many times. Sorted purely by hit ratio, those
        documents tie, and the rank is decided by index order (roughly path lexicographic order) --
        the dedicated page lands at position 8 with only passing mentions ahead of it.

        So ties are broken by "how many times this document mentions the identifier per chunk on
        average": a dedicated page repeats the field in definitions, examples, and troubleshooting,
        passing mentions do not. Cost/benefit: the score semantics are unchanged (still a hit
        ratio), but ties now carry business meaning.
        """
        wanted = extract_identifiers(query)
        if not wanted:
            return []

        lowered = [token.lower() for token in wanted]
        matched: list[tuple[int, float, str]] = []
        mentions: dict[str, int] = {}
        for index, chunk in enumerate(self._chunks):
            haystack = f"{chunk.get('doc_title', '')} {chunk.get('heading', '')} {chunk.get('text', '')}".lower()
            hits = sum(1 for token in lowered if token in haystack)
            if not hits:
                continue
            doc = str(chunk.get("doc_path", ""))
            mentions[doc] = mentions.get(doc, 0) + sum(haystack.count(token) for token in lowered)
            matched.append((index, hits / len(lowered), doc))

        centrality = {doc: count / max(self._doc_chunks.get(doc, 1), 1) for doc, count in mentions.items()}
        matched.sort(key=lambda item: (-item[1], -centrality[item[2]], item[0]))
        return [RecallHit(index, score) for index, score, _ in matched]

    def _keyword_ranking(self, query: str) -> list[RecallHit]:
        query_terms = tokenize(query)
        if not query_terms:
            return []
        hits: list[RecallHit] = []
        for index, terms in enumerate(self._terms):
            score = 0.0
            for term in query_terms & terms:
                idf = math.log(1 + self._n / (1 + self._df.get(term, 0)))
                score += idf
            if score > 0:
                hits.append(RecallHit(index, score))
        return sorted(hits, key=lambda h: (-h.score, h.index))

    def _trigram_ranking(self, query: str) -> list[RecallHit]:
        query_grams = _trigrams(query)
        if not query_grams:
            return []
        hits: list[RecallHit] = []
        for index, grams in enumerate(self._trigrams):
            if not grams:
                continue
            overlap = len(query_grams & grams)
            if overlap >= max(2, len(query_grams) // 3):
                hits.append(RecallHit(index, overlap / len(query_grams)))
        return sorted(hits, key=lambda h: (-h.score, h.index))

    def _vector_ranking(self, query_vector: Sequence[float], limit: int) -> list[RecallHit]:
        """Semantic recall.

        Only chunks that actually have a vector in the index are scored: newly added chunks that
        are not embedded yet are absent here and can still be recalled by the first three paths --
        far more sensible than refusing to serve because a vector is missing.
        """
        if self._vectors is None:
            return []
        try:
            scored = self._vectors.search(query_vector, self._ids, limit=limit)
        except VectorDimMismatch:
            # The path that calls recall directly does not degrade silently: a wrong dimension must
            # be visible to the caller. SearchService validates before calling and converts it into
            # a degradation with an event.
            raise
        hits: list[RecallHit] = []
        for chunk_id, score in scored:
            position = self._positions.get(chunk_id)
            if position is not None:
                hits.append(RecallHit(position, score))
        return hits

    # ------------------------------------------------------------------ fusion

    def recall(
        self,
        query: str,
        *,
        limit: int = 40,
        rrf_k: int = 60,
        use_identifier: bool = True,
        use_keyword: bool = True,
        use_trigram: bool = True,
        use_vector: bool = False,
        query_vector: Sequence[float] | None = None,
    ) -> list[Candidate]:
        """Four-path recall + weighted RRF.

        The weights are not the product of tuning; they follow docs/06 §3 rule 1 "deterministic
        before semantic": when an error code or configuration field appears in the query, the
        identifier path's rank is far more reliable than the other paths, so it is doubled;
        character trigrams produce a lot of weakly related noise on any corpus (especially for
        short queries), so they are halved; vectors and keywords carry equal weight.
        In all other cases weights are equal, preserving the intent of "fusion rather than picking
        one path".
        """
        weighted: list[tuple[float, list[RecallHit]]] = []
        if use_identifier:
            weighted.append((_identifier_weight(query), self._identifier_ranking(query)))
        if use_keyword:
            weighted.append((1.0, self._keyword_ranking(query)))
        if use_trigram:
            weighted.append((_TRIGRAM_WEIGHT, self._trigram_ranking(query)))
        if use_vector and query_vector is not None:
            weighted.append((_VECTOR_WEIGHT, self._vector_ranking(query_vector, limit)))

        fused: dict[int, float] = {}
        for weight, ranking in weighted:
            for position, hit in enumerate(ranking, start=1):
                fused[hit.index] = fused.get(hit.index, 0.0) + weight / (rrf_k + position)

        # Break ties by document path and chunk id so the same query yields the same output
        ordered = sorted(
            fused.items(),
            key=lambda item: (-item[1], self._chunks[item[0]].get("doc_path", ""), self._chunks[item[0]].get("id", "")),
        )[:limit]

        candidates: list[Candidate] = []
        for rank, (index, _) in enumerate(ordered, start=1):
            chunk = self._chunks[index]
            title = chunk.get("doc_title") or ""
            if chunk.get("heading"):
                title = f"{title} · {chunk['heading']}"
            candidates.append(
                Candidate(
                    chunk_id=str(chunk.get("id")),
                    path=str(chunk.get("doc_path")),
                    title=title,
                    text=str(chunk.get("text", "")),
                    rrf_rank=rank,
                    updated=_parse_date(chunk.get("updated")),
                    fidelity=float(chunk.get("fidelity", 1.0)),
                    deprecated=bool(chunk.get("deprecated")),
                    version_label=chunk.get("version_label"),
                    url=str(chunk.get("url") or ""),
                )
            )
        return candidates

    def stats(self) -> dict[str, Any]:
        vector: dict[str, Any] = {"indexed": False, "chunks": 0, "model": "", "dim": 0}
        if self._vectors is not None:
            vector = {
                "indexed": len(self._vectors) > 0,
                "chunks": len(self._vectors),
                "model": self._vectors.model,
                "dim": self._vectors.dim,
            }
        return {
            "chunks": len(self._chunks),
            "documents": len({c.get("doc_path") for c in self._chunks}),
            "as_of": self.as_of.isoformat(),
            "vocabulary": len(self._df),
            "vector": vector,
        }


class SearchService:
    """Combined retrieval + rerank entry point. Upper layers (API/CLI) need only this class.

    The vector path is handled here rather than inside ``SearchIndex`` because "query -> vector" is
    a network call and therefore service-layer responsibility; ``SearchIndex`` stays purely
    in-memory, repeatable, and I/O-free so evaluation remains reproducible.

    ``on_event`` is the single outlet for degradation visibility: when vectors are unavailable users
    still see normal results, but operators must be able to tell from the events that "every query
    today ran without semantic recall".
    """

    def __init__(
        self,
        index: SearchIndex,
        pipeline: RerankPipeline,
        settings: RetrievalSettings | None = None,
        *,
        embedder: Any | None = None,
        on_event: Callable[[str, Mapping[str, Any]], None] | None = None,
    ) -> None:
        self._index = index
        self._pipeline = pipeline
        self._settings = settings or RetrievalSettings()
        self._embedder = embedder
        self._on_event = on_event or (lambda name, fields: None)

    @property
    def index(self) -> SearchIndex:
        return self._index

    def search(self, query: str, top_k: int | None = None) -> RerankOutcome:
        outcome, _ = self.search_with_meta(query, top_k=top_k)
        return outcome

    def search_with_meta(self, query: str, top_k: int | None = None) -> tuple[RerankOutcome, dict[str, Any]]:
        """Return ``(rerank outcome, vector path state)``.

        The API needs the vector path state in the response stats (the frontend uses it to signal
        "semantic retrieval unavailable"), and that cannot be inferred after the fact -- only a
        request that was actually sent can tell "not configured" apart from "call failed".
        """
        settings = self._settings
        use_vector, query_vector, vector_info = self._prepare_vector(query)
        candidates = self._index.recall(
            query,
            limit=settings.candidate_k,
            rrf_k=settings.rrf_k,
            use_identifier=settings.identifier,
            use_keyword=settings.keyword,
            use_trigram=settings.trigram,
            use_vector=use_vector,
            query_vector=query_vector,
        )
        trimmed = [c for c in candidates if c is not None]
        outcome = self._pipeline.rerank(query, trimmed, top_k=top_k or settings.top_k)
        return outcome, vector_info

    # ------------------------------------------------------------------ vector path

    def _prepare_vector(self, query: str) -> tuple[bool, Sequence[float] | None, dict[str, Any]]:
        """Decide whether this retrieval should take the vector path.

        The five early returns correspond to five states users can perceive, all of which must be
        reported as metrics:
        - ``disabled``: turned off by configuration (the default when no embedding endpoint exists)
        - ``no_index``: ``scripts/build_vectors.py`` has not been run yet
        - ``no_client``: the index has vectors but the process has no client (configuration changed)
        - ``index_mismatch``: dimensions or model disagree; better unused than computing noise (docs/10 §2.3)
        - ``embed_error``: this call failed (timeout/auth/gateway 5xx); the next one will still retry
        """
        info: dict[str, Any] = {"state": "disabled", "model": "", "dim": 0, "detail": ""}

        def skip(state: str, detail: str, reason: str) -> tuple[bool, None, dict[str, Any]]:
            info.update(state=state, detail=detail)
            self._emit("retrieval.vector_skipped", {"reason": reason, "detail": detail[:200]})
            return False, None, info

        if not self._settings.vector:
            return skip("disabled", "disabled by configuration", "disabled")

        vectors = self._index.vectors
        if vectors is None or not self._index.has_vectors:
            return skip("no_index", "no vector index has been built", "no_index")

        info.update(model=vectors.model, dim=vectors.dim)

        if self._embedder is None:
            return skip("no_client", "no embedding endpoint configured", "no_client")

        embedder_model = str(getattr(self._embedder, "model", "") or "")
        if vectors.model and embedder_model and vectors.model != embedder_model:
            return skip(
                "index_mismatch",
                f"index model {vectors.model} != current model {embedder_model}",
                "index_mismatch",
            )

        try:
            embedded = self._embedder.embed([query])
        except LLMError as exc:
            return skip("embed_error", f"{type(exc).__name__}: {exc}", "embed_error")

        if not embedded:
            return skip("embed_error", "the embedding endpoint returned an empty result", "embed_error")
        vector = embedded[0]
        if len(vector) != vectors.dim:
            return skip(
                "index_mismatch",
                f"query dimension {len(vector)} != index dimension {vectors.dim}",
                "index_mismatch",
            )

        info["state"] = "used"
        self._emit("retrieval.vector", {"model": vectors.model, "dim": vectors.dim})
        return True, vector, info

    def _emit(self, name: str, fields: Mapping[str, Any]) -> None:
        self._on_event(name, fields)


def format_hits(outcome: RerankOutcome, limit: int = 5) -> Iterable[str]:
    for rank, item in enumerate(outcome.results[:limit], start=1):
        flag = " [deprecated]" if item.candidate.deprecated else ""
        yield f"{rank}. [{item.tier}] {item.candidate.path} · {item.candidate.title}{flag}  score={item.score:.3f}"
