"""L1 rerank: a dedicated cross-encoder reranker.

It is the only implementation among the three tiers that genuinely scores relevance: query and
passage go through the model together, giving the best precision and lowest latency (docs/10 §4.1).
But it depends on the gateway exposing a rerank endpoint -- most likely it does not, so this tier
must be skippable by probing rather than assumed to exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from ..llm.client import HttpTransport, LLMError, LLMTimeout
from ..llm.config import RerankEndpointConfig
from .types import Candidate, RankedCandidate, RerankUnavailable

DEFAULT_MAX_CHARS = 1200


@dataclass(frozen=True)
class CrossEncoderConfig:
    """L1 runtime parameters. ``candidate_k`` differs from prompt-based reranking: a cross-encoder bills per pair, so more candidates cost more."""

    candidate_k: int = 30
    max_chars: int = DEFAULT_MAX_CHARS

    def __post_init__(self) -> None:
        if self.candidate_k < 1:
            raise ValueError("candidate_k must be >= 1")
        if self.max_chars < 50:
            raise ValueError("max_chars too small: truncating below 50 characters distorts relevance judgement")


class CrossEncoderReranker:
    """Calls the ``/rerank`` endpoint.

    A missing endpoint, a timeout, or an unexpected response shape all raise ``RerankUnavailable``
    -- that is a degradation signal, not an error. The caller switches to L2/L3 invisibly to users.
    """

    def __init__(
        self,
        config: RerankEndpointConfig,
        ranking: CrossEncoderConfig | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        self._config = config
        self._ranking = ranking or CrossEncoderConfig()
        self._transport = transport or HttpTransport()

    def rerank(self, query: str, candidates: Iterable[Candidate]) -> list[RankedCandidate]:
        pool = sorted(candidates, key=lambda c: (c.rrf_rank, c.chunk_id))[: self._ranking.candidate_k]
        if not pool:
            return []

        payload = {
            "model": self._config.model,
            "query": query,
            "documents": [c.text[: self._ranking.max_chars] for c in pool],
            "top_n": min(self._config.top_n, len(pool)),
        }

        try:
            data = self._transport.post_json(
                self._config.url,
                self._config.auth_headers,
                payload,
                self._config.timeout_s,
            )
        except LLMTimeout as exc:
            raise RerankUnavailable(f"rerank timed out ({self._config.timeout_s}s): {exc}") from exc
        except LLMError as exc:
            raise RerankUnavailable(f"rerank endpoint unavailable: {exc}") from exc

        scored = self._parse(data, len(pool))
        return self._to_ranked(pool, scored)

    def _parse(self, data: Mapping[str, Any], pool_size: int) -> list[tuple[int, float]]:
        """Parse the two common response shapes and normalise to "higher is more relevant" per the configured direction."""
        raw = data.get("results") or data.get("data")
        if not isinstance(raw, list) or not raw:
            raise RerankUnavailable(f"rerank response is missing results: {str(data)[:200]}")

        pairs: list[tuple[int, float]] = []
        for item in raw:
            index: Any = None
            score: Any = None
            if isinstance(item, Mapping):
                index = item.get("index", item.get("corpus_id"))
                score = item.get("relevance_score", item.get("score"))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                index, score = item[0], item[1]
            if not isinstance(index, int) or not isinstance(score, (int, float)):
                continue
            if not 0 <= index < pool_size:
                continue
            pairs.append((index, float(score)))

        if not pairs:
            raise RerankUnavailable("rerank response contains no usable (index, score) pairs")

        if self._config.score_direction == "lower":
            pairs = [(i, -s) for i, s in pairs]
        return pairs

    @staticmethod
    def _to_ranked(pool: list[Candidate], scored: list[tuple[int, float]]) -> list[RankedCandidate]:
        """Normalise to [0,1] and sort by score; candidates the endpoint did not return go last.

        Not returned is not the same as irrelevant: the endpoint may only return top_n. Dropping
        them would make L3's fallback result vanish into thin air, so they are kept but ranked last.
        """
        values = [s for _, s in scored]
        low, high = min(values), max(values)
        span = high - low

        ranked: list[RankedCandidate] = []
        seen: set[int] = set()
        for index, raw_score in sorted(scored, key=lambda p: p[1], reverse=True):
            if index in seen:
                continue
            seen.add(index)
            normalized = 1.0 if span == 0 else (raw_score - low) / span
            ranked.append(
                RankedCandidate(
                    candidate=pool[index],
                    score=normalized,
                    tier="L1",
                    breakdown={"rerank": normalized, "rerank_raw": raw_score},
                )
            )

        for index, candidate in enumerate(pool):
            if index in seen:
                continue
            ranked.append(
                RankedCandidate(candidate=candidate, score=0.0, tier="L1", breakdown={"rerank": 0.0, "unscored": 1.0})
            )
        return ranked
