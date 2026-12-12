"""Rerank pipeline: tier selection by capability + degradation (docs/10 §4.4 and §6.1).

Two rules that must hold:

1. **L1 failure goes straight to L3, skipping L2**. Once L1 has timed out, firing another,
   slower LLM request would only add unpredictable spikes to first-token latency;
2. **Degradation is invisible to users but visible to the system**. Every degradation emits
   through ``on_event``; otherwise silent decay such as "we have been running on L3 every day"
   would go unnoticed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from .capability import Capability, CapabilityProbe
from .l1 import CrossEncoderReranker
from .l2 import ListwiseReranker
from .l3 import L3Reranker
from .types import Candidate, RankedCandidate, RerankUnavailable


@dataclass(frozen=True)
class RerankOutcome:
    """Result of one rerank plus its origin. A non-empty ``degraded_from`` means degradation occurred."""

    tier: str
    degraded_from: str | None
    results: list[RankedCandidate]
    detail: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "degraded_from": self.degraded_from,
            "detail": dict(self.detail),
            "results": [item.to_dict() for item in self.results],
        }


class RerankPipeline:
    def __init__(
        self,
        l3: L3Reranker,
        *,
        l2: ListwiseReranker | None = None,
        l1: CrossEncoderReranker | None = None,
        capability: CapabilityProbe | None = None,
        on_event: Callable[[str, Mapping[str, Any]], None] | None = None,
    ) -> None:
        self._l3 = l3
        self._l2 = l2
        self._l1 = l1
        self._capability = capability
        self._on_event = on_event or (lambda name, fields: None)

    def rerank(
        self,
        query: str,
        candidates: Iterable[Candidate],
        top_k: int | None = None,
    ) -> RerankOutcome:
        pool = list(candidates)
        if not pool:
            return RerankOutcome(tier="L3", degraded_from=None, results=[])

        capability = self._capability.get() if self._capability else None
        degraded_from: str | None = None
        detail: dict[str, str] = {"capability": capability.best_tier() if capability else "not probed"}

        if self._l1 is not None and (capability is None or capability.rerank):
            try:
                results = self._l1.rerank(query, pool)
                self._emit("rerank.tier", {"tier": "L1", "count": len(results)})
                return RerankOutcome("L1", None, self._trim(results, top_k), detail)
            except RerankUnavailable as exc:
                degraded_from = "L1"
                detail["l1_error"] = str(exc)[:200]
                self._emit("rerank.degraded", {"from": "L1", "to": "L3", "reason": str(exc)[:200]})

        # Do not try L2 once L1 has failed (timeout/endpoint error): L2 is slower and would
        # only double the first-token latency
        if degraded_from != "L1" and self._l2 is not None and (capability is None or capability.chat_json):
            try:
                results = self._l2.rerank(query, pool)
                self._emit("rerank.tier", {"tier": "L2", "count": len(results)})
                return RerankOutcome("L2", degraded_from, self._trim(results, top_k), detail)
            except RerankUnavailable as exc:
                detail["l2_error"] = str(exc)[:200]
                self._emit("rerank.degraded", {"from": "L2", "to": "L3", "reason": str(exc)[:200]})
                degraded_from = "L2"

        self._emit("rerank.tier", {"tier": "L3", "count": len(pool)})
        results = [item.to_ranked() for item in self._l3.rank(query, pool, top_k=top_k)]
        return RerankOutcome("L3", degraded_from, results, detail)

    @staticmethod
    def _trim(results: list[RankedCandidate], top_k: int | None) -> list[RankedCandidate]:
        return results if top_k is None else results[:top_k]

    def _emit(self, name: str, fields: Mapping[str, Any]) -> None:
        self._on_event(name, fields)


def describe(capability: Capability) -> str:
    """Single-line summary for operators."""
    flag = lambda ok: "available" if ok else "unavailable"  # noqa: E731
    return (
        f"rerank={flag(capability.rerank)} chat_json={flag(capability.chat_json)} "
        f"-> using {capability.best_tier()}"
    )
