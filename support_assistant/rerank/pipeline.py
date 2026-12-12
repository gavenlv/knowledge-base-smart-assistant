"""重排流水线：按能力选档 + 降级（docs/10 §4.4 与 §6.1）。

两条必须遵守的规则：

1. **L1 失败直接到 L3，不经过 L2**。L1 已经超时的情况下再发一次更慢的 LLM 请求，
   只会让首 token 延迟出现不可预测的尖刺；
2. **降级对用户无感，但对系统可见**。每次降级都要通过 ``on_event`` 打点，
   否则「每天都跑在 L3 上」这种静默劣化没人会发现。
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
    """一次重排的结果与来源。``degraded_from`` 非空表示发生过降级。"""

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
        detail: dict[str, str] = {"capability": capability.best_tier() if capability else "未探测"}

        if self._l1 is not None and (capability is None or capability.rerank):
            try:
                results = self._l1.rerank(query, pool)
                self._emit("rerank.tier", {"tier": "L1", "count": len(results)})
                return RerankOutcome("L1", None, self._trim(results, top_k), detail)
            except RerankUnavailable as exc:
                degraded_from = "L1"
                detail["l1_error"] = str(exc)[:200]
                self._emit("rerank.degraded", {"from": "L1", "to": "L3", "reason": str(exc)[:200]})

        # L1 已经失败（超时/端点异常）时不再尝试 L2：L2 更慢，只会把首 token 延迟翻倍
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
    """给运维看的单行摘要。"""
    flag = lambda ok: "可用" if ok else "不可用"  # noqa: E731
    return (
        f"rerank={flag(capability.rerank)} chat_json={flag(capability.chat_json)} "
        f"→ 使用 {capability.best_tier()}"
    )
