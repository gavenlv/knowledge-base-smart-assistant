"""L2 rerank: LLM listwise.

When the gateway has no rerank endpoint (the likely case), use a single small-model call to rank
the whole list. The cost compared with L1 is latency and money; the gain compared with L3 is the
ability to understand phrasing that is semantically close but worded differently.

Three implementation constraints come from docs/10 §4.2:

1. **One request, no pair-wise**: 30 candidates pair-wise means 435 calls, unacceptable in both
   latency and cost;
2. **Candidates must carry version and deprecation markers**: otherwise the model will rank the
   old v1 wording above v2.3;
3. **Invalid output gets one retry, then degrade**: do not attempt clever heuristic repair here;
   a wrong ordering is more dangerous than no ordering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from ..llm.client import ChatClient, LLMError, LLMResponseError, LLMTimeout, parse_json_object
from .types import Candidate, RankedCandidate, RerankUnavailable

SYSTEM_PROMPT = """You are the result ranker for an enterprise knowledge base.
Your only task: decide whether each candidate passage can directly answer the user's question,
and sort them from most answerable to least.

Rules:
1. Output JSON only, shaped like {"order": [3, 1, 2]}. The numbers are candidate indices; they must cover
   every candidate exactly once, with no duplicates.
2. Do not output explanations, do not output Markdown, do not rewrite passage content.
3. For candidates marked deprecated=yes, rank them ahead only when the question is explicitly about the old
   version; otherwise always rank them behind non-deprecated candidates of the same kind.
4. Candidates whose error codes or configuration field names match exactly come first.
5. If no candidate is relevant, output the given index order unchanged.
"""

_ORDER_KEYS = ("order", "ranking", "indices", "result", "sorted", "results")


@dataclass(frozen=True)
class ListwiseConfig:
    """L2 runtime parameters.

    ``timeout_s`` defaults to 3 seconds (docs/10 §4.2). Public models (such as DeepSeek used for
    local debugging) have slower round-trips, so verification widens it via ``L2_TIMEOUT_S`` -- but
    production must not widen it: on timeout we should degrade, otherwise first-token latency drifts.
    """

    shortlist: int = 30
    # 160 chars ≈ 30 candidates × 160 ≈ 4.8k chars ≈ 3k tokens, aligned with the input budget in docs/10 §4.2.
    # Longer would eat the context budget and noticeably add latency, while ranking only needs
    # the "can the opening answer it" judgement.
    max_chars: int = 160
    max_tokens: int = 900
    timeout_s: float = 3.0
    retries: int = 1
    json_mode: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.shortlist <= 60:
            raise ValueError("shortlist must be within 1..60: beyond 60 items both input size and error rate per call become uncontrollable")
        if self.max_chars < 80:
            raise ValueError("max_chars too small: truncating below 80 characters loses error codes and field names")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.retries < 0:
            raise ValueError("retries must not be negative")


class ListwiseReranker:
    def __init__(
        self,
        client: ChatClient,
        config: ListwiseConfig | None = None,
        on_event: Callable[[str, Mapping[str, Any]], None] | None = None,
    ) -> None:
        self._client = client
        self._config = config or ListwiseConfig()
        self._on_event = on_event or (lambda name, fields: None)

    def rerank(self, query: str, candidates: Iterable[Candidate]) -> list[RankedCandidate]:
        pool = sorted(candidates, key=lambda c: (c.rrf_rank, c.chunk_id))[: self._config.shortlist]
        if not pool:
            return []

        prompt = self._build_prompt(query, pool)
        attempts = self._config.retries + 1
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                raw = self._client.complete_json(
                    SYSTEM_PROMPT,
                    prompt,
                    max_tokens=self._config.max_tokens,
                    temperature=0.0,
                    json_mode=self._config.json_mode,
                    timeout_s=self._config.timeout_s,
                )
                order = self._parse_order(raw, len(pool))
                return self._to_ranked(pool, order)
            except LLMTimeout as exc:
                # Retrying on timeout only doubles the first-token latency; degrade immediately
                raise RerankUnavailable(f"listwise timed out: {exc}") from exc
            except LLMError as exc:
                last_error = exc
                if isinstance(exc, LLMResponseError) and attempt < attempts:
                    self._on_event("listwise_retry", {"attempt": attempt, "reason": str(exc)[:200]})
                    continue
                raise RerankUnavailable(f"listwise unavailable: {exc}") from exc

        raise RerankUnavailable(f"listwise failed repeatedly: {last_error}")

    # ------------------------------------------------------------------ Prompt

    def _build_prompt(self, query: str, pool: list[Candidate]) -> str:
        blocks: list[str] = [f"User question: {query}", "", f"Candidate passages ({len(pool)} in total):"]
        for index, candidate in enumerate(pool, start=1):
            snippet = " ".join(candidate.text.split())[: self._config.max_chars]
            blocks.append(f"[{index}] {candidate.label()}")
            if candidate.title:
                blocks.append(f"Title: {candidate.title}")
            blocks.append(snippet)
            blocks.append("")
        blocks.append('Output JSON only: {"order": [...]}')
        return "\n".join(blocks)

    # ------------------------------------------------------------------ Parsing

    def _parse_order(self, raw: str, pool_size: int) -> list[int]:
        data = parse_json_object(raw)
        order_raw = self._extract_order(data)
        if order_raw is None:
            raise LLMResponseError(f"no recognisable ordering field in JSON: {sorted(data)[:6]}")

        order: list[int] = []
        for item in order_raw:
            value = item.get("index") if isinstance(item, Mapping) else item
            try:
                number = int(value)  # accepts 3 / "3" / 3.0 alike
            except (TypeError, ValueError):
                continue
            if 1 <= number <= pool_size and number not in order:
                order.append(number)

        if not order:
            raise LLMResponseError(f"ordering is empty or has no valid indices: {order_raw[:10]}")

        # The model occasionally returns fewer items. Missing ones are appended at the end in
        # original RRF order, and the event is emitted -- do not guess their positions
        missing = [i for i in range(1, pool_size + 1) if i not in order]
        if missing:
            self._on_event("listwise_partial", {"missing": len(missing), "returned": len(order)})
            order.extend(missing)
        return order

    @staticmethod
    def _extract_order(data: Mapping[str, Any]) -> list[Any] | None:
        """Tolerate different model output shapes: {"order":[1,2]} / {"ranking":[{"index":1}, ...]}."""
        for key in _ORDER_KEYS:
            value = data.get(key)
            if isinstance(value, list) and value:
                return value
            if isinstance(value, Mapping):
                inner = value.get("order") or value.get("items")
                if isinstance(inner, list) and inner:
                    return inner
        return None

    @staticmethod
    def _to_ranked(pool: list[Candidate], order: list[int]) -> list[RankedCandidate]:
        total = len(pool)
        ranked: list[RankedCandidate] = []
        for position, number in enumerate(order, start=1):
            # Position score: 1.0 for first place, 1/n for last. Only comparable within one result set.
            score = (total - position + 1) / total
            ranked.append(
                RankedCandidate(
                    candidate=pool[number - 1],
                    score=score,
                    tier="L2",
                    breakdown={"listwise": score, "position": float(position)},
                )
            )
        return ranked
