"""L2 重排：LLM listwise。

网关没有 rerank 端点时（大概率情况），用一次小模型调用做整体排序。
相对 L1 的代价是延迟与成本，相对 L3 的收益是能理解「语义近似但措辞不同」的问题。

三条实现约束来自 docs/10 §4.2：

1. **一次请求，不做 pair-wise**：30 个候选 pair-wise 是 435 次调用，延迟与成本都不可接受；
2. **候选必须携带版本与废弃标记**：否则模型会把 v1 的旧写法排在 v2.3 前面；
3. **输出不合法先重试一次，仍失败则降级**：不要在这里做复杂的启发式修复，排序结果错了比没有排序更危险。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from ..llm.client import ChatClient, LLMError, LLMResponseError, LLMTimeout, parse_json_object
from .types import Candidate, RankedCandidate, RerankUnavailable

SYSTEM_PROMPT = """你是企业知识库的检索结果排序器。
你的唯一任务：判断每条候选片段能否直接回答用户问题，并按「能回答的程度」从高到低排序。

规则：
1. 只输出 JSON，形如 {"order": [3, 1, 2]}。数字是候选编号，必须覆盖全部候选、不重复。
2. 不要输出解释、不要输出 Markdown、不要改写片段内容。
3. 标记 deprecated=已废弃 的候选，只有当问题明确在问旧版本时才排在前面，否则一律排在同类未废弃候选之后。
4. 错误码、配置字段名完全匹配的候选优先。
5. 若所有候选都不相关，按给定编号顺序原样输出。
"""

_ORDER_KEYS = ("order", "ranking", "indices", "result", "sorted", "results")


@dataclass(frozen=True)
class ListwiseConfig:
    """L2 的运行参数。

    ``timeout_s`` 默认 3 秒（docs/10 §4.2）。公网模型（如本地调试用的 DeepSeek）往返更慢，
    验证时用 ``L2_TIMEOUT_S`` 放宽——但生产上不应放宽，超时就该降级，否则首 token 延迟失控。
    """

    shortlist: int = 30
    # 160 字符 ≈ 30 候选 × 160 ≈ 4.8k 字符 ≈ 3k token，与 docs/10 §4.2 的输入预算对齐。
    # 再长会挤占上下文预算且显著增加延迟，而排序只需要「开头能否回答」这一判断。
    max_chars: int = 160
    max_tokens: int = 900
    timeout_s: float = 3.0
    retries: int = 1
    json_mode: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.shortlist <= 60:
            raise ValueError("shortlist 必须在 1..60：超过 60 条时单次调用的输入与出错概率都不可控")
        if self.max_chars < 80:
            raise ValueError("max_chars 过小：截断到 80 字符以下会丢掉错误码与字段名")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s 必须为正")
        if self.retries < 0:
            raise ValueError("retries 不得为负")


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
                # 超时重试只会让首 token 延迟翻倍，直接降级
                raise RerankUnavailable(f"listwise 超时：{exc}") from exc
            except LLMError as exc:
                last_error = exc
                if isinstance(exc, LLMResponseError) and attempt < attempts:
                    self._on_event("listwise_retry", {"attempt": attempt, "reason": str(exc)[:200]})
                    continue
                raise RerankUnavailable(f"listwise 不可用：{exc}") from exc

        raise RerankUnavailable(f"listwise 连续失败：{last_error}")

    # ------------------------------------------------------------------ 提示词

    def _build_prompt(self, query: str, pool: list[Candidate]) -> str:
        blocks: list[str] = [f"用户问题：{query}", "", f"候选片段（共 {len(pool)} 条）："]
        for index, candidate in enumerate(pool, start=1):
            snippet = " ".join(candidate.text.split())[: self._config.max_chars]
            blocks.append(f"[{index}] {candidate.label()}")
            if candidate.title:
                blocks.append(f"标题：{candidate.title}")
            blocks.append(snippet)
            blocks.append("")
        blocks.append('只输出 JSON：{"order": [...]}')
        return "\n".join(blocks)

    # ------------------------------------------------------------------ 解析

    def _parse_order(self, raw: str, pool_size: int) -> list[int]:
        data = parse_json_object(raw)
        order_raw = self._extract_order(data)
        if order_raw is None:
            raise LLMResponseError(f"JSON 中没有可识别的排序字段：{sorted(data)[:6]}")

        order: list[int] = []
        for item in order_raw:
            value = item.get("index") if isinstance(item, Mapping) else item
            try:
                number = int(value)  # 同时接受 3 / "3" / 3.0
            except (TypeError, ValueError):
                continue
            if 1 <= number <= pool_size and number not in order:
                order.append(number)

        if not order:
            raise LLMResponseError(f"排序结果为空或无合法编号：{order_raw[:10]}")

        # 模型偶尔少给几条。缺失项按 RRF 原序补在末尾，并打点——不要猜测它们的位置
        missing = [i for i in range(1, pool_size + 1) if i not in order]
        if missing:
            self._on_event("listwise_partial", {"missing": len(missing), "returned": len(order)})
            order.extend(missing)
        return order

    @staticmethod
    def _extract_order(data: Mapping[str, Any]) -> list[Any] | None:
        """兼容不同模型的输出形状：{"order":[1,2]} / {"ranking":[{"index":1}, ...]}。"""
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
            # 位置分：第 1 名 1.0，最后一名 1/n。只用于同一次结果内部可比。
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
