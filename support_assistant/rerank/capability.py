"""模型能力探测（docs/10 §2）。

Q3 的答案是「不确定」，因此代码里不能出现「网关一定有 rerank」这种假设。
这一层在运行期回答三个问题：有没有 rerank 端点、chat 能不能稳定输出 JSON、结论何时过期。

探测失败不等于能力不存在（网关抖动、鉴权未就绪都会让探针失败），因此状态只有
「可用 / 不可用」两种结论 + 一个原因字符串，并靠 TTL 允许自愈。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from ..llm.client import ChatClient, LLMError, parse_json_object
from .l1 import CrossEncoderReranker
from .types import Candidate, RerankUnavailable

_PROBE_SYSTEM = "你是连通性探针。只输出 JSON，不要任何解释。"
_PROBE_USER = '只输出这个 JSON：{"ok": true}'
_PROBE_CANDIDATE = Candidate(
    chunk_id="probe",
    path="probe",
    title="探针",
    text="探针文本，用于确认 rerank 端点可用。",
    rrf_rank=1,
)


@dataclass(frozen=True)
class Capability:
    """一次探测的结论。"""

    rerank: bool
    chat_json: bool
    probed_at: datetime
    detail: Mapping[str, str] = field(default_factory=dict)

    def best_tier(self) -> str:
        if self.rerank:
            return "L1"
        if self.chat_json:
            return "L2"
        return "L3"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rerank": self.rerank,
            "chat_json": self.chat_json,
            "best_tier": self.best_tier(),
            "probed_at": self.probed_at.isoformat(timespec="seconds"),
            "detail": dict(self.detail),
        }


class CapabilityProbe:
    """带 TTL 缓存的能力探测。

    ``clock`` 可注入，测试里用固定时间验证 TTL 行为，避免依赖真实时间流逝。
    """

    def __init__(
        self,
        chat: ChatClient | None,
        rerank: CrossEncoderReranker | None = None,
        *,
        ttl_s: float = 86400.0,
        probe_timeout_s: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s 必须为正")
        self._chat = chat
        self._rerank = rerank
        self._ttl_s = ttl_s
        self._probe_timeout_s = probe_timeout_s
        self._clock = clock
        self._cached: Capability | None = None
        self._cached_at = 0.0

    def get(self, force: bool = False) -> Capability:
        if not force and self._cached is not None and (self._clock() - self._cached_at) < self._ttl_s:
            return self._cached

        detail: dict[str, str] = {}
        rerank_ok = False
        if self._rerank is None:
            detail["rerank"] = "未配置端点"
        else:
            rerank_ok, reason = self._probe_rerank()
            detail["rerank"] = reason

        chat_ok, reason = self._probe_chat_json()
        detail["chat_json"] = reason

        capability = Capability(
            rerank=rerank_ok,
            chat_json=chat_ok,
            probed_at=datetime.now(timezone.utc),
            detail=detail,
        )
        self._cached = capability
        self._cached_at = self._clock()
        return capability

    def _probe_rerank(self) -> tuple[bool, str]:
        assert self._rerank is not None
        try:
            results = self._rerank.rerank("探针", [_PROBE_CANDIDATE])
        except RerankUnavailable as exc:
            return False, str(exc)[:200]
        return bool(results), "ok"

    def _probe_chat_json(self) -> tuple[bool, str]:
        if self._chat is None:
            return False, "未配置 chat 端点"

        try:
            raw = self._chat.complete_json(
                _PROBE_SYSTEM,
                _PROBE_USER,
                max_tokens=32,
                timeout_s=self._probe_timeout_s,
                json_mode=True,
            )
            # 只验证「能不能拿到一个 JSON 对象」。是否严格遵从 ok=true 属于提示词质量问题，
            # 不该在这里判死——否则一个能正常返回 JSON 的模型会被误判为不可用。
            parse_json_object(raw)
            return True, "ok"
        except LLMError as exc:
            # 网关不支持 response_format 时通常返回 400；再试一次「纯提示词约束」，
            # 若那样能出 JSON，则能力可用，只是要关掉 json_mode（见 detail）
            if getattr(exc, "status", None) == 400:
                return self._probe_chat_json_plain()
            return False, f"{type(exc).__name__}: {str(exc)[:160]}"

    def _probe_chat_json_plain(self) -> tuple[bool, str]:
        assert self._chat is not None
        try:
            raw = self._chat.complete_json(
                _PROBE_SYSTEM,
                _PROBE_USER,
                max_tokens=32,
                timeout_s=self._probe_timeout_s,
                json_mode=False,
            )
            parse_json_object(raw)
        except LLMError as exc:
            return False, f"json_mode 不支持且纯提示词也失败：{type(exc).__name__}"
        return True, "ok（网关不支持 response_format，需关闭 json_mode）"
