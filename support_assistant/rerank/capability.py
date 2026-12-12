"""Model capability probing (docs/10 §2).

The answer to Q3 is "not sure", so the code must not assume "the gateway certainly has a rerank
endpoint". This layer answers three questions at runtime: is there a rerank endpoint, can chat
reliably produce JSON, and when does that conclusion expire.

A failed probe does not mean the capability is absent (gateway jitter or unready auth will fail
the probe), so the state is only "available / unavailable" plus a reason string, and the TTL lets
it heal by itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from ..llm.client import ChatClient, LLMError, parse_json_object
from .l1 import CrossEncoderReranker
from .types import Candidate, RerankUnavailable

_PROBE_SYSTEM = "You are a connectivity probe. Output JSON only, no explanation of any kind."
_PROBE_USER = 'Output only this JSON: {"ok": true}'
_PROBE_CANDIDATE = Candidate(
    chunk_id="probe",
    path="probe",
    title="probe",
    text="Probe text, used to confirm the rerank endpoint is available.",
    rrf_rank=1,
)


@dataclass(frozen=True)
class Capability:
    """Conclusion of one probe."""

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
    """Capability probe with TTL caching.

    ``clock`` is injectable so tests can verify TTL behaviour with fixed time instead of
    depending on real elapsed time.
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
            raise ValueError("ttl_s must be positive")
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
            detail["rerank"] = "no endpoint configured"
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
            results = self._rerank.rerank("probe", [_PROBE_CANDIDATE])
        except RerankUnavailable as exc:
            return False, str(exc)[:200]
        return bool(results), "ok"

    def _probe_chat_json(self) -> tuple[bool, str]:
        if self._chat is None:
            return False, "no chat endpoint configured"

        try:
            raw = self._chat.complete_json(
                _PROBE_SYSTEM,
                _PROBE_USER,
                max_tokens=32,
                timeout_s=self._probe_timeout_s,
                json_mode=True,
            )
            # Only verify "can we get a JSON object back". Whether it strictly honours ok=true is a
            # prompt-quality question and must not fail the probe here -- otherwise a model that
            # returns JSON perfectly well would be judged unusable.
            parse_json_object(raw)
            return True, "ok"
        except LLMError as exc:
            # A gateway rejecting response_format usually answers 400; retry with a prompt-only
            # constraint. If that yields JSON, the capability is usable, just with json_mode off (see detail)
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
            return False, f"json_mode unsupported and prompt-only attempt failed too: {type(exc).__name__}"
        return True, "ok (gateway does not support response_format, json_mode must be off)"
