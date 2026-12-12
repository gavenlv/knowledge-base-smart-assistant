"""OpenAI-compatible HTTP client (zero third-party dependencies).

Why the standard library instead of httpx/requests:
1. This project's dependency budget is tight (docs/03: if you can avoid adding one, avoid it),
   and all that is needed here is "send one JSON, receive one JSON";
2. One fewer dependency means one fewer vulnerability remediation path;
3. Switch when a connection pool or async is needed; only the ``HttpTransport`` class changes
   then, and callers stay untouched.

All errors are funneled into three types, so callers can decide whether to degrade:
    LLMTimeout        timeout / connection failure (can degrade)
    LLMError          non-2xx HTTP or protocol error (can degrade)
    LLMResponseError  invalid response structure or content (usually retry once, then degrade)
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from typing import Any, Mapping

from .config import ModelConfig

DEFAULT_TIMEOUT_S = 60.0
_BODY_EXCERPT = 400


class LLMError(RuntimeError):
    """Model call failed. ``retryable`` is only a hint; the retry policy belongs to the caller."""

    def __init__(self, message: str, *, status: int | None = None, excerpt: str = "", retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.excerpt = excerpt
        self.retryable = retryable


class LLMTimeout(LLMError):
    """Timeout or network unreachable."""


class LLMResponseError(LLMError):
    """Invalid response: missing structure, truncated content, or prose where JSON was expected."""


class HttpTransport:
    """Minimal HTTP JSON transport layer. Tests can substitute a fake implementation."""

    def post_json(
        self,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:  # 4xx / 5xx
            excerpt = ""
            try:
                excerpt = exc.read().decode("utf-8", "replace")[:_BODY_EXCERPT]
            except Exception:  # noqa: BLE001 - failing to read the error body must not mask the original error
                excerpt = "<unable to read error response body>"
            raise LLMError(
                f"HTTP {exc.code} call to {url} failed",
                status=exc.code,
                excerpt=excerpt,
                retryable=exc.code >= 500 or exc.code == 429,
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            raise LLMTimeout(f"call to {url} timed out or unreachable ({timeout}s): {exc}") from exc

        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"{url} did not return JSON: {raw[:_BODY_EXCERPT]}") from exc


def strip_code_fence(text: str) -> str:
    """Strip the ```json ... ``` wrapper.

    Almost every model has some probability of adding a code block when asked to "output JSON
    only", and that is the most frequent kind of parse failure. Stripping it uniformly before
    parsing is more effective than repeatedly insisting on it in the prompt.
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 2:
        return stripped
    lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse the model output into a JSON object; raise ``LLMResponseError`` on failure."""
    candidate = strip_code_fence(text)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # Fallback: the model may wrap the JSON in explanation, so cut from the first { to the last }
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            raise LLMResponseError(f"model output is not JSON: {candidate[:200]!r}") from None
        try:
            parsed = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"model output is not JSON: {candidate[:200]!r}") from exc

    if not isinstance(parsed, dict):
        raise LLMResponseError(f"expected a JSON object, got {type(parsed).__name__}")
    return parsed


class ChatClient:
    """OpenAI-compatible chat client.

    ``json_mode`` tries ``response_format={"type": "json_object"}``. DeepSeek and OpenAI both
    support it; some self-hosted gateways do not and return 400, in which case ``CapabilityProbe``
    marks it unavailable and falls back to prompt-level constraints.
    """

    def __init__(self, config: ModelConfig, transport: HttpTransport | None = None) -> None:
        self._config = config
        self._transport = transport or HttpTransport()

    @property
    def config(self) -> ModelConfig:
        return self._config

    def complete_json(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 600,
        temperature: float = 0.0,
        json_mode: bool | None = None,
        timeout_s: float | None = None,
    ) -> str:
        """Return the raw model output text (unparsed). Parsing is left to the caller so tolerance
        can be tailored per scenario.

        ``timeout_s`` may be tightened per scenario: reranking follows a "degrade rather than wait"
        path, unlike the more relaxed timeout of the generation step, so the two cannot share one
        value.
        """
        use_json_mode = self._config.json_mode if json_mode is None else json_mode
        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if use_json_mode:
            payload["response_format"] = {"type": "json_object"}

        data = self._transport.post_json(
            self._config.chat_url,
            self._config.auth_headers,
            payload,
            self._config.timeout_s if timeout_s is None else timeout_s,
        )
        return self._extract_content(data)

    @staticmethod
    def _extract_content(data: Mapping[str, Any]) -> str:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMResponseError(f"response is missing choices: {str(data)[:200]}")

        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise LLMResponseError("choices[0] is not an object")

        # When output is truncated by max_tokens the JSON is guaranteed to be incomplete. Detecting
        # that up front is clearer than letting the parser report a syntax error.
        if choice.get("finish_reason") == "length":
            raise LLMResponseError(
                "model output was truncated by max_tokens and cannot be parsed; "
                "raise max_tokens or reduce the candidate count"
            )

        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise LLMResponseError("choices[0].message is missing")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("choices[0].message.content is empty")
        return content
