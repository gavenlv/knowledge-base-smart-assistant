"""OpenAI 兼容的 HTTP 客户端（零第三方依赖）。

为什么用标准库而不是 httpx/requests：
1. 这个项目的依赖预算很紧（docs/03：能不加就不加），而这里只需要「发一个 JSON、收一个 JSON」；
2. 少一个依赖就少一条漏洞修复链路；
3. 需要连接池或异步时再换，届时只改 ``HttpTransport`` 一个类，调用方不动。

所有错误都被收敛成三种，调用方据此决定是否降级：
    LLMTimeout        超时 / 连接失败（可降级）
    LLMError          HTTP 非 2xx 或协议错误（可降级）
    LLMResponseError  响应结构或内容不合法（通常先重试一次再降级）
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
    """模型调用失败。``retryable`` 仅作提示，重试策略由上层决定。"""

    def __init__(self, message: str, *, status: int | None = None, excerpt: str = "", retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.excerpt = excerpt
        self.retryable = retryable


class LLMTimeout(LLMError):
    """超时或网络不可达。"""


class LLMResponseError(LLMError):
    """响应不合法：结构缺失、内容被截断、期望 JSON 但拿到了散文。"""


class HttpTransport:
    """最小 HTTP JSON 传输层。测试里可替换为假实现。"""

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
            except Exception:  # noqa: BLE001 - 读错误体失败不应掩盖原始错误
                excerpt = "<无法读取错误响应体>"
            raise LLMError(
                f"HTTP {exc.code} 调用 {url} 失败",
                status=exc.code,
                excerpt=excerpt,
                retryable=exc.code >= 500 or exc.code == 429,
            ) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            raise LLMTimeout(f"调用 {url} 超时或不可达（{timeout}s）：{exc}") from exc

        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"{url} 返回的不是 JSON：{raw[:_BODY_EXCERPT]}") from exc


def strip_code_fence(text: str) -> str:
    """去掉 ```json ... ``` 包裹。

    几乎每个模型在被要求「只输出 JSON」时都有一定概率加代码块，这是最高频的一类解析失败。
    在解析前统一剥离，比在提示词里反复强调有效。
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
    """把模型输出解析成 JSON 对象，失败抛 ``LLMResponseError``。"""
    candidate = strip_code_fence(text)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # 兜底：模型可能在 JSON 前后加解释，截取第一个 { 到最后一个 }
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            raise LLMResponseError(f"模型输出不是 JSON：{candidate[:200]!r}") from None
        try:
            parsed = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"模型输出不是 JSON：{candidate[:200]!r}") from exc

    if not isinstance(parsed, dict):
        raise LLMResponseError(f"期望 JSON 对象，得到 {type(parsed).__name__}")
    return parsed


class ChatClient:
    """OpenAI 兼容 chat 客户端。

    ``json_mode`` 会尝试 ``response_format={"type": "json_object"}``。DeepSeek 与 OpenAI 都支持；
    部分自建网关不支持并会返回 400，此时 ``CapabilityProbe`` 会把它标记为不可用并退回提示词约束。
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
        """返回模型输出的原始文本（不解析）。解析交给调用方，便于按场景定制容错。

        ``timeout_s`` 允许按场景收紧：重排走的是「宁可降级也不等」的路径，
        与生成环节的宽松超时不同，因此不能共用同一个值。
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
            raise LLMResponseError(f"响应缺少 choices：{str(data)[:200]}")

        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise LLMResponseError("choices[0] 不是对象")

        # 输出被 max_tokens 截断时，JSON 一定是残缺的。提前判定比让解析器报语法错更清晰。
        if choice.get("finish_reason") == "length":
            raise LLMResponseError("模型输出被 max_tokens 截断，无法解析；请提高 max_tokens 或减少候选数")

        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise LLMResponseError("choices[0].message 缺失")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("choices[0].message.content 为空")
        return content
