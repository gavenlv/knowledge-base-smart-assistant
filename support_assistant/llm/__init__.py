"""Model access.

Only one capability is required: an **OpenAI-compatible /chat/completions**. DeepSeek, OpenAI,
and the Claude / Gemini models proxied by the company gateway all expose this shape, so switching
models only changes configuration, not code.

Deliberately not "one SDK per vendor": the more SDKs there are, the larger the surface for
upgrades and vulnerability fixes (see the dependency budget in docs/03).
"""

from .client import (
    ChatClient,
    HttpTransport,
    LLMError,
    LLMResponseError,
    LLMTimeout,
    parse_json_object,
    strip_code_fence,
)
from .config import ModelConfig, RerankEndpointConfig

__all__ = [
    "ChatClient",
    "HttpTransport",
    "LLMError",
    "LLMResponseError",
    "LLMTimeout",
    "ModelConfig",
    "RerankEndpointConfig",
    "parse_json_object",
    "strip_code_fence",
]
