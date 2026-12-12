"""模型接入。

只要求一种能力：**OpenAI 兼容的 /chat/completions**。DeepSeek、OpenAI、以及公司网关转发
的 Claude / Gemini 都提供这个形状，因此换模型只改配置，不改代码。

刻意不做「每家一个 SDK」：SDK 越多，升级与漏洞修复的面积越大（见 docs/03 的依赖预算）。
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
