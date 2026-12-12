"""模型与端点的配置。

全部来自环境变量，遵循一条规则：**换模型不改代码**。
本地用 DeepSeek，预发/生产换成网关地址与模型名即可。

    LLM_BASE_URL=https://api.deepseek.com/v1
    LLM_API_KEY=sk-...
    LLM_MODEL=deepseek-chat
    LLM_TIMEOUT_S=60
    LLM_JSON_MODE=1            # 模型是否支持 response_format=json_object

    RERANK_URL=...             # 可选；不存在时重排自动落到 L2/L3
    RERANK_MODEL=...
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping


def _env(prefix: str, name: str) -> str | None:
    value = os.environ.get(f"{prefix}_{name}")
    if value is None or value.strip() == "":
        return None
    return value.strip()


def _env_bool(prefix: str, name: str, default: bool) -> bool:
    raw = _env(prefix, name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ModelConfig:
    """一个 OpenAI 兼容 chat 端点的配置。"""

    model: str
    base_url: str
    api_key: str
    timeout_s: float = 60.0
    json_mode: bool = True
    extra_headers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model 不能为空")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(f"base_url 必须是 http(s) 地址，收到 {self.base_url!r}")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s 必须为正")

    @property
    def chat_url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    @property
    def auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)
        return headers

    @classmethod
    def from_env(cls, prefix: str = "LLM") -> ModelConfig:
        api_key = _env(prefix, "API_KEY") or os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                f"缺少 {prefix}_API_KEY（或 DEEPSEEK_API_KEY）。"
                "本地测试可执行：$env:LLM_API_KEY='sk-...' 后再运行脚本。"
            )
        base_url = _env(prefix, "BASE_URL") or "https://api.deepseek.com/v1"
        model = _env(prefix, "MODEL") or "deepseek-chat"
        timeout = float(_env(prefix, "TIMEOUT_S") or 60)
        return cls(
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout_s=timeout,
            json_mode=_env_bool(prefix, "JSON_MODE", True),
        )


@dataclass(frozen=True)
class RerankEndpointConfig:
    """专用 cross-encoder rerank 端点（可选，存在即启用 L1）。"""

    url: str
    model: str
    api_key: str = ""
    timeout_s: float = 1.5
    top_n: int = 12
    # 分数方向：多数实现越大越相关，少数返回距离。探测不确定时用 higher。
    score_direction: str = "higher"

    def __post_init__(self) -> None:
        if not self.url.startswith(("http://", "https://")):
            raise ValueError(f"rerank url 必须是 http(s) 地址，收到 {self.url!r}")
        if self.score_direction not in {"higher", "lower"}:
            raise ValueError("score_direction 只能是 higher / lower")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s 必须为正")

    @property
    def auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @classmethod
    def from_env(cls, prefix: str = "RERANK") -> RerankEndpointConfig | None:
        url = _env(prefix, "URL")
        if not url:
            return None
        return cls(
            url=url,
            model=_env(prefix, "MODEL") or "rerank",
            api_key=_env(prefix, "API_KEY") or "",
            timeout_s=float(_env(prefix, "TIMEOUT_S") or 1.5),
            top_n=int(_env(prefix, "TOP_N") or 12),
            score_direction=_env(prefix, "SCORE_DIRECTION") or "higher",
        )
