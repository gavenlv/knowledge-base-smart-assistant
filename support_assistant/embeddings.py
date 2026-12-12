"""向量嵌入客户端（OpenAI 兼容 ``POST /embeddings``，零第三方依赖）。

Q3「网关是否提供 /embeddings」没有书面答案，因此这一层**不假设可用**：
它只负责「调用 + 校验 + 归一化」，是否启用由配置与能力探测决定；端点缺失、超时、
维度不一致时检索自动退回三路词法召回（docs/10 §3），调用方不需要写 if/else。

两条与生产正确性强相关的处理：

1. **永远 L2 归一化**。不同网关对「是否已归一化」的承诺不一致；归一化后余弦等价于点积，
   索引里存的就是可以直接做点积的单位向量，避免每次查询再算模长；
2. **维度必须显式校验**。维度不同的向量做点积在 Python 里不会报错（截断或补零都能跑），
   结果全是噪声但「看起来有结果」——这是 docs/10 §2.3 点名的最危险静默错误。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .llm.client import HttpTransport, LLMError, LLMResponseError

DEFAULT_BATCH_SIZE = 32


@dataclass(frozen=True)
class EmbeddingConfig:
    """一个 OpenAI 兼容 embeddings 端点的配置。"""

    model: str
    base_url: str
    api_key: str = ""
    timeout_s: float = 10.0
    batch_size: int = DEFAULT_BATCH_SIZE
    # 0 表示「不知道，按第一次响应推断」；已知时强制校验，不一致直接报错而不是硬算
    dim: int = 0

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("embedding model 不能为空")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(f"embedding base_url 必须是 http(s) 地址，收到 {self.base_url!r}")
        if self.timeout_s <= 0:
            raise ValueError("embedding timeout_s 必须为正")
        if self.batch_size < 1:
            raise ValueError("embedding batch_size 必须 >= 1")
        if self.dim < 0:
            raise ValueError("embedding dim 不能为负（0 表示自动推断）")

    @property
    def url(self) -> str:
        return self.base_url.rstrip("/") + "/embeddings"

    @property
    def auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers


def normalize(vector: Sequence[float]) -> list[float]:
    """L2 归一化。零向量原样返回（查询为空时会出现）。"""
    norm = math.sqrt(sum(float(value) * float(value) for value in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [float(value) / norm for value in vector]


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """余弦相似度。两侧都会先归一化，因此可以喂原始向量。"""
    if len(left) != len(right):
        raise ValueError(f"向量维度不一致：{len(left)} vs {len(right)}")
    unit_left, unit_right = normalize(left), normalize(right)
    return sum(a * b for a, b in zip(unit_left, unit_right))


class EmbeddingClient:
    """embeddings 客户端。

    ``dim`` 在第一次成功调用后确定（构造时给了非零值则以配置为准），供检索层做
    「索引维度 vs 查询维度」的一致性校验。批量由 ``batch_size`` 控制：单条文本过短时
    批量能显著降低往返开销，而批量过大又会让单次失败波及更多文本。
    """

    def __init__(self, config: EmbeddingConfig, transport: HttpTransport | None = None) -> None:
        self._config = config
        self._transport = transport or HttpTransport()
        self._dim = config.dim

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def dim(self) -> int:
        """已知维度；0 表示尚未探测。"""
        return self._dim

    def embed(self, texts: Sequence[str], *, timeout_s: float | None = None) -> list[list[float]]:
        """按输入顺序返回单位向量。空输入返回空列表，不发请求。"""
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._config.batch_size):
            batch = list(texts[start : start + self._config.batch_size])
            vectors.extend(self._embed_batch(batch, timeout_s))
        return vectors

    def _embed_batch(self, batch: Sequence[str], timeout_s: float | None) -> list[list[float]]:
        # OpenAI 兼容端点普遍拒绝空字符串；空查询由检索层提前拦截，这里只做兜底
        payload: dict[str, Any] = {
            "model": self._config.model,
            "input": [text if text.strip() else " " for text in batch],
            "encoding_format": "float",
        }
        data = self._transport.post_json(
            self._config.url,
            self._config.auth_headers,
            payload,
            self._config.timeout_s if timeout_s is None else timeout_s,
        )
        return self._parse(data, len(batch))

    def _parse(self, payload: Mapping[str, Any], expected: int) -> list[list[float]]:
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != expected:
            raise LLMResponseError(
                f"embeddings 响应 data 数量不符：期望 {expected}，"
                f"实际 {len(data) if isinstance(data, list) else type(data).__name__}"
            )

        ordered: list[list[float] | None] = [None] * expected
        for item in data:
            if not isinstance(item, Mapping):
                raise LLMResponseError("embeddings 响应 data 元素不是对象")
            index = item.get("index", -1)
            if not isinstance(index, int) or not 0 <= index < expected:
                raise LLMResponseError(f"embeddings 响应 index 非法：{index!r}")
            if ordered[index] is not None:
                raise LLMResponseError(f"embeddings 响应 index 重复：{index}")
            ordered[index] = self._parse_vector(item.get("embedding"), index)

        missing = [index for index, vector in enumerate(ordered) if vector is None]
        if missing:
            raise LLMResponseError(f"embeddings 响应缺少 index：{missing}")
        return [vector for vector in ordered if vector is not None]

    def _parse_vector(self, raw: Any, index: int) -> list[float]:
        if not isinstance(raw, list) or not raw:
            raise LLMResponseError(f"embeddings[{index}] 不是非空数组")
        try:
            values = [float(value) for value in raw]
        except (TypeError, ValueError) as exc:
            raise LLMResponseError(f"embeddings[{index}] 含非数值元素") from exc
        if not all(math.isfinite(value) for value in values):
            raise LLMResponseError(f"embeddings[{index}] 含 NaN/Inf")

        if self._config.dim and len(values) != self._config.dim:
            raise LLMResponseError(
                f"embeddings 维度与配置不符：期望 {self._config.dim}，实际 {len(values)}"
            )
        if self._dim and len(values) != self._dim:
            raise LLMResponseError(
                f"同一个端点的向量维度不一致：之前 {self._dim}，本次 {len(values)}"
            )
        self._dim = len(values)
        return normalize(values)

    @classmethod
    def from_settings(cls, settings: Any) -> "EmbeddingClient":
        """从 ``Settings`` 装配（避免调用方重复拼 EmbeddingConfig）。"""
        return cls(settings.embed.to_embed_config())


__all__ = [
    "EmbeddingClient",
    "EmbeddingConfig",
    "LLMError",
    "cosine",
    "normalize",
]
