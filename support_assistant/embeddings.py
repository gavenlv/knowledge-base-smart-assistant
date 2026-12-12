"""Vector embedding client (OpenAI-compatible ``POST /embeddings``, zero third-party dependencies).

There is no written answer to Q3 "does the gateway provide /embeddings", so this layer
**assumes nothing about availability**: it only handles "call + validate + normalize", and whether
it is enabled is decided by configuration and capability probing; when the endpoint is missing,
times out, or returns inconsistent dimensions, retrieval automatically falls back to the three
lexical recall paths (docs/10 §3), and callers need no if/else.

Two things that matter a lot for production correctness:

1. **Always L2-normalize**. Gateways make inconsistent promises about "already normalized"; after
   normalization cosine equals the dot product, so the index stores unit vectors that can be used
   for a dot product directly, avoiding a norm computation on every query;
2. **Dimensions must be validated explicitly**. A dot product over vectors of different lengths
   does not raise in Python (truncating or zero-padding both run), and the result is all noise
   while still "looking like results" -- the most dangerous silent error named in docs/10 §2.3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .llm.client import HttpTransport, LLMError, LLMResponseError

DEFAULT_BATCH_SIZE = 32


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for one OpenAI-compatible embeddings endpoint."""

    model: str
    base_url: str
    api_key: str = ""
    timeout_s: float = 10.0
    batch_size: int = DEFAULT_BATCH_SIZE
    # 0 means "unknown, infer from the first response"; when known it is enforced, and a mismatch
    # is an error rather than a forced computation
    dim: int = 0

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("embedding model must not be empty")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(f"embedding base_url must be an http(s) address, got {self.base_url!r}")
        if self.timeout_s <= 0:
            raise ValueError("embedding timeout_s must be positive")
        if self.batch_size < 1:
            raise ValueError("embedding batch_size must be >= 1")
        if self.dim < 0:
            raise ValueError("embedding dim must not be negative (0 means auto-infer)")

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
    """L2 normalization. A zero vector is returned unchanged (happens when the query is empty)."""
    norm = math.sqrt(sum(float(value) * float(value) for value in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [float(value) / norm for value in vector]


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity. Both sides are normalized first, so raw vectors can be passed in."""
    if len(left) != len(right):
        raise ValueError(f"vector dimensions differ: {len(left)} vs {len(right)}")
    unit_left, unit_right = normalize(left), normalize(right)
    return sum(a * b for a, b in zip(unit_left, unit_right))


class EmbeddingClient:
    """embeddings client.

    ``dim`` is determined after the first successful call (a non-zero value given at construction
    wins), and is used by the retrieval layer to check "index dimensions vs query dimensions"
    consistency. Batching is controlled by ``batch_size``: batching significantly reduces
    round-trip overhead when individual texts are short, while an oversized batch lets one failure
    affect more texts.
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
        """Known dimension; 0 means not yet probed."""
        return self._dim

    def embed(self, texts: Sequence[str], *, timeout_s: float | None = None) -> list[list[float]]:
        """Return unit vectors in input order. An empty input returns an empty list without a request."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._config.batch_size):
            batch = list(texts[start : start + self._config.batch_size])
            vectors.extend(self._embed_batch(batch, timeout_s))
        return vectors

    def _embed_batch(self, batch: Sequence[str], timeout_s: float | None) -> list[list[float]]:
        # OpenAI-compatible endpoints generally reject empty strings; empty queries are intercepted
        # earlier by the retrieval layer, so this is only a last-resort guard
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
                f"embeddings response has wrong number of data entries: expected {expected}, "
                f"got {len(data) if isinstance(data, list) else type(data).__name__}"
            )

        ordered: list[list[float] | None] = [None] * expected
        for item in data:
            if not isinstance(item, Mapping):
                raise LLMResponseError("embeddings response data element is not an object")
            index = item.get("index", -1)
            if not isinstance(index, int) or not 0 <= index < expected:
                raise LLMResponseError(f"embeddings response has an invalid index: {index!r}")
            if ordered[index] is not None:
                raise LLMResponseError(f"embeddings response has a duplicate index: {index}")
            ordered[index] = self._parse_vector(item.get("embedding"), index)

        missing = [index for index, vector in enumerate(ordered) if vector is None]
        if missing:
            raise LLMResponseError(f"embeddings response is missing indexes: {missing}")
        return [vector for vector in ordered if vector is not None]

    def _parse_vector(self, raw: Any, index: int) -> list[float]:
        if not isinstance(raw, list) or not raw:
            raise LLMResponseError(f"embeddings[{index}] is not a non-empty array")
        try:
            values = [float(value) for value in raw]
        except (TypeError, ValueError) as exc:
            raise LLMResponseError(f"embeddings[{index}] contains non-numeric elements") from exc
        if not all(math.isfinite(value) for value in values):
            raise LLMResponseError(f"embeddings[{index}] contains NaN/Inf")

        if self._config.dim and len(values) != self._config.dim:
            raise LLMResponseError(
                f"embeddings dimensions do not match configuration: "
                f"expected {self._config.dim}, got {len(values)}"
            )
        if self._dim and len(values) != self._dim:
            raise LLMResponseError(
                f"the same endpoint returned inconsistent vector dimensions: "
                f"previously {self._dim}, this time {len(values)}"
            )
        self._dim = len(values)
        return normalize(values)

    @classmethod
    def from_settings(cls, settings: Any) -> "EmbeddingClient":
        """Assemble from ``Settings`` (so callers do not rebuild EmbeddingConfig repeatedly)."""
        return cls(settings.embed.to_embed_config())


__all__ = [
    "EmbeddingClient",
    "EmbeddingConfig",
    "LLMError",
    "cosine",
    "normalize",
]
