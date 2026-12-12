"""向量索引：``chunk_id → 单位向量`` + 单文件持久化。

刻意与 ``retrieval.py`` 分开：
- 检索模块负责「多路排名如何融合」，不需要知道向量从哪来；
- 向量索引只负责「给定查询向量，给出相似度排名」，不引用任何检索结构。

因此同一份 ``VectorIndex`` 既能来自 ``scripts/build_vectors.py`` 的落盘文件，
也能来自 PostgreSQL（``store/pg_store.py`` 重建出同样的 payload），检索代码不用改。

存储格式是 JSON 而不是二进制：本项目规模（155 chunk）下体积只有几百 KB，
换来的是可以直接 diff、可以直接用标准库读写、不需要 numpy。真实规模应换 pgvector。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .embeddings import EmbeddingClient, normalize

PAYLOAD_VERSION = 1


class VectorDimMismatch(RuntimeError):
    """查询向量与索引维度不一致。

    这不是「没有向量」，而是「有向量但不能用」。调用方必须显式降级并打点，
    绝不能带着错维度硬算——那会得到语法合法但全是噪声的排名（docs/10 §2.3）。
    """


def embed_text(chunk: Mapping[str, Any]) -> str:
    """拼出送去嵌入的文本。

    与关键词路的取词范围保持一致（标题 + 小节 + 正文），否则「向量能检到、关键词检不到」
    会变成两种口径下的语料差异，评测时无法归因。标题重复写一次是有意的：小节标题
    往往就是用户提问用的词，重复能提高它的权重。
    """
    title = str(chunk.get("doc_title") or "")
    heading = str(chunk.get("heading") or "")
    text = str(chunk.get("text") or "")
    prefix = " · ".join(part for part in (title, heading) if part)
    return f"{prefix}\n{text}".strip() if prefix else text.strip()


@dataclass(frozen=True)
class VectorIndex:
    """只读向量集合。``vectors`` 必须是单位向量（由 ``EmbeddingClient`` 保证）。"""

    model: str
    dim: int
    vectors: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    built_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("向量索引必须记录 embedding 模型名")
        if self.dim <= 0:
            raise ValueError(f"向量索引维度必须为正，收到 {self.dim}")
        for chunk_id, vector in self.vectors.items():
            if len(vector) != self.dim:
                raise VectorDimMismatch(f"{chunk_id}: 向量维度 {len(vector)} != 索引维度 {self.dim}")

    def __len__(self) -> int:
        return len(self.vectors)

    def has(self, chunk_id: str) -> bool:
        return chunk_id in self.vectors

    def get(self, chunk_id: str) -> tuple[float, ...] | None:
        return self.vectors.get(chunk_id)

    # ------------------------------------------------------------------ 检索

    def search(
        self,
        query_vector: Sequence[float],
        chunk_ids: Iterable[str] | None = None,
        *,
        limit: int = 40,
    ) -> list[tuple[str, float]]:
        """按余弦相似度降序返回 ``(chunk_id, score)``。

        向量已归一化，因此余弦等于点积。负分与零分直接丢弃：它们不是「弱相关」，
        而是「方向相反/无关」，进入 RRF 只会把噪声带进融合结果。
        """
        if len(query_vector) != self.dim:
            raise VectorDimMismatch(
                f"查询向量维度 {len(query_vector)} != 索引维度 {self.dim}（模型 {self.model}）"
            )
        if limit <= 0:
            return []

        unit_query = normalize(query_vector)
        scored: list[tuple[str, float]] = []
        for chunk_id in chunk_ids if chunk_ids is not None else self.vectors.keys():
            vector = self.vectors.get(chunk_id)
            if vector is None:
                continue
            score = sum(a * b for a, b in zip(unit_query, vector))
            if score > 0.0:
                scored.append((chunk_id, score))

        # 并列按 chunk_id 打破：同一查询必须得到同一顺序，否则评测无法复现
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:limit]

    # ------------------------------------------------------------------ 序列化

    def to_payload(self) -> dict[str, Any]:
        return {
            "version": PAYLOAD_VERSION,
            "model": self.model,
            "dim": self.dim,
            "built_at": self.built_at.isoformat(timespec="seconds"),
            "count": len(self.vectors),
            "vectors": {chunk_id: [round(value, 6) for value in vector] for chunk_id, vector in self.vectors.items()},
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "VectorIndex":
        version = payload.get("version", PAYLOAD_VERSION)
        if version != PAYLOAD_VERSION:
            raise ValueError(f"不支持的向量索引版本：{version}")

        raw = payload.get("vectors")
        if not isinstance(raw, Mapping):
            raise ValueError("向量索引缺少 vectors 字段")

        dim = int(payload.get("dim") or 0)
        vectors: dict[str, tuple[float, ...]] = {}
        for chunk_id, values in raw.items():
            if not isinstance(values, list) or not values:
                raise ValueError(f"{chunk_id}: 向量必须是非空数组")
            vector = tuple(float(value) for value in values)
            if dim == 0:
                dim = len(vector)
            vectors[str(chunk_id)] = vector

        if dim == 0:
            raise ValueError("向量索引为空且未声明维度")
        built_at = payload.get("built_at")
        return cls(
            model=str(payload.get("model") or ""),
            dim=dim,
            vectors=vectors,
            built_at=datetime.fromisoformat(built_at) if isinstance(built_at, str) else datetime.now(timezone.utc),
        )

    @classmethod
    def load(cls, path: str | Path) -> "VectorIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_payload(payload)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_payload(), ensure_ascii=False), encoding="utf-8")
        return target

    # ------------------------------------------------------------------ 构建

    @classmethod
    def build(
        cls,
        client: EmbeddingClient,
        chunks: Sequence[Mapping[str, Any]],
        *,
        progress: Any = None,
    ) -> "VectorIndex":
        """对全部 chunk 调用嵌入端点。

        失败不吞：向量索引缺一半 chunk 时「部分查询检不到」比「整批失败」更难排查，
        因此由调用方决定是重跑还是直接不启用。
        """
        texts = [embed_text(chunk) for chunk in chunks]
        vectors = client.embed(texts)
        if len(vectors) != len(chunks):
            raise VectorDimMismatch(f"返回向量数 {len(vectors)} != chunk 数 {len(chunks)}")

        dims = {len(vector) for vector in vectors}
        if len(dims) > 1:
            raise VectorDimMismatch(f"同一批向量维度不一致：{sorted(dims)}")
        dim = dims.pop() if dims else client.dim
        if dim <= 0:
            raise VectorDimMismatch("没有可写入的向量")

        mapping: dict[str, tuple[float, ...]] = {}
        for chunk, vector in zip(chunks, vectors):
            chunk_id = str(chunk.get("id") or "")
            if not chunk_id:
                raise ValueError("chunk 缺少 id，无法建立向量映射")
            mapping[chunk_id] = tuple(vector)
            if progress is not None:
                progress(chunk_id)

        return cls(model=client.model, dim=dim, vectors=mapping)


__all__ = ["VectorDimMismatch", "VectorIndex", "embed_text"]
