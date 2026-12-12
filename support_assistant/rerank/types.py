"""重排层的公共类型。

放在单独模块的原因：``Candidate`` 不是 L3 的私有结构，L1 / L2 / L3 三档都吃它、都吐
``RankedCandidate``。放在 l3.py 里会迫使 l1/l2 反过来 import l3，形成错误的依赖方向。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


class RerankUnavailable(RuntimeError):
    """某一档重排不可用（端点缺失、超时、输出不合法）。

    这不是业务异常，而是**降级信号**：调用方（pipeline）据此切到下一档，不向用户暴露。
    """


@dataclass(frozen=True)
class Candidate:
    """一个候选 chunk。

    ``rrf_rank`` 来自三路召回融合后的名次（1 开始），是各档重排唯一的「上游结论」，
    其余字段都是可独立校验的元数据。
    """

    chunk_id: str
    path: str
    title: str
    text: str
    rrf_rank: int
    updated: date | None = None
    fidelity: float = 1.0
    deprecated: bool = False
    version_label: str | None = None
    # 稳定深链（docs/04 §6.3 第一条硬规则）。留空表示没有可点击地址，
    # 前端据此只展示定位信息而不是给一个会失效的链接。
    url: str = ""

    def __post_init__(self) -> None:
        if self.rrf_rank < 1:
            raise ValueError(f"{self.chunk_id}: rrf_rank 必须从 1 开始，收到 {self.rrf_rank}")
        if not 0.0 <= self.fidelity <= 1.0:
            raise ValueError(f"{self.chunk_id}: fidelity 必须在 [0,1]，收到 {self.fidelity}")

    @property
    def haystack(self) -> str:
        """标识符匹配的范围：标题 + 正文。标题里的错误码同样是有效证据。"""
        return f"{self.title}\n{self.text}"

    def label(self) -> str:
        """给提示词用的单行元数据：模型需要看到版本与废弃状态才能正确排序。"""
        parts = [f"path={self.path}"]
        if self.version_label:
            parts.append(f"version={self.version_label}")
        if self.deprecated:
            parts.append("deprecated=已废弃")
        return " ".join(parts)


@dataclass(frozen=True)
class RankedCandidate:
    """三档重排的统一输出。"""

    candidate: Candidate
    score: float
    tier: str
    breakdown: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.candidate.chunk_id,
            "path": self.candidate.path,
            "title": self.candidate.title,
            "score": round(self.score, 6),
            "tier": self.tier,
            "rrf_rank": self.candidate.rrf_rank,
            "url": self.candidate.url,
            "deprecated": self.candidate.deprecated,
            "version_label": self.candidate.version_label,
            "breakdown": {k: round(v, 6) for k, v in self.breakdown.items()},
        }
