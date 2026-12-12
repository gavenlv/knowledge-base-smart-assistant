"""重排层。

三档实现共享同一接口（见 docs/10 §4）：
    L1 专用 cross-encoder reranker
    L2 LLM listwise
    L3 结构化先验加权（本包已实现，纯计算）

调用方只依赖 ``rank(query, candidates) -> list[ScoredCandidate]``，
档位选择由能力探测决定，业务代码不应出现 if-else 分支。
"""

from .l3 import (
    Candidate,
    L3Config,
    L3Reranker,
    ScoredCandidate,
    Weights,
    extract_identifiers,
)

__all__ = [
    "Candidate",
    "L3Config",
    "L3Reranker",
    "ScoredCandidate",
    "Weights",
    "extract_identifiers",
]
