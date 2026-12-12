"""重排层。

三档实现共享同一接口（见 docs/10 §4）：
    L1 专用 cross-encoder reranker      —— 有端点时最优
    L2 LLM listwise                     —— 无 rerank 但有 chat
    L3 结构化先验加权                    —— 都没有时的确定性兜底（纯计算）

调用方只依赖 ``RerankPipeline.rerank(query, candidates)``，档位选择由能力探测决定，
业务代码里不应出现 if tier == "L1" 这样的分支。
"""

from .capability import Capability, CapabilityProbe
from .l1 import CrossEncoderConfig, CrossEncoderReranker
from .l2 import ListwiseConfig, ListwiseReranker
from .l3 import L3Config, L3Reranker, ScoredCandidate, Weights, extract_identifiers, has_legacy_intent
from .pipeline import RerankOutcome, RerankPipeline
from .types import Candidate, RankedCandidate, RerankUnavailable

__all__ = [
    "Candidate",
    "Capability",
    "CapabilityProbe",
    "CrossEncoderConfig",
    "CrossEncoderReranker",
    "L3Config",
    "L3Reranker",
    "ListwiseConfig",
    "ListwiseReranker",
    "RankedCandidate",
    "RerankOutcome",
    "RerankPipeline",
    "RerankUnavailable",
    "ScoredCandidate",
    "Weights",
    "extract_identifiers",
    "has_legacy_intent",
]
