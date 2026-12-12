"""Rerank layer.

Three tiers share a single interface (see docs/10 §4):
    L1 dedicated cross-encoder reranker  -- best when an endpoint exists
    L2 LLM listwise                      -- no rerank endpoint but chat is available
    L3 structured prior weighting        -- deterministic fallback when neither exists (pure computation)

Callers depend only on ``RerankPipeline.rerank(query, candidates)``; tier selection is decided
by capability probing, so business code should never contain branches like if tier == "L1".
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
