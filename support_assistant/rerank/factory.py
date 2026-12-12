"""Assemble the rerank pipeline from environment variables.

It exists for exactly one reason: **swap models without touching code**. Locally it points at
DeepSeek, in staging/production it points at the gateway; the difference is a few environment
variables (see the module docs of ``llm/config.py``).
"""

from __future__ import annotations

from datetime import date

from ..llm.client import ChatClient
from ..settings import Settings
from .capability import CapabilityProbe
from .l1 import CrossEncoderReranker
from .l2 import ListwiseConfig, ListwiseReranker
from .l3 import L3Reranker
from .pipeline import RerankPipeline


def build_from_settings(settings: Settings, as_of: date, *, probe_ttl_s: float = 86400.0) -> RerankPipeline:
    """Assemble the three tiers plus the capability probe from configuration.

    When ``rerank.l1.url`` is empty, L1 is not instantiated and the probe concludes
    "no endpoint configured", so the chain uses L2; when ``rerank.l2.enabled=false``
    L2 is not installed either and the chain is L3 only (pure retrieval mode).
    """
    chat = ChatClient(settings.llm.to_model_config())

    endpoint = settings.rerank_l1.to_endpoint_config()
    l1 = CrossEncoderReranker(endpoint) if endpoint else None

    l2 = None
    if settings.rerank_l2.enabled:
        l2 = ListwiseReranker(
            chat,
            ListwiseConfig(
                timeout_s=settings.rerank_l2.timeout_s,
                shortlist=settings.rerank_l2.shortlist,
                max_chars=settings.rerank_l2.max_chars,
                retries=settings.rerank_l2.retries,
            ),
        )

    return RerankPipeline(
        L3Reranker(as_of=as_of),
        l2=l2,
        l1=l1,
        capability=CapabilityProbe(chat, l1, ttl_s=probe_ttl_s),
    )


def build_pipeline(as_of: date, *, probe_ttl_s: float = 86400.0) -> RerankPipeline:
    """Assemble from local configuration/environment variables (used by scripts and CI)."""
    return build_from_settings(Settings.load(), as_of, probe_ttl_s=probe_ttl_s)
