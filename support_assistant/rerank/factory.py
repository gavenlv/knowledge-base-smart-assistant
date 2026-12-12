"""按环境变量装配重排流水线。

存在的意义只有一个：**换模型不改代码**。本地指向 DeepSeek，预发/生产指向网关，
差别只在几个环境变量（见 ``llm/config.py`` 的模块文档）。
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
    """按配置装配三档 + 能力探测。

    ``rerank.l1.url`` 为空时不实例化 L1，探测结论直接是「未配置端点」，链路走 L2；
    ``rerank.l2.enabled=false`` 时连 L2 也不装，链路直接是 L3（纯检索模式）。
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
    """从本地配置/环境变量装配（脚本与 CI 用）。"""
    return build_from_settings(Settings.load(), as_of, probe_ttl_s=probe_ttl_s)
