#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端问答：检索 → 重排 → 带引用回答。

用法：
    python scripts/build_index.py                  # 先建索引（不需要 Key）
    python scripts/ask.py "ERR_DEPLOY_3308 怎么排查"
    python scripts/ask.py "resources.cpu 还能用吗" --search-only
    python scripts/ask.py "出站白名单怎么配" --top 5 --show-breakdown

没有配置 API Key 时仍可运行：会走纯检索（L3），只返回命中的文档，不生成回答。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.answer import Answerer  # noqa: E402
from support_assistant.embeddings import EmbeddingClient  # noqa: E402
from support_assistant.llm.client import ChatClient, LLMError  # noqa: E402
from support_assistant.rerank.factory import build_from_settings  # noqa: E402
from support_assistant.retrieval import SearchIndex, SearchService  # noqa: E402
from support_assistant.settings import Settings  # noqa: E402
from support_assistant.vector_index import VectorIndex  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="平台知识库问答")
    parser.add_argument("question", help="问题")
    parser.add_argument("--top", type=int, default=8, help="返回文档数")
    parser.add_argument("--search-only", action="store_true", help="只检索，不生成回答")
    parser.add_argument("--show-breakdown", action="store_true", help="打印每条的分数构成")
    args = parser.parse_args()

    settings = Settings.load()
    index_path = settings.ingest.index_path
    if not index_path.exists():
        print(f"索引不存在：{index_path}\n请先运行：python scripts/build_index.py")
        return 2

    vectors = None
    if settings.embed.index_path.exists():
        vectors = VectorIndex.load(settings.embed.index_path)
    index = SearchIndex.load(index_path, vectors=vectors)
    pipeline = build_from_settings(settings, index.as_of)
    embedder = EmbeddingClient.from_settings(settings) if settings.embed.active else None
    service = SearchService(index, pipeline, settings.retrieval, embedder=embedder)

    outcome, vector_info = service.search_with_meta(args.question, top_k=args.top)
    tier_note = outcome.tier + (f"（由 {outcome.degraded_from} 降级）" if outcome.degraded_from else "")
    print(f"问题：{args.question}")
    vector_note = vector_info["state"]
    if vector_info.get("detail"):
        vector_note += f"（{vector_info['detail']}）"
    print(f"档位：{tier_note}   候选：{len(index)} chunks   向量：{vector_note}\n")

    for rank, item in enumerate(outcome.results, start=1):
        flag = " [废弃]" if item.candidate.deprecated else ""
        print(f"{rank}. {item.candidate.path} · {item.candidate.title}{flag}  score={item.score:.3f}")
        if args.show_breakdown:
            parts = "  ".join(f"{k}={v:.3f}" for k, v in item.breakdown.items())
            print(f"     {parts}")

    if args.search_only:
        return 0

    if not settings.has_api_key:
        print("\n未配置 API Key，跳过回答生成。")
        print("在 config/settings.local.yaml 填 llm.api_key，或设置环境变量 LLM_API_KEY。")
        return 0

    answerer = Answerer(ChatClient(settings.llm.to_model_config()), settings.answer)
    try:
        answer = answerer.answer(args.question, outcome.results)
    except LLMError as exc:
        print(f"\n模型调用失败：{exc}")
        return 1

    print("\n" + "=" * 60)
    print(answer.text)
    if answer.invalid_citations:
        print(f"\n[警告] 剔除了越界引用：{answer.invalid_citations}")
    if answer.uncited and not answer.refused:
        print("\n[警告] 回答未包含任何引用，可信度存疑")
    if answer.citations:
        print("\n引用：")
        for citation in answer.citations:
            flag = " [废弃]" if citation.deprecated else ""
            print(f"  [{citation.number}] {citation.path} · {citation.title}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
