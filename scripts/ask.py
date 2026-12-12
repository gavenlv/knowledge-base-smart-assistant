#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end question answering: retrieve -> rerank -> answer with citations.

Usage:
    python scripts/build_index.py                  # build the index first (no key needed)
    python scripts/ask.py "how do I troubleshoot ERR_DEPLOY_3308"
    python scripts/ask.py "is resources.cpu still usable" --search-only
    python scripts/ask.py "how do I configure the egress allowlist" --top 5 --show-breakdown

It still runs without an API key: it falls back to pure retrieval (L3) and only returns the matching
documents without generating an answer.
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
    parser = argparse.ArgumentParser(description="platform knowledge base question answering")
    parser.add_argument("question", help="question")
    parser.add_argument("--top", type=int, default=8, help="number of documents to return")
    parser.add_argument("--search-only", action="store_true", help="retrieve only, do not generate an answer")
    parser.add_argument("--show-breakdown", action="store_true", help="print the score breakdown of every hit")
    args = parser.parse_args()

    settings = Settings.load()
    index_path = settings.ingest.index_path
    if not index_path.exists():
        print(f"index not found: {index_path}\nrun this first: python scripts/build_index.py")
        return 2

    vectors = None
    if settings.embed.index_path.exists():
        vectors = VectorIndex.load(settings.embed.index_path)
    index = SearchIndex.load(index_path, vectors=vectors)
    pipeline = build_from_settings(settings, index.as_of)
    embedder = EmbeddingClient.from_settings(settings) if settings.embed.active else None
    service = SearchService(index, pipeline, settings.retrieval, embedder=embedder)

    outcome, vector_info = service.search_with_meta(args.question, top_k=args.top)
    tier_note = outcome.tier + (f" (degraded from {outcome.degraded_from})" if outcome.degraded_from else "")
    print(f"question: {args.question}")
    vector_note = vector_info["state"]
    if vector_info.get("detail"):
        vector_note += f" ({vector_info['detail']})"
    print(f"tier: {tier_note}   candidates: {len(index)} chunks   vectors: {vector_note}\n")

    for rank, item in enumerate(outcome.results, start=1):
        flag = " [deprecated]" if item.candidate.deprecated else ""
        print(f"{rank}. {item.candidate.path} · {item.candidate.title}{flag}  score={item.score:.3f}")
        if args.show_breakdown:
            parts = "  ".join(f"{k}={v:.3f}" for k, v in item.breakdown.items())
            print(f"     {parts}")

    if args.search_only:
        return 0

    if not settings.has_api_key:
        print("\nno API key configured, skipping answer generation.")
        print("fill in llm.api_key in config/settings.local.yaml, or set the LLM_API_KEY environment variable.")
        return 0

    answerer = Answerer(ChatClient(settings.llm.to_model_config()), settings.answer)
    try:
        answer = answerer.answer(args.question, outcome.results)
    except LLMError as exc:
        print(f"\nmodel call failed: {exc}")
        return 1

    print("\n" + "=" * 60)
    print(answer.text)
    if answer.invalid_citations:
        print(f"\n[warning] out-of-range citations removed: {answer.invalid_citations}")
    if answer.uncited and not answer.refused:
        print("\n[warning] the answer contains no citations, so its reliability is doubtful")
    if answer.citations:
        print("\ncitations:")
        for citation in answer.citations:
            flag = " [deprecated]" if citation.deprecated else ""
            print(f"  [{citation.number}] {citation.path} · {citation.title}{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
