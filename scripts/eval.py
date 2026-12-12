#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Golden-set evaluation: the baseline report docs/09 phase 0 asks for.

Usage:
    python scripts/build_index.py                     # required first, no key needed
    python scripts/eval.py                            # retrieval only, deterministic, no key
    python scripts/eval.py --top 3 --limit 10         # quick sample while iterating
    python scripts/eval.py --with-model               # adds citation/refusal/must_contain metrics
    python scripts/eval.py --json data/eval/report.json
    python scripts/eval.py --fail-under-hit 0.65      # CI gate, exit 1 when below

Why the split: the retrieval half needs no credentials and runs in seconds, so it can gate every commit; the
answer half costs a model call per item and re-reads the corpus through a live model, so it runs on demand.

Thresholds below are the ones docs/09 already committed to, not numbers invented here:
phase 0 exit needs hit >= 0.65 (below that, fix chunking/recall before adding features),
phase 1 target is hit >= 0.85 with citation coverage >= 0.95.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.answer import Answerer  # noqa: E402
from support_assistant.embeddings import EmbeddingClient  # noqa: E402
from support_assistant.evaluation import ItemOutcome, Scorecard, load_golden_set, score  # noqa: E402
from support_assistant.llm.client import ChatClient, LLMError  # noqa: E402
from support_assistant.rerank.factory import build_from_settings  # noqa: E402
from support_assistant.retrieval import SearchIndex, SearchService  # noqa: E402
from support_assistant.settings import Settings  # noqa: E402
from support_assistant.vector_index import VectorIndex  # noqa: E402

PHASE0_HIT = 0.65


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _print_retrieval(card: Scorecard) -> None:
    print(f"=== retrieval (top_k={card.top_k}) ===")
    print(f"items              {card.total} ({card.scored} scored, {card.refusal_cases} refusal cases not scored)")
    print(f"hit@{card.top_k}             {_fmt(card.hit_rate)}")
    print(f"recall@{card.top_k}          {_fmt(card.recall)}")
    print(f"MRR                {_fmt(card.mrr)}")
    print(f"deprecated top     {_fmt(card.deprecated_top_rate)}   (only when it beats the expected document)")


def _print_answer(card: Scorecard) -> None:
    print("\n=== answer (--with-model) ===")
    print(f"citation coverage  {_fmt(card.citation_coverage)}")
    print(f"refusal accuracy   {_fmt(card.refusal_accuracy)}")
    print(f"over-refusal       {_fmt(card.over_refusal_rate)}")
    print(f"must_contain       {_fmt(card.must_contain_rate)}")
    if card.errors:
        print(f"model errors       {card.errors}")


def _print_misses(card: Scorecard, limit: int = 10) -> None:
    if not card.misses:
        return
    print(f"\nmissed ({len(card.misses)}):")
    for miss in card.misses[:limit]:
        print(f"  {miss['id']}  {miss['question']}")
        print(f"      expected: {', '.join(miss['expected'])}")
        print(f"      got:      {', '.join(miss['got']) or '-'}")
    if len(card.misses) > limit:
        print(f"  ... {len(card.misses) - limit} more (see --json for the full list)")


def main() -> int:
    parser = argparse.ArgumentParser(description="evaluate the pipeline against the golden set")
    parser.add_argument("--golden", default=str(ROOT / "testdata" / "golden" / "golden-set.yaml"))
    parser.add_argument("--top", type=int, default=5, help="how many documents count as retrieved (default 5)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N items (0 = all)")
    parser.add_argument("--with-model", action="store_true", help="also run answer generation")
    parser.add_argument("--json", help="write the full report (scorecard + per-item results) to this path")
    parser.add_argument(
        "--fail-under-hit",
        type=float,
        default=0.0,
        help="exit 1 when hit@k is below this (docs/09 phase 0 uses 0.65)",
    )
    args = parser.parse_args()

    settings = Settings.load()
    index_path = settings.ingest.index_path
    if not index_path.exists():
        print(f"index not found: {index_path}\nrun this first: python scripts/build_index.py")
        return 2

    items = load_golden_set(args.golden)
    if args.limit > 0:
        items = items[: args.limit]

    vectors = VectorIndex.load(settings.embed.index_path) if settings.embed.index_path.exists() else None
    index = SearchIndex.load(index_path, vectors=vectors)
    pipeline = build_from_settings(settings, index.as_of)
    embedder = EmbeddingClient.from_settings(settings) if settings.embed.active else None
    service = SearchService(index, pipeline, settings.retrieval, embedder=embedder)

    answerer = None
    if args.with_model:
        if not settings.has_api_key:
            print("--with-model needs a model API key; fill llm.api_key or set LLM_API_KEY")
            return 3
        answerer = Answerer(ChatClient(settings.llm.to_model_config()), settings.answer)

    outcomes: list[ItemOutcome] = []
    for number, item in enumerate(items, start=1):
        outcome, _vector_info = service.search_with_meta(item.question, top_k=args.top)
        ranked = tuple(result.candidate.path for result in outcome.results)
        top_deprecated = bool(outcome.results and outcome.results[0].candidate.deprecated)

        refused: bool | None = None
        cited: bool | None = None
        answer_text = ""
        error = ""
        if answerer is not None:
            try:
                answer = answerer.answer(item.question, outcome.results)
            except LLMError as exc:
                error = str(exc)
                refused = None
            else:
                refused = answer.refused
                cited = bool(answer.citations) and not answer.uncited
                answer_text = answer.text

        outcomes.append(
            ItemOutcome(
                item=item,
                ranked_paths=ranked,
                top_deprecated=top_deprecated,
                refused=refused,
                cited=cited,
                answer_text=answer_text,
                error=error,
            )
        )
        if args.with_model:
            print(f"[{number}/{len(items)}] {item.id} {'error' if error else 'ok'}", file=sys.stderr)

    card = score(outcomes, top_k=args.top)
    _print_retrieval(card)
    if args.with_model:
        _print_answer(card)
    _print_misses(card)

    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "scorecard": card.to_dict(),
            "items": [outcome.to_dict() for outcome in outcomes],
        }
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nreport written to: {target}")

    if args.fail_under_hit > 0 and card.hit_rate is not None and card.hit_rate < args.fail_under_hit:
        print(f"\nFAIL: hit@{args.top} {_fmt(card.hit_rate)} < {args.fail_under_hit}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
