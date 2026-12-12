"""Offline evaluation: turn the golden set into numbers, not impressions.

``docs/09`` makes the baseline report the exit condition of phase 0, and it is the only way to tell whether a
change made retrieval better or just different. Two design rules shape this module:

1. **Retrieval metrics never need a model.** A scorecard that costs money per run does not get run on every
   commit. The answer metrics are computed only when an ``Answer``-shaped result is supplied, so the same code
   serves both the cheap CI gate and the occasional full evaluation.
2. **Only the golden set decides what "correct" means.** Every number here is derived from
   ``expected_docs`` / ``must_contain`` / ``must_refuse`` written down in ``testdata/golden/golden-set.yaml``;
   nothing is inferred from the system's own output. A metric that cannot be traced back to a label is a
   metric that will drift silently.

Refusal cases carry no ``expected_docs``, so they are excluded from hit/recall/MRR (an item with nothing
expected can never be "hit") and scored separately by refusal accuracy. Mixing the two would let a system that
refuses everything look good on one number and bad on another with no way to see which happened.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    intent: str = ""
    domain: str = ""
    expected_docs: tuple[str, ...] = ()
    must_contain: tuple[str, ...] = ()
    must_refuse: bool = False
    notes: str = ""

    @property
    def scorable(self) -> bool:
        """Whether retrieval metrics apply. Refusal cases have nothing expected to be found."""
        return bool(self.expected_docs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "intent": self.intent,
            "domain": self.domain,
            "expected_docs": list(self.expected_docs),
            "must_contain": list(self.must_contain),
            "must_refuse": self.must_refuse,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ItemOutcome:
    """What the pipeline produced for one item.

    ``refused`` / ``cited`` are ``None`` when the answer stage did not run, which is how the scorecard knows to
    leave the answer metrics empty instead of reporting a misleading zero.
    """

    item: GoldenItem
    ranked_paths: tuple[str, ...] = ()
    top_deprecated: bool = False
    refused: bool | None = None
    cited: bool | None = None
    answer_text: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.item.id,
            "question": self.item.question,
            "expected_docs": list(self.item.expected_docs),
            "ranked_paths": list(self.ranked_paths),
            "top_deprecated": self.top_deprecated,
            "refused": self.refused,
            "cited": self.cited,
            "error": self.error,
            # Truncated: the report exists to explain a number, and the first lines are what a reviewer reads
            # when a refusal or a miss needs explaining
            "answer_text": self.answer_text[:600],
            "first_hit_rank": first_hit_rank(self.item.expected_docs, self.ranked_paths),
        }


@dataclass(frozen=True)
class Scorecard:
    top_k: int
    total: int
    scored: int
    refusal_cases: int
    hit_rate: float | None = None
    recall: float | None = None
    mrr: float | None = None
    deprecated_top_rate: float | None = None
    citation_coverage: float | None = None
    refusal_accuracy: float | None = None
    over_refusal_rate: float | None = None
    must_contain_rate: float | None = None
    errors: int = 0
    misses: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "total": self.total,
            "scored": self.scored,
            "refusal_cases": self.refusal_cases,
            "hit_rate": self.hit_rate,
            "recall": self.recall,
            "mrr": self.mrr,
            "deprecated_top_rate": self.deprecated_top_rate,
            "citation_coverage": self.citation_coverage,
            "refusal_accuracy": self.refusal_accuracy,
            "over_refusal_rate": self.over_refusal_rate,
            "must_contain_rate": self.must_contain_rate,
            "errors": self.errors,
            "misses": list(self.misses),
        }


# ---------------------------------------------------------------------- loading


def load_golden_set(path: Path | str) -> tuple[GoldenItem, ...]:
    """Read ``golden-set.yaml`` and validate it.

    Validation is strict on purpose: a golden set with a typo in ``expected_docs`` would quietly deflate every
    metric, and the failure would look like a retrieval problem for weeks.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    raw_items = data.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"{path}: no items found")

    items: list[GoldenItem] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_items, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: item #{index} is not a mapping")
        item_id = str(raw.get("id") or "").strip()
        question = str(raw.get("question") or "").strip()
        if not item_id:
            raise ValueError(f"{path}: item #{index} has no id")
        if item_id in seen:
            raise ValueError(f"{path}: duplicate id {item_id!r}")
        if not question:
            raise ValueError(f"{path}: item {item_id} has no question")
        seen.add(item_id)

        expected = tuple(str(doc).strip() for doc in (raw.get("expected_docs") or ()) if str(doc).strip())
        must_refuse = bool(raw.get("must_refuse"))
        if not expected and not must_refuse:
            raise ValueError(
                f"{path}: item {item_id} has neither expected_docs nor must_refuse=true - "
                "it cannot be scored either way"
            )

        items.append(
            GoldenItem(
                id=item_id,
                question=question,
                intent=str(raw.get("intent") or ""),
                domain=str(raw.get("domain") or ""),
                expected_docs=expected,
                must_contain=tuple(str(text) for text in (raw.get("must_contain") or ()) if str(text)),
                must_refuse=must_refuse,
                notes=str(raw.get("notes") or ""),
            )
        )
    return tuple(items)


# ---------------------------------------------------------------------- metrics


def first_hit_rank(expected: Sequence[str], ranked_paths: Sequence[str]) -> int | None:
    """1-based rank of the first expected document in the ranking, or None."""
    wanted = set(expected)
    for rank, path in enumerate(ranked_paths, start=1):
        if path in wanted:
            return rank
    return None


def _mean(values: Iterable[float]) -> float | None:
    items = list(values)
    if not items:
        return None
    return round(sum(items) / len(items), 3)


def score(outcomes: Sequence[ItemOutcome], *, top_k: int) -> Scorecard:
    """Compute the scorecard.

    Retrieval metrics are computed over items that have ``expected_docs`` and were cut to ``top_k``; the answer
    metrics only over items whose answer stage actually ran.
    """
    scorable = [outcome for outcome in outcomes if outcome.item.scorable]
    refusal_cases = [outcome for outcome in outcomes if outcome.item.must_refuse]

    hits: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    deprecated_flags: list[float] = []
    misses: list[dict[str, Any]] = []

    for outcome in scorable:
        ranked = outcome.ranked_paths[:top_k]
        rank = first_hit_rank(outcome.item.expected_docs, ranked)
        hits.append(1.0 if rank is not None else 0.0)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        expected = set(outcome.item.expected_docs)
        recalls.append(len(expected & set(ranked)) / len(expected))
        # A legacy question legitimately expects the legacy page, so a deprecated top is only a defect when
        # the expected document was available and the stale one still outranked it
        unexpected_deprecated = outcome.top_deprecated and bool(ranked) and ranked[0] not in expected
        deprecated_flags.append(1.0 if unexpected_deprecated else 0.0)
        if rank is None:
            misses.append(
                {
                    "id": outcome.item.id,
                    "question": outcome.item.question,
                    "expected": list(outcome.item.expected_docs),
                    "got": list(ranked[:3]),
                }
            )

    answered = [outcome for outcome in outcomes if outcome.refused is not None]
    cited_values = [1.0 if outcome.cited else 0.0 for outcome in answered if not outcome.refused]
    refusal_values = [1.0 if outcome.refused else 0.0 for outcome in refusal_cases if outcome.refused is not None]
    over_refusals = [1.0 if outcome.refused else 0.0 for outcome in scorable if outcome.refused is not None]

    contain_scores: list[float] = []
    for outcome in answered:
        if outcome.refused or not outcome.item.must_contain:
            continue
        haystack = outcome.answer_text.lower()
        present = sum(1 for text in outcome.item.must_contain if text.lower() in haystack)
        contain_scores.append(present / len(outcome.item.must_contain))

    return Scorecard(
        top_k=top_k,
        total=len(outcomes),
        scored=len(scorable),
        refusal_cases=len(refusal_cases),
        hit_rate=_mean(hits),
        recall=_mean(recalls),
        mrr=_mean(reciprocal_ranks),
        deprecated_top_rate=_mean(deprecated_flags),
        citation_coverage=_mean(cited_values),
        refusal_accuracy=_mean(refusal_values),
        over_refusal_rate=_mean(over_refusals),
        must_contain_rate=_mean(contain_scores),
        errors=sum(1 for outcome in outcomes if outcome.error),
        misses=tuple(misses),
    )


__all__ = [
    "GoldenItem",
    "ItemOutcome",
    "Scorecard",
    "first_hit_rank",
    "load_golden_set",
    "score",
]
