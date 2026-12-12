"""How confident is this draft reply?

Support engineers do not need a probability. They need to know, at a glance, whether a draft is
safe to send as-is or whether it needs their own judgement - and, when the answer is "not safe",
which property of the evidence is responsible. That is what this module produces: a 0..1 score, a
level, and the per-factor breakdown that explains it.

Why a hand-written weighted score instead of asking the model to rate itself:

- **Calibration**: models are systematically over-confident about their own output, and a
  self-reported 0.9 carries no information about whether the citations actually support the text;
- **Auditability**: every factor here is computed from artefacts the system already has (citations,
  tier, rerank scores, deprecation flags). Two runs on the same input give the same number;
- **Testability**: the mapping from evidence to number is a pure function, so a regression is a
  failing test rather than a slow drift in prompt behaviour.

The score deliberately does **not** include the gates in ``triage._blockers``: gates are binary policy
(project allowlist, length, no-LLM) and a policy violation is not a matter of degree. Keeping them
apart is what lets ``auto_send`` require both.

What the weights encode:

| factor | weight | why |
|---|---|---|
| evidence | 0.30 | Distinct sources are the strongest signal that the answer is not a paraphrase of one lucky paragraph |
| directness | 0.20 | A refused or uncited answer is not an answer, whatever else is true |
| retrieval | 0.20 | L1/L2 actually re-read the candidates; L3 is a heuristic and should not reach "high" on its own |
| ranking | 0.15 | A clear margin at the top means the corpus had something unambiguous to say |
| freshness | 0.15 | Citing a deprecated document is the most common way a correct-sounding reply becomes wrong |
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..rerank.types import RankedCandidate
from ..answer import Answer

WEIGHTS: dict[str, float] = {
    "evidence": 0.30,
    "directness": 0.20,
    "retrieval": 0.20,
    "ranking": 0.15,
    "freshness": 0.15,
}

HIGH = 0.75
MEDIUM = 0.50

# A draft built without a model is a list of pointers, not a conclusion: whatever else is true it
# cannot be "send this to the customer" material.
_REFERENCE_ONLY_CAP = 0.35
# A refused answer is an explicit "I do not know"; it must never look merely uncertain
_REFUSED_CAP = 0.20

_TIER_VALUES = {"l1": 1.0, "l2": 0.85, "l3": 0.60}


@dataclass(frozen=True)
class Confidence:
    score: float
    level: str
    factors: dict[str, float] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "level": self.level,
            "factors": dict(self.factors),
            "notes": list(self.notes),
        }


def _evidence(citations: Sequence[Any]) -> tuple[float, str]:
    """Distinct, non-deprecated sources. Copies of one paragraph do not count twice."""
    paths = {citation.path for citation in citations if not getattr(citation, "deprecated", False)}
    count = len(paths)
    if count >= 3:
        return 1.0, ""
    if count == 2:
        return 0.7, ""
    if count == 1:
        return 0.4, "only one supporting source"
    return 0.0, "every cited source is deprecated"


def _directness(answer: Answer | None, has_answerer: bool) -> tuple[float, str]:
    if not has_answerer:
        return 0.0, "no model configured: drafts contain references only"
    if answer is None:
        return 0.0, "no answer was generated"
    if answer.refused:
        return 0.0, f"the system refused: {answer.reason or 'insufficient evidence'}"
    if answer.uncited:
        return 0.2, "the answer carries no citation"
    return 1.0, ""


def _retrieval(tier: str) -> tuple[float, str]:
    key = (tier or "").lower()
    if key in _TIER_VALUES:
        return _TIER_VALUES[key], ""
    return 0.5, f"unknown rerank tier {tier!r}"


def _ranking(ranked: Sequence[RankedCandidate]) -> tuple[float, str]:
    if not ranked:
        return 0.0, "nothing was retrieved"
    top = ranked[0]
    score = getattr(top, "score", None)
    if score is None:
        return 0.5, "the reranker returned no score"
    try:
        value = float(score)
    except (TypeError, ValueError):
        return 0.5, "the reranker score could not be read"
    return max(0.0, min(1.0, value)), ""


def _freshness(citations: Sequence[Any], ranked: Sequence[RankedCandidate]) -> tuple[float, str]:
    if ranked and getattr(ranked[0].candidate, "deprecated", False):
        return 0.25, "the top-ranked document is deprecated"
    flags = [bool(getattr(citation, "deprecated", False)) for citation in citations]
    if not flags:
        return 0.0, "no sources to judge"
    stale = sum(1 for flag in flags if flag)
    if stale == 0:
        return 1.0, ""
    if stale == len(flags):
        return 0.0, "all cited sources are deprecated"
    return 0.6, f"{stale} of {len(flags)} cited sources are deprecated"


def score_confidence(
    *,
    citations: Sequence[Any],
    ranked: Sequence[RankedCandidate],
    answer: Answer | None,
    has_answerer: bool,
    tier: str,
) -> Confidence:
    """Score a draft from the artefacts it was built from.

    Pure: no clock, no I/O, no model call. The caps are applied *after* the weighted sum so that a
    reference-only or refused draft cannot reach a useful number by accumulating minor factors.
    """
    factors: dict[str, float] = {}
    notes: list[str] = []

    for name, getter in (
        ("evidence", lambda: _evidence(citations)),
        ("directness", lambda: _directness(answer, has_answerer)),
        ("retrieval", lambda: _retrieval(tier)),
        ("ranking", lambda: _ranking(ranked)),
        ("freshness", lambda: _freshness(citations, ranked)),
    ):
        value, note = getter()
        factors[name] = round(value, 3)
        if note:
            notes.append(note)

    score = sum(WEIGHTS[name] * value for name, value in factors.items())

    if not has_answerer:
        score = min(score, _REFERENCE_ONLY_CAP)
    elif answer is not None and answer.refused:
        score = min(score, _REFUSED_CAP)

    score = round(score, 3)
    if score >= HIGH and not notes:
        level = "high"
    elif score >= MEDIUM:
        level = "medium"
        if not notes:
            notes.append("usable, but the evidence is thin")
    else:
        level = "low"

    return Confidence(score=score, level=level, factors=factors, notes=tuple(notes))


__all__ = ["Confidence", "HIGH", "MEDIUM", "WEIGHTS", "score_confidence"]
