"""L3 rerank: structured prior weighting when no model is available.

Corresponds to docs/10 §4.3. Three hard constraints:

1. **Pure computation**: no I/O, no model calls, no external state beyond the time value passed in.
   That makes it fully unit-testable and cheap enough to run in the request path at microsecond cost.
2. **Explainable**: every component score can be pulled out individually (``ScoredCandidate.breakdown``).
   When "why is this one ranked first" comes up in production, the answer must be available on the
   spot, otherwise it cannot be fixed.
3. **Deterministic**: identical input must give identical output. Ties are broken explicitly by
   ``(rrf_rank, chunk_id)``, never relying on dict ordering or sort stability.

Score composition (w6 is negative):

    score = w1·rrf_norm + w2·identifier_exact + w3·title_match
          + w4·freshness + w5·fidelity + w6·deprecated_penalty

Every component is in [0, 1], so the theoretical range of score is [-1.1, 2.5]; with the default
weights the observed range is roughly [-0.2, 2.5]. Scores are only used for ranking and metrics
**within a single query**; absolute values are not comparable across queries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Iterable, Sequence

from .types import Candidate, RankedCandidate

__all__ = [
    "Candidate",
    "L3Config",
    "L3Reranker",
    "ScoredCandidate",
    "Weights",
    "Breakdown",
    "extract_identifiers",
    "has_legacy_intent",
    "tokenize",
    "rrf_norm",
    "freshness_score",
    "identifier_score",
    "title_match_score",
]


# --------------------------------------------------------------------------- Extraction

# Error codes: ERR_<DOMAIN>_<4 digits>, structurally identical to the 10 error codes in the testdata corpus
_ERROR_CODE_RE = re.compile(r"ERR_[A-Z]+_\d{4}")

# Dotted fields: resources.requests.cpu, network.egress.allow and the like
_DOTTED_RE = re.compile(r"(?<![\w.])[a-z][A-Za-z0-9]*(?:\.[A-Za-z0-9]+)+(?![\w.])")

# Version strings like v2.3 / v1 are not configuration fields and must be excluded, or they add noise weight
_VERSION_LIKE_RE = re.compile(r"^v\d+(?:\.\d+)*$")

_ASCII_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_+.-]*")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def extract_identifiers(text: str) -> tuple[str, ...]:
    """Extract "deterministic evidence" from the query: error codes and dotted configuration fields.

    Whether these tokens hit is almost equivalent to whether the answer is factually correct, so they
    get their own weight; vector retrieval is insensitive to them (error codes are nearly random in
    semantic space), which is one more reason L3 has to exist.
    """
    found: list[str] = list(_ERROR_CODE_RE.findall(text))
    for token in _DOTTED_RE.findall(text):
        if _VERSION_LIKE_RE.match(token):
            continue
        found.append(token)

    unique: list[str] = []
    for token in found:
        if token not in unique:
            unique.append(token)
    return tuple(unique)


def _terms(text: str) -> frozenset[str]:
    """Lightweight tokenisation: ASCII words + CJK bigrams.

    Deliberately no tokenizer dependency: L3 is the degraded path, and adding a dependency to the
    degraded path adds one more component that can fail. CJK bigrams are already enough recall for
    compound nouns such as "readiness probe" or "egress allowlist".
    """
    lowered = text.lower()
    terms: set[str] = {t for t in _ASCII_WORD_RE.findall(lowered) if len(t) >= 2}
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            terms.add(run)
        else:
            terms.update(run[i : i + 2] for i in range(len(run) - 1))
    return frozenset(terms)


def tokenize(text: str) -> frozenset[str]:
    """Public tokenisation entry point (retrieval and title matching share the same splitting, so the two never disagree)."""
    return _terms(text)


# Chinese markers for "asking about the old version". Only phrases that explicitly point at an old
# version are accepted; generic words like "version" are not, or a huge number of questions beyond
# "difference between v2 and v1" would be misjudged as legacy intent.
_LEGACY_MARKERS: tuple[str, ...] = ("旧版", "老版本", "旧写法", "历史版本", "已废弃", "停止维护", "迁移前")
_LEGACY_VERSION_RE = re.compile(r"^v1(?:\.\d+)*$")


def has_legacy_intent(query: str) -> bool:
    """Whether the query explicitly asks about an old version.

    Why this exists: the deprecation penalty (``w6 = -1.1``) protects the default query that does
    not ask for the old version -- a user configuring an expired field is exactly the failure entry
    point of R11. Conversely, when a user explicitly asks "how do I write deploy.yaml for v1", the old
    document is the correct answer; still applying -1.1 would let a pile of current documents that
    merely mention the field outrank it, which amounts to deleting that knowledge. docs/10 §4.3.2
    records this trade-off.

    The check is deliberately conservative (rather miss than misfire): a miss only falls back to the
    default deprecation penalty, while a misfire would push deprecated documents to the front of
    questions like "how should this be configured now".
    """
    if any(marker in query for marker in _LEGACY_MARKERS):
        return True
    return any(_LEGACY_VERSION_RE.match(term) for term in _terms(query))


# --------------------------------------------------------------------------- Individual signals


def rrf_norm(rank: int, k: int = 60) -> float:
    """Normalise the fused rank into (0, 1].

    Standard RRF is 1/(k+rank); dividing by the maximum at rank=1, 1/(k+1), yields a relative score
    independent of candidate-set size. That makes L3 scores comparable across queries, which helps
    metrics and threshold alerts.
    """
    if rank < 1:
        raise ValueError(f"rank must start at 1, got {rank}")
    if k < 1:
        raise ValueError(f"rrf_k must be positive, got {k}")
    return (k + 1) / (k + rank)


def identifier_score(query_identifiers: Sequence[str], haystack: str) -> float:
    """Share of query identifiers exactly hit in the candidate text.

    Boundary matching rather than substring matching: ``resources.cpu`` must not match
    ``resources.cpus``, or this signal degrades into noise.
    """
    if not query_identifiers:
        return 0.0

    hits = 0
    for token in query_identifiers:
        pattern = r"(?<![\w.])" + re.escape(token) + r"(?![\w.])"
        if re.search(pattern, haystack, re.IGNORECASE):
            hits += 1
    return hits / len(query_identifiers)


def title_match_score(query_terms: frozenset[str], title: str) -> float:
    """Coverage of the query terms by the title.

    Title only, never body: semantic relevance in the body is the vector path's job; L3 adds the strong
    prior that "the heading is the conclusion" (section headings are the author's densest compression of
    the content).
    """
    if not query_terms:
        return 0.0
    title_terms = _terms(title)
    if not title_terms:
        return 0.0
    return len(query_terms & title_terms) / len(query_terms)


# (day limit, value), matched top-down; anything beyond the last bucket counts as STALE
_FRESHNESS_BUCKETS: tuple[tuple[int, float], ...] = ((90, 1.0), (180, 0.7), (365, 0.4))
_FRESHNESS_UNKNOWN = 0.3
_FRESHNESS_STALE = 0.15


def freshness_score(updated: date | None, as_of: date) -> float:
    """Bucketed decay by days between the document's updated date and now.

    ``as_of`` is the **index snapshot date**, not the query date. That is deliberate: using the query
    date would make the same corpus rank differently on different days, so evaluation becomes
    irreproducible and "why did the metric drop today when it was fine yesterday" becomes unanswerable.
    With the snapshot date, freshness is a static prior -- any query at any time over the same index
    yields the same result.

    Buckets rather than continuous decay: continuous decay turns crossing a bucket into a gradual
    change, while the crossing itself is what carries the signal (for example, a document going from
    half a year stale to over a year stale).
    """
    if updated is None:
        return _FRESHNESS_UNKNOWN

    age = (as_of - updated).days
    if age < 0:
        # A future date usually means the document's time field is wrong; treat it as newest rather than penalise it
        age = 0
    for limit, value in _FRESHNESS_BUCKETS:
        if age <= limit:
            return value
    return _FRESHNESS_STALE


# --------------------------------------------------------------------------- Data structures


@dataclass(frozen=True)
class Weights:
    """Six weights.

    The initial values come from docs/10 §4.3 and include an invariant **derived from the semantics**
    (not tuned):

        deprecated <= -(identifier + title)

    Meaning: a deprecated document must not outrank a current-version document even if it exactly hits
    the error code or field name and its title matches perfectly. Otherwise "old doc + identifier hit"
    would reliably rank ahead of new docs -- exactly the entry point of R11 (users shipping with an
    expired config). ``__post_init__`` enforces this invariant so calibration experiments cannot quietly
    move the safety boundary.
    """

    rrf: float = 1.0
    identifier: float = 0.8
    title: float = 0.3
    freshness: float = 0.2
    fidelity: float = 0.2
    deprecated: float = -1.1

    def __post_init__(self) -> None:
        if self.rrf <= 0:
            raise ValueError("rrf weight must be positive: it is the ranking baseline, without it the other signals lose their reference")
        for name in ("identifier", "title", "freshness", "fidelity"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} weight must not be negative")

        floor = -(self.identifier + self.title)
        if self.deprecated > floor:
            raise ValueError(
                f"deprecated weight must be <= {floor} (= -(identifier + title)), got {self.deprecated};"
                " otherwise a deprecated document that hits an identifier can outrank current-version documents"
            )


@dataclass(frozen=True)
class Breakdown:
    """The six raw (unweighted) component scores, used for explanations and metrics."""

    rrf_norm: float
    identifier_exact: float
    title_match: float
    freshness: float
    fidelity: float
    deprecated_penalty: float

    def weighted(self, weights: Weights) -> dict[str, float]:
        return {
            "rrf": weights.rrf * self.rrf_norm,
            "identifier": weights.identifier * self.identifier_exact,
            "title": weights.title * self.title_match,
            "freshness": weights.freshness * self.freshness,
            "fidelity": weights.fidelity * self.fidelity,
            "deprecated": weights.deprecated * self.deprecated_penalty,
        }

    def total(self, weights: Weights) -> float:
        return sum(self.weighted(weights).values())


@dataclass(frozen=True)
class ScoredCandidate:
    candidate: Candidate
    score: float
    breakdown: Breakdown
    weights: Weights = field(default_factory=Weights)

    def to_dict(self) -> dict[str, object]:
        """For logs and the debug endpoint: must fully reconstruct the basis of this ordering."""
        return {
            "chunk_id": self.candidate.chunk_id,
            "path": self.candidate.path,
            "title": self.candidate.title,
            "score": round(self.score, 6),
            "rrf_rank": self.candidate.rrf_rank,
            "deprecated": self.candidate.deprecated,
            "version_label": self.candidate.version_label,
            "breakdown": {k: round(v, 6) for k, v in self.breakdown.weighted(self.weights).items()},
        }

    def to_ranked(self) -> RankedCandidate:
        """Convert to the unified output structure shared by all three tiers, for the pipeline to mix and return."""
        return RankedCandidate(
            candidate=self.candidate,
            score=self.score,
            tier="L3",
            breakdown=self.breakdown.weighted(self.weights),
        )


@dataclass(frozen=True)
class L3Config:
    """L3 runtime parameters.

    40 candidates / return 12 is the matching adjustment described in docs/10 §4.3: without a model's
    judgement precision, trade a wider recall surface for hit rate, and pay for it out of the context
    budget (4.5k tokens). These two numbers and the weights must be changed together; changing one
    alone breaks the trade-off.
    """

    weights: Weights = field(default_factory=Weights)
    candidate_k: int = 40
    return_k: int = 12
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if self.candidate_k < 1:
            raise ValueError("candidate_k must be >= 1")
        if self.return_k < 1:
            raise ValueError("return_k must be >= 1")
        if self.return_k > self.candidate_k:
            # Allowed, but only reachable through an explicit configuration error; not silently
            # corrected, so the configuration problem is not masked
            raise ValueError("return_k must not exceed candidate_k")


# --------------------------------------------------------------------------- Reranker


class L3Reranker:
    """Structured prior weighted reranking.

    Usage::

        reranker = L3Reranker(as_of=index_snapshot_date)
        results = reranker.rank("how to debug ERR_DEPLOY_3308", candidates)
        results[0].to_dict()   # every contribution is directly visible in the event log

    ``as_of`` is the index snapshot date and **must be passed explicitly**; the system clock is never
    read. Freshness is therefore a static property of the index: the same index reranks identically at
    any time on any machine. If it were relaxed to ``date.today()``, evaluation and production would
    compute two different score sets, and "the metric was fine yesterday and collapsed today" would be
    impossible to diagnose.
    """

    def __init__(self, as_of: date, config: L3Config | None = None) -> None:
        self._config = config or L3Config()
        self._as_of = as_of

    @property
    def config(self) -> L3Config:
        return self._config

    @property
    def as_of(self) -> date:
        return self._as_of

    def rank(
        self,
        query: str,
        candidates: Iterable[Candidate],
        top_k: int | None = None,
    ) -> list[ScoredCandidate]:
        """Rerank the candidate pool and return the top ``top_k`` (default ``config.return_k``).

        Candidates are first truncated to ``candidate_k`` by ``rrf_rank`` and only then scored: documents
        beyond the pool do not take part even if they hit identifiers. That is deliberate -- otherwise L3
        would bypass the retrieval layer's candidate budget and blow up the context.
        """
        limit = self._config.return_k if top_k is None else top_k
        if limit < 1:
            raise ValueError("top_k must be >= 1")

        query_identifiers = extract_identifiers(query)
        query_terms = _terms(query)
        # Disable the deprecation penalty when the query asks about an old version: then the "old doc" is the answer
        penalise_deprecated = not has_legacy_intent(query)

        pool = sorted(candidates, key=lambda c: (c.rrf_rank, c.chunk_id))[: self._config.candidate_k]

        scored: list[ScoredCandidate] = []
        for candidate in pool:
            breakdown = Breakdown(
                rrf_norm=rrf_norm(candidate.rrf_rank, self._config.rrf_k),
                identifier_exact=identifier_score(query_identifiers, candidate.haystack),
                title_match=title_match_score(query_terms, candidate.title),
                freshness=freshness_score(candidate.updated, self._as_of),
                fidelity=candidate.fidelity,
                deprecated_penalty=1.0 if candidate.deprecated and penalise_deprecated else 0.0,
            )
            scored.append(
                ScoredCandidate(
                    candidate=candidate,
                    score=breakdown.total(self._config.weights),
                    breakdown=breakdown,
                    weights=self._config.weights,
                )
            )

        # Ties prefer the upstream rank, then chunk_id: independent of candidate order, so identical
        # input gives identical output
        scored.sort(key=lambda s: (-round(s.score, 9), s.candidate.rrf_rank, s.candidate.chunk_id))
        return scored[:limit]

    def explain(self, query: str, candidates: Iterable[Candidate], top_k: int | None = None) -> list[dict]:
        """Log-friendly version of ``rank``."""
        return [item.to_dict() for item in self.rank(query, candidates, top_k=top_k)]
