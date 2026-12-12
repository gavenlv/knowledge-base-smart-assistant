"""Shared types for the rerank layer.

Kept in a separate module because ``Candidate`` is not private to L3: all three tiers
(L1 / L2 / L3) consume it and emit ``RankedCandidate``. Leaving these in l3.py would force
l1/l2 to import l3, which is the wrong dependency direction.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


class RerankUnavailable(RuntimeError):
    """One rerank tier is unavailable (missing endpoint, timeout, malformed output).

    This is not a business exception but a **degradation signal**: the caller (pipeline)
    uses it to switch to the next tier and never exposes it to users.
    """


@dataclass(frozen=True)
class Candidate:
    """A candidate chunk.

    ``rrf_rank`` comes from the fused rank of the three recall paths (1-based) and is the
    only "upstream conclusion" each rerank tier relies on; all other fields are metadata
    that can be validated independently.
    """

    chunk_id: str
    path: str
    title: str
    text: str
    rrf_rank: int
    updated: date | None = None
    fidelity: float = 1.0
    deprecated: bool = False
    version_label: str | None = None
    # Stable deep link (first hard rule of docs/04 §6.3). Empty means there is no clickable
    # address; the frontend then shows the location only instead of handing out a dead link.
    url: str = ""

    def __post_init__(self) -> None:
        if self.rrf_rank < 1:
            raise ValueError(f"{self.chunk_id}: rrf_rank must start at 1, got {self.rrf_rank}")
        if not 0.0 <= self.fidelity <= 1.0:
            raise ValueError(f"{self.chunk_id}: fidelity must be within [0,1], got {self.fidelity}")

    @property
    def haystack(self) -> str:
        """Scope for identifier matching: title + body. Error codes in the title are valid evidence too."""
        return f"{self.title}\n{self.text}"

    def label(self) -> str:
        """Single-line metadata for the prompt: the model needs version and deprecation state to rank correctly."""
        parts = [f"path={self.path}"]
        if self.version_label:
            parts.append(f"version={self.version_label}")
        if self.deprecated:
            parts.append("deprecated=yes")
        return " ".join(parts)


@dataclass(frozen=True)
class RankedCandidate:
    """Unified output of all three rerank tiers."""

    candidate: Candidate
    score: float
    tier: str
    breakdown: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.candidate.chunk_id,
            "path": self.candidate.path,
            "title": self.candidate.title,
            "score": round(self.score, 6),
            "tier": self.tier,
            "rrf_rank": self.candidate.rrf_rank,
            "url": self.candidate.url,
            "deprecated": self.candidate.deprecated,
            "version_label": self.candidate.version_label,
            "breakdown": {k: round(v, 6) for k, v in self.breakdown.items()},
        }
