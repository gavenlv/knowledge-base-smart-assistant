"""Draft confidence scoring.

The score decides whether a reviewer can send a draft as-is, so the tests pin the properties that
make it trustworthy rather than a single golden number:

- every factor must be visible and weighted (no hidden term);
- a draft built without a model, or a refused answer, can never score as "high" no matter how good
  the other factors look (the caps are applied after the weighted sum);
- deprecated evidence must reduce the score *and* say so, because "looks correct but cites the old
  version" is the failure mode this is meant to catch;
- the same input must always produce the same score.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.answer import Answer  # noqa: E402
from support_assistant.jira.confidence import HIGH, MEDIUM, WEIGHTS, score_confidence  # noqa: E402
from support_assistant.rerank.types import Candidate, RankedCandidate  # noqa: E402


class _Citation:
    def __init__(self, number: int, path: str, deprecated: bool = False) -> None:
        self.number = number
        self.chunk_id = f"chunk-{number}"
        self.path = path
        self.title = f"Title {number}"
        self.version_label = None
        self.deprecated = deprecated
        self.url = ""


def ranked(
    count: int = 3,
    *,
    score: float = 1.0,
    deprecated_first: bool = False,
) -> list[RankedCandidate]:
    items: list[RankedCandidate] = []
    for index in range(count):
        candidate = Candidate(
            chunk_id=f"c{index}",
            path=f"docs/{index}.mdx",
            title=f"Doc {index}",
            text="body",
            rrf_rank=index + 1,
            deprecated=deprecated_first and index == 0,
            url="",
        )
        items.append(
            RankedCandidate(
                candidate=candidate,
                score=max(0.0, score - index * 0.05),
                tier="l2",
                breakdown={},
            )
        )
    return items


def answered(citations: int = 3, *, uncited: bool = False, refused: bool = False) -> Answer:
    return Answer(
        text="Answer [1]." if not uncited else "Answer.",
        citations=tuple(_Citation(i, f"docs/{i}.mdx") for i in range(1, citations + 1)),
        refused=refused,
        reason="no usable material was retrieved" if refused else "",
        uncited=uncited,
        tier="l2",
    )


class ConfidenceTest(unittest.TestCase):
    def test_strong_evidence_scores_high(self) -> None:
        result = score_confidence(
            citations=answered().citations,
            ranked=ranked(),
            answer=answered(),
            has_answerer=True,
            tier="l2",
        )
        self.assertGreaterEqual(result.score, HIGH)
        self.assertEqual(result.level, "high")
        self.assertEqual(set(result.factors), set(WEIGHTS), "every weighted factor must be reported")
        self.assertEqual(result.notes, ())

    def test_score_stays_inside_range_and_is_deterministic(self) -> None:
        kwargs = dict(citations=answered(citations=2).citations, ranked=ranked(), answer=answered(2), has_answerer=True, tier="l3")
        first = score_confidence(**kwargs)
        second = score_confidence(**kwargs)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first.score, 0.0)
        self.assertLessEqual(first.score, 1.0)

    def test_no_model_cannot_reach_a_useful_score(self) -> None:
        result = score_confidence(
            citations=[_Citation(1, "docs/1.mdx"), _Citation(2, "docs/2.mdx"), _Citation(3, "docs/3.mdx")],
            ranked=ranked(),
            answer=None,
            has_answerer=False,
            tier="l1",
        )
        self.assertLessEqual(result.score, 0.35)
        self.assertEqual(result.level, "low")
        self.assertIn("references only", " ".join(result.notes))

    def test_refused_answer_is_capped_below_medium(self) -> None:
        result = score_confidence(
            citations=[],
            ranked=ranked(),
            answer=answered(citations=0, uncited=True, refused=True),
            has_answerer=True,
            tier="l1",
        )
        self.assertLess(result.score, MEDIUM)
        self.assertEqual(result.level, "low")
        self.assertIn("refused", " ".join(result.notes))

    def test_uncited_answer_loses_most_of_its_directness(self) -> None:
        cited = score_confidence(citations=answered().citations, ranked=ranked(), answer=answered(), has_answerer=True, tier="l2")
        uncited = score_confidence(
            citations=[], ranked=ranked(), answer=answered(uncited=True), has_answerer=True, tier="l2"
        )
        self.assertEqual(uncited.factors["directness"], 0.2)
        self.assertLess(uncited.score, cited.score)

    def test_deprecated_top_document_costs_freshness_and_explains_why(self) -> None:
        result = score_confidence(
            citations=answered().citations,
            ranked=ranked(deprecated_first=True),
            answer=answered(),
            has_answerer=True,
            tier="l2",
        )
        self.assertEqual(result.factors["freshness"], 0.25)
        self.assertIn("top-ranked document is deprecated", " ".join(result.notes))
        self.assertLess(result.score, 1.0)

    def test_only_deprecated_sources_do_not_count_as_evidence(self) -> None:
        stale = [_Citation(1, "docs/old.mdx", deprecated=True), _Citation(2, "docs/older.mdx", deprecated=True)]
        result = score_confidence(citations=stale, ranked=ranked(), answer=answered(citations=2), has_answerer=True, tier="l2")
        self.assertEqual(result.factors["evidence"], 0.0)
        self.assertEqual(result.factors["freshness"], 0.0)
        self.assertNotEqual(result.level, "high")

    def test_duplicate_paths_count_once(self) -> None:
        same = [_Citation(1, "docs/same.mdx"), _Citation(2, "docs/same.mdx"), _Citation(3, "docs/same.mdx")]
        result = score_confidence(citations=same, ranked=ranked(), answer=answered(), has_answerer=True, tier="l2")
        self.assertEqual(result.factors["evidence"], 0.4, "three chunks from one document are still one source")
        self.assertIn("only one supporting source", " ".join(result.notes))

    def test_single_source_is_medium_at_best(self) -> None:
        result = score_confidence(
            citations=answered(citations=1).citations,
            ranked=ranked(),
            answer=answered(citations=1),
            has_answerer=True,
            tier="l2",
        )
        self.assertEqual(result.factors["evidence"], 0.4)
        self.assertNotEqual(result.level, "high", "one source is a lead, not a conclusion")

    def test_no_results_scores_low(self) -> None:
        result = score_confidence(citations=[], ranked=[], answer=None, has_answerer=True, tier="")
        self.assertEqual(result.factors["ranking"], 0.0)
        self.assertEqual(result.level, "low")
        self.assertIn("nothing was retrieved", " ".join(result.notes))

    def test_unknown_tier_is_neutral_not_maximal(self) -> None:
        result = score_confidence(citations=[], ranked=[], answer=None, has_answerer=True, tier="")
        self.assertEqual(result.factors["retrieval"], 0.5)

    def test_weights_are_normalised(self) -> None:
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
