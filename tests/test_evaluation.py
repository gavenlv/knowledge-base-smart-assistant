"""Golden-set scoring.

The tests pin the arithmetic that decides whether the project is on track, so a "we improved retrieval" claim
can be checked: which items count, how ties and partial recall are treated, and what happens when the answer
stage did not run. They also pin the loader's strictness - a golden set with a typo must fail loudly, because
the alternative is months of quietly deflated metrics.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.evaluation import (  # noqa: E402
    GoldenItem,
    ItemOutcome,
    first_hit_rank,
    load_golden_set,
    score,
)

GOLDEN = ROOT / "testdata" / "golden" / "golden-set.yaml"


def item(item_id: str, expected: tuple[str, ...] = ("a.md",), must_contain: tuple[str, ...] = ()) -> GoldenItem:
    return GoldenItem(id=item_id, question=f"q-{item_id}", expected_docs=expected, must_contain=must_contain)


class LoaderTest(unittest.TestCase):
    def test_real_golden_set_loads_and_is_consistent(self) -> None:
        items = load_golden_set(GOLDEN)

        self.assertGreaterEqual(len(items), 40)
        self.assertEqual(len({one.id for one in items}), len(items), "ids must be unique")
        for one in items:
            if one.must_refuse:
                self.assertEqual(one.expected_docs, (), f"{one.id}: a refusal case must not expect documents")
            else:
                self.assertTrue(one.expected_docs, f"{one.id}: a scorable case needs expected_docs")

    def test_item_without_expectation_is_rejected(self) -> None:
        payload = "items:\n  - id: bad\n    question: q\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.yaml"
            path.write_text(payload, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_golden_set(path)

    def test_duplicate_id_is_rejected(self) -> None:
        payload = (
            "items:\n"
            "  - id: dup\n    question: q1\n    expected_docs: ['a.md']\n"
            "  - id: dup\n    question: q2\n    expected_docs: ['b.md']\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.yaml"
            path.write_text(payload, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_golden_set(path)

    def test_missing_question_is_rejected(self) -> None:
        payload = "items:\n  - id: noq\n    expected_docs: ['a.md']\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.yaml"
            path.write_text(payload, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_golden_set(path)


class RankTest(unittest.TestCase):
    def test_first_hit_rank(self) -> None:
        self.assertEqual(first_hit_rank(("b.md",), ("a.md", "b.md", "c.md")), 2)
        self.assertEqual(first_hit_rank(("c.md", "a.md"), ("a.md", "c.md")), 1)
        self.assertIsNone(first_hit_rank(("z.md",), ("a.md", "b.md")))


class ScoreTest(unittest.TestCase):
    def test_hit_recall_and_mrr(self) -> None:
        outcomes = [
            ItemOutcome(item=item("i1", ("a.md",)), ranked_paths=("a.md", "x.md")),
            ItemOutcome(item=item("i2", ("b.md",)), ranked_paths=("x.md", "y.md")),
            ItemOutcome(item=item("i3", ("c.md", "d.md")), ranked_paths=("c.md", "y.md")),
        ]
        card = score(outcomes, top_k=2)

        self.assertEqual(card.total, 3)
        self.assertEqual(card.scored, 3)
        self.assertAlmostEqual(card.hit_rate, 0.667, places=3)
        self.assertAlmostEqual(card.recall, (1 + 0 + 0.5) / 3, places=3)
        self.assertAlmostEqual(card.mrr, (1 + 0 + 1) / 3, places=3)
        self.assertEqual([miss["id"] for miss in card.misses], ["i2"])

    def test_top_k_truncates_the_ranking(self) -> None:
        outcomes = [ItemOutcome(item=item("i1", ("a.md",)), ranked_paths=("x.md", "y.md", "a.md"))]

        self.assertEqual(score(outcomes, top_k=2).hit_rate, 0.0)
        self.assertEqual(score(outcomes, top_k=3).hit_rate, 1.0)

    def test_refusal_cases_are_not_scored_for_retrieval(self) -> None:
        outcomes = [
            ItemOutcome(item=item("i1", ("a.md",)), ranked_paths=("a.md",)),
            ItemOutcome(
                item=GoldenItem(id="r1", question="q", must_refuse=True),
                ranked_paths=("x.md",),
                refused=True,
            ),
        ]
        card = score(outcomes, top_k=5)

        self.assertEqual(card.scored, 1, "a refusal case has nothing to hit")
        self.assertEqual(card.refusal_cases, 1)
        self.assertEqual(card.hit_rate, 1.0)
        self.assertEqual(card.refusal_accuracy, 1.0)

    def test_deprecated_top_is_counted(self) -> None:
        outcomes = [
            # the stale page outranks the expected one: a defect
            ItemOutcome(item=item("i1", ("a.md",)), ranked_paths=("old.md", "a.md"), top_deprecated=True),
            ItemOutcome(item=item("i2", ("a.md",)), ranked_paths=("a.md",), top_deprecated=False),
        ]
        self.assertEqual(score(outcomes, top_k=5).deprecated_top_rate, 0.5)

    def test_expected_legacy_document_is_not_a_deprecated_defect(self) -> None:
        """"what does the v1 page say" expects v1, so surfacing it is correct, not a stale hit."""
        outcomes = [
            ItemOutcome(item=item("i1", ("old.md",)), ranked_paths=("old.md",), top_deprecated=True),
            ItemOutcome(item=item("i2", ("new.md",)), ranked_paths=("old.md", "new.md"), top_deprecated=True),
        ]
        self.assertEqual(score(outcomes, top_k=5).deprecated_top_rate, 0.5)

    def test_answer_metrics_are_empty_without_the_model_stage(self) -> None:
        card = score([ItemOutcome(item=item("i1"), ranked_paths=("a.md",))], top_k=5)

        self.assertIsNone(card.citation_coverage)
        self.assertIsNone(card.refusal_accuracy)
        self.assertIsNone(card.over_refusal_rate)
        self.assertIsNone(card.must_contain_rate)

    def test_citation_coverage_ignores_refusals(self) -> None:
        outcomes = [
            ItemOutcome(item=item("i1"), ranked_paths=("a.md",), refused=False, cited=True),
            ItemOutcome(item=item("i2"), ranked_paths=("a.md",), refused=False, cited=False),
            ItemOutcome(
                item=GoldenItem(id="r1", question="q", must_refuse=True),
                ranked_paths=(),
                refused=True,
                cited=False,
            ),
        ]
        self.assertEqual(score(outcomes, top_k=5).citation_coverage, 0.5)

    def test_over_refusal_only_counts_questions_that_should_be_answerable(self) -> None:
        outcomes = [
            ItemOutcome(item=item("i1"), ranked_paths=("a.md",), refused=True),
            ItemOutcome(item=item("i2"), ranked_paths=("a.md",), refused=False, cited=True),
        ]
        self.assertEqual(score(outcomes, top_k=5).over_refusal_rate, 0.5)

    def test_must_contain_is_a_fraction_not_a_boolean(self) -> None:
        outcomes = [
            ItemOutcome(
                item=item("i1", must_contain=("ERR_A", "字段 B")),
                ranked_paths=("a.md",),
                refused=False,
                cited=True,
                answer_text="先看 err_a，再看配置。",
            )
        ]
        self.assertEqual(score(outcomes, top_k=5).must_contain_rate, 0.5, "one of two facts, case-insensitive")

    def test_model_errors_are_counted_and_do_not_crash_scoring(self) -> None:
        card = score([ItemOutcome(item=item("i1"), ranked_paths=("a.md",), error="timeout")], top_k=5)

        self.assertEqual(card.errors, 1)
        self.assertEqual(card.hit_rate, 1.0)

    def test_scorecard_is_json_serialisable(self) -> None:
        outcomes = [ItemOutcome(item=item("i1", ("a.md",)), ranked_paths=("b.md",), refused=False, cited=True)]
        card = score(outcomes, top_k=3)
        payload = json.dumps({"scorecard": card.to_dict(), "items": [o.to_dict() for o in outcomes]})

        self.assertIn("hit_rate", payload)
        self.assertIn("misses", payload)


if __name__ == "__main__":
    unittest.main()
