"""Conversation memory: transcript store and follow-up resolution.

Assertion focus:
- a transcript is bounded (old turns drop), tenant-scoped, and deletable;
- ids are validated before they become file names -- a ``../`` id must never reach the filesystem;
- a follow-up question is rewritten into a standalone query, and every failure path falls back to
  the deterministic carry-over instead of raising or searching the raw fragment;
- a question that is already standalone is left untouched (rewriting it would pull in documents the
  user never asked about).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.conversation import (  # noqa: E402
    Contextualizer,
    ConversationNotFound,
    ConversationStore,
    Turn,
    is_valid_conversation_id,
)
from support_assistant.conversation.context import StandaloneQuery  # noqa: E402
from support_assistant.llm.client import LLMError  # noqa: E402


class _StubChat:
    """Minimal stand-in for ``ChatClient``: only ``complete_json`` is used by the contextualizer."""

    def __init__(self, output: str | Exception) -> None:
        self.output = output
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str, **kwargs: object) -> str:
        self.calls.append((system, user))
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


class ConversationStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = ConversationStore(Path(self.tmp.name), max_turns=3)
        self.cid = "0" * 31 + "a"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_append_and_read_roundtrip(self) -> None:
        self.store.append(self.cid, Turn(query="q1", answer="a1", retrieval_query="q1", rewrite="none"))
        self.store.append(self.cid, Turn(query="q2", answer="a2", retrieval_query="q2 expanded", rewrite="model"))

        turns = self.store.turns(self.cid)
        self.assertEqual([turn.query for turn in turns], ["q1", "q2"])
        self.assertEqual(turns[1].retrieval_query, "q2 expanded")
        self.assertEqual(turns[1].rewrite, "model")
        self.assertTrue(turns[0].created_at, "a stored turn must carry its timestamp")

    def test_unknown_conversation_reads_as_empty(self) -> None:
        self.assertEqual(self.store.turns(self.cid), [])
        self.assertFalse(self.store.exists(self.cid))
        # reading must not create a file: a typo would otherwise litter the directory
        self.assertEqual(list(Path(self.tmp.name).glob("*.jsonl")), [])

    def test_history_limit_returns_the_most_recent_turns(self) -> None:
        for index in range(5):
            self.store.append(self.cid, Turn(query=f"q{index}", answer=f"a{index}"))
        self.assertEqual([turn.query for turn in self.store.turns(self.cid, limit=2)], ["q3", "q4"])
        self.assertEqual(len(self.store.turns(self.cid, limit=0)), 3, "max_turns caps what is kept on disk")

    def test_retention_drops_the_oldest_turn(self) -> None:
        for index in range(5):
            self.store.append(self.cid, Turn(query=f"q{index}", answer=f"a{index}"))
        self.assertEqual(self.store.turns(self.cid)[0].query, "q2")

    def test_tenant_mismatch_is_indistinguishable_from_missing(self) -> None:
        self.store.append(self.cid, Turn(query="q", answer="a"), tenant_id="tenant-a")
        self.assertEqual(len(self.store.turns(self.cid, tenant_id="tenant-a")), 1)
        self.assertFalse(self.store.exists(self.cid, tenant_id="tenant-b"))
        with self.assertRaises(ConversationNotFound):
            self.store.turns(self.cid, tenant_id="tenant-b")
        with self.assertRaises(ConversationNotFound):
            self.store.delete(self.cid, tenant_id="tenant-b")

    def test_invalid_id_never_reaches_the_filesystem(self) -> None:
        for candidate in ("../../etc/passwd", "C:\\Windows\\system.ini", "0" * 31, "0" * 31 + "Z"):
            self.assertFalse(is_valid_conversation_id(candidate))
            with self.assertRaises(ValueError):
                self.store.append(candidate, Turn(query="q", answer="a"))

    def test_corrupt_line_does_not_lose_the_transcript(self) -> None:
        self.store.append(self.cid, Turn(query="q1", answer="a1"))
        path = Path(self.tmp.name) / f"{self.cid}.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write("{not json\n")
        self.store.append(self.cid, Turn(query="q2", answer="a2"))
        self.assertEqual([turn.query for turn in self.store.turns(self.cid)], ["q1", "q2"])

    def test_delete_removes_the_file(self) -> None:
        self.store.append(self.cid, Turn(query="q", answer="a"))
        self.store.delete(self.cid)
        self.assertFalse(self.store.exists(self.cid))
        with self.assertRaises(ConversationNotFound):
            self.store.delete(self.cid)


class ContextualizerTest(unittest.TestCase):
    def _turns(self) -> list[Turn]:
        return [
            Turn(query="ERR_NET_4150", answer="Register the target domain [1].", retrieval_query="ERR_NET_4150"),
        ]

    def test_without_history_nothing_is_rewritten(self) -> None:
        query = StandaloneQuery("how do I configure it", "none")
        resolved = Contextualizer(None).resolve("how do I configure it", [])
        self.assertEqual(resolved, query)
        self.assertFalse(resolved.rewritten)

    def test_standalone_question_is_left_alone(self) -> None:
        chat = _StubChat('{"question": "should not be used"}')
        query = "How do I configure the outbound allowlist for a wildcard subdomain in production?"
        resolved = Contextualizer(chat).resolve(query, self._turns())
        self.assertEqual(resolved.strategy, "none")
        self.assertEqual(resolved.query, query)
        self.assertEqual(chat.calls, [], "a standalone question must not cost a model call")

    def test_follow_up_is_rewritten_by_the_model(self) -> None:
        chat = _StubChat('{"question": "how do I configure the egress allowlist"}')
        resolved = Contextualizer(chat).resolve("how do I configure it?", self._turns())
        self.assertEqual(resolved.strategy, "model")
        self.assertEqual(resolved.query, "how do I configure the egress allowlist")
        self.assertEqual(len(chat.calls), 1)
        # the earlier turn must be in the rewrite prompt, otherwise there is nothing to resolve
        self.assertIn("ERR_NET_4150", chat.calls[0][1])

    def test_model_failure_falls_back_to_carry_over(self) -> None:
        chat = _StubChat(LLMError("gateway down"))
        resolved = Contextualizer(chat).resolve("how do I configure it?", self._turns())
        self.assertEqual(resolved.strategy, "carry-over")
        self.assertIn("ERR_NET_4150", resolved.query)
        self.assertTrue(resolved.note)

    def test_non_json_model_output_falls_back_to_carry_over(self) -> None:
        resolved = Contextualizer(_StubChat("Sure! The answer is probably...")).resolve(
            "what about that?", self._turns()
        )
        self.assertEqual(resolved.strategy, "carry-over")

    def test_rewrite_that_drifts_too_long_is_rejected(self) -> None:
        chat = _StubChat('{"question": "' + "x" * 500 + '"}')
        resolved = Contextualizer(chat, max_chars=100).resolve("what about that?", self._turns())
        self.assertEqual(resolved.strategy, "carry-over")

    def test_carry_over_respects_the_budget(self) -> None:
        turns = [Turn(query="a very long previous question " * 10, answer="a", retrieval_query="")]
        resolved = Contextualizer(None, max_chars=60).resolve("and now?", turns)
        self.assertEqual(resolved.strategy, "carry-over")
        self.assertLessEqual(len(resolved.query), max(60, len("and now?")))
        self.assertTrue(resolved.query.endswith("and now?"))

    def test_chinese_follow_up_marker_is_detected(self) -> None:
        self.assertTrue(Contextualizer.looks_like_follow_up("这个要怎么配"))
        self.assertFalse(
            Contextualizer.looks_like_follow_up("出站白名单里的通配子域应该怎么写，需要注意哪些限制")
        )


if __name__ == "__main__":
    unittest.main()
