"""Turn a follow-up question into a standalone retrieval query.

Retrieval has no memory: the second turn of a conversation ("what about v1.8?", "how do I configure
it?") carries no term that matches any document, so without this step it retrieves noise and every
later guarantee (citations, refusal, quality gate) is built on the wrong paragraphs.

Two strategies, tried in this order:

1. **model** -- one small call that rewrites the question using the earlier turns. Best quality,
   costs one extra call, needs an API key.
2. **carry-over** -- prepend the previous question to this one. No dependency and no cost; it makes
   the keyword channels see both topics, at the price of diluting precision. That is why it is the
   fallback rather than the default.

Both only run when the question actually looks like a follow-up. Rewriting a question that is
already standalone makes retrieval worse, not better: the extra anchor terms pull in documents the
user did not ask about.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from ..llm.client import ChatClient, LLMError, parse_json_object
from .store import Turn

REWRITE_PROMPT = """You rewrite a follow-up question into a standalone search query for a documentation search engine.

Rules:
1. Use the earlier turns only to resolve references: pronouns, "this field", "that error", an omitted subject.
2. Copy every identifier exactly as written (error codes, configuration paths, field names). Never invent identifiers or values.
3. Do not answer the question. Do not add facts that are absent from the earlier turns.
4. If the question is already standalone, return it unchanged.
5. Output one line of JSON only: {"question": "<standalone question>"}"""

# English markers are matched on word boundaries, so "it" does not fire inside "limit"
_FOLLOW_UP_WORDS = (
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "they",
    "them",
    "the same",
    "same",
    "above",
    "previous",
    "again",
    "instead",
    "there",
)
# Chinese has no word boundaries worth relying on here, so these are matched as substrings. They are
# deliberately specific: bare characters such as 该 or 再 appear inside ordinary words (应该, 不再),
# and treating those as follow-ups would add a model call to unrelated questions.
_FOLLOW_UP_SUBSTRINGS = ("它", "这个", "那个", "上述", "上面", "刚才", "同样", "还有", "那么", "该配置", "该字段", "该错误")
_SHORT_QUERY_CHARS = 20
_CITATION_RE = re.compile(r"\[\d{1,2}\]")


@dataclass(frozen=True)
class StandaloneQuery:
    """The query retrieval should run on, plus how it was produced."""

    query: str
    strategy: str = "none"  # none | model | carry-over
    note: str = ""

    @property
    def rewritten(self) -> bool:
        return self.strategy != "none"

    def to_dict(self) -> dict[str, object]:
        return {"query": self.query, "strategy": self.strategy, "note": self.note, "rewritten": self.rewritten}


class Contextualizer:
    """Resolve a follow-up question against recent turns.

    ``chat`` may be ``None`` (no API key): the deterministic carry-over still works, so conversation
    memory degrades instead of failing.
    """

    def __init__(
        self,
        chat: ChatClient | None,
        *,
        max_chars: int = 300,
        max_history_turns: int = 4,
        history_chars: int = 400,
        timeout_s: float = 8.0,
    ) -> None:
        self.chat = chat
        self.max_chars = max(1, int(max_chars))
        self.max_history_turns = max(1, int(max_history_turns))
        self.history_chars = max(1, int(history_chars))
        self.timeout_s = timeout_s

    @property
    def enabled(self) -> bool:
        return self.chat is not None

    # ------------------------------------------------------------------ classification

    @staticmethod
    def looks_like_follow_up(query: str) -> bool:
        """Cheap test for "this question only makes sense with the previous turn".

        Two signals: a reference word, or a question short enough that it cannot carry its own
        subject. Anything else is treated as standalone and left untouched.
        """
        lowered = query.strip().lower()
        if not lowered:
            return False
        if len(lowered) <= _SHORT_QUERY_CHARS:
            return True
        for word in _FOLLOW_UP_WORDS:
            if re.search(rf"\b{re.escape(word)}\b", lowered):
                return True
        return any(marker in lowered for marker in _FOLLOW_UP_SUBSTRINGS)

    # ------------------------------------------------------------------ resolution

    def resolve(self, query: str, turns: Sequence[Turn]) -> StandaloneQuery:
        if not turns:
            return StandaloneQuery(query)
        if not self.looks_like_follow_up(query):
            return StandaloneQuery(query)

        if self.chat is not None:
            rewritten = self._rewrite(query, turns)
            if rewritten:
                return StandaloneQuery(rewritten, "model")

        note = "model rewrite unavailable, carried the previous question over" if self.chat is not None else ""
        return StandaloneQuery(self._carry_over(query, turns), "carry-over", note)

    def _rewrite(self, query: str, turns: Sequence[Turn]) -> str | None:
        """One small model call. Returns ``None`` whenever anything looks off.

        A rewrite that silently mangles an identifier is worse than no rewrite: it would make the
        answer confidently about the wrong document, so every validation failure falls back.
        """
        if self.chat is None:
            return None

        history = "\n\n".join(
            f"User: {turn.query}\nAssistant: {_CITATION_RE.sub('', turn.answer)[: self.history_chars]}"
            for turn in turns[-self.max_history_turns :]
        )
        user_prompt = f"Earlier turns:\n{history}\n\nFollow-up question: {query}"
        try:
            raw = self.chat.complete_json(
                REWRITE_PROMPT,
                user_prompt,
                max_tokens=120,
                temperature=0.0,
                json_mode=True,
                timeout_s=self.timeout_s,
            )
            payload = parse_json_object(raw)
        except LLMError:
            return None

        candidate = payload.get("question")
        if not isinstance(candidate, str):
            return None
        candidate = " ".join(candidate.split())
        if not candidate or len(candidate) > self.max_chars:
            return None
        return candidate

    def _carry_over(self, query: str, turns: Sequence[Turn]) -> str:
        """Prepend the previous question, dropping its oldest words until the budget fits."""
        last = turns[-1]
        anchor = (last.retrieval_query or last.query).split()
        while anchor and len(" ".join(anchor) + " " + query) > self.max_chars:
            anchor.pop(0)
        combined = " ".join(anchor + [query]).strip()
        return combined or query


__all__ = ["Contextualizer", "REWRITE_PROMPT", "StandaloneQuery"]
