"""Conversation memory: transcripts plus follow-up resolution.

Two responsibilities, kept apart on purpose:

- :class:`ConversationStore` -- owns the bytes (one JSONL file per conversation, tenant-scoped,
  bounded retention);
- :class:`Contextualizer` -- owns the interpretation (turn "what about v1.8?" into a standalone
  retrieval query).

Splitting them means the storage backend can become PostgreSQL without touching the resolution
logic, and the resolution logic can be tested without touching the filesystem.
"""

from __future__ import annotations

from .context import Contextualizer, StandaloneQuery
from .store import ConversationNotFound, ConversationStore, Turn, is_valid_conversation_id, new_conversation_id

__all__ = [
    "Contextualizer",
    "ConversationNotFound",
    "ConversationStore",
    "StandaloneQuery",
    "Turn",
    "is_valid_conversation_id",
    "new_conversation_id",
]
