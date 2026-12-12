"""Storage layer: keep "index snapshots + audit events" out of the retrieval code.

Two implementations, one interface:

| Implementation | Dependency | Fit | Data location |
|---|---|---|---|
| ``JsonStore`` | Standard library | Local, CI, single instance | ``data/store/*.jsonl`` + ``data/index/index.json`` |
| ``PgStore`` | ``psycopg`` (optional) | Multiple instances, SQL querying and long-term audit trail needed | PostgreSQL (``schema.sql``) |

Why JSON by default rather than "PG from the start": the dependency budget is a hard constraint of
this project (docs/03), and local plus regression tests should not need a database running just to
perform one retrieval. Because the interface is identical, switching to PG changes only the
``store.kind`` setting, with zero changes to retrieval code.

When the PG driver is missing we **fail loudly** instead of quietly falling back to JSON: in
production, "thought it was writing to the database but actually wrote to a local file" is a far
worse failure than failing to start.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

from ..settings import Settings


class StoreUnavailable(RuntimeError):
    """The storage backend is unavailable (missing driver, missing DSN, schema execution failed).

    Unlike retrieval degradation: retrieval can live without vectors, but audit records must never
    pretend to have succeeded.
    """


@runtime_checkable
class Store(Protocol):
    kind: str

    def load_index(self) -> dict[str, Any] | None:
        ...

    def save_index(self, payload: Mapping[str, Any]) -> None:
        ...

    def documents(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        ...

    def count_documents(self) -> int:
        ...

    def record_search(self, event: Mapping[str, Any]) -> None:
        ...

    def record_feedback(self, feedback: Mapping[str, Any]) -> None:
        ...

    def close(self) -> None:
        ...


# Imported after StoreUnavailable: pg_store needs ``from . import StoreUnavailable``, and if the
# submodule were imported first, the exception defined here would not yet be bound on the module.
from .json_store import JsonStore  # noqa: E402
from .pg_store import PgStore  # noqa: E402


def build_store(settings: Settings) -> Store:
    kind = settings.store.kind.strip().lower()
    if kind == "json":
        return JsonStore(settings.store.root, index_path=settings.ingest.index_path)
    if kind == "pg":
        return PgStore(settings.store.dsn, schema_path=settings.store.schema_path)
    raise StoreUnavailable(f"unknown store.kind: {settings.store.kind!r} (expected json / pg)")


__all__ = ["JsonStore", "PgStore", "Store", "StoreUnavailable", "build_store"]
