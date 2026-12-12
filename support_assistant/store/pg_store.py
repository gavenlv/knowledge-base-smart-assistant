"""PostgreSQL storage (optional dependency: ``psycopg`` 3.x).

Purpose: **a persistence implementation with the same interface as JsonStore**, for multi-instance
deployments and long-term audit. Retrieval logic is not reimplemented here -- ``load_index()`` rebuilds a
payload with the same shape as ``index.json`` (vectors included), and retrieval still goes through
``SearchIndex`` / ``SearchService``, so both storage paths behave identically.

Three deliberate trade-offs:

1. **Snapshot-style writes**: one ``save_index`` replaces documents/chunks/embeddings wholesale inside a
   single transaction. The index is "a read-only view of one moment", and the partially visible state caused
   by partition-level inserts/updates/deletes is more dangerous than full replacement; real incremental sync
   belongs to the ingestion layer (docs/05), not to the retrieval process startup path.
2. **Vector column uses ``double precision[]``**: no hard dependency on the pgvector extension. At data sizes
   far below ANN scale, exact cosine is enough; when HNSW is needed, create a ``halfvec`` table per docs/04
   §2.4 and the interface stays unchanged.
3. **The table structure is an executable subset of docs/04 §2**: field semantics match, and the primary key
   is text (the ``path#order-hash`` produced by ingestion), avoiding another uuid mapping layer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import StoreUnavailable


def _split_statements(sql: str) -> list[str]:
    """Strip line comments, then split the DDL on semicolons.

    psycopg's ``execute`` is not guaranteed to accept multiple statements in one call (it depends on the
    driver version and on whether parameters are used), so executing one at a time is the most predictable
    behaviour; the schema contains no DO blocks with semicolons inside, so simple splitting is safe.
    Comments must be stripped first: a statement containing only comments is equivalent to an empty query in
    PG and some drivers error out on it.
    """
    stripped = "\n".join(line.split("--", 1)[0] for line in sql.splitlines())
    return [statement.strip() for statement in stripped.split(";") if statement.strip()]


def _json(value: Any) -> str:
    return json.dumps(value if value is not None else {}, ensure_ascii=False)


class PgStore:
    kind = "pg"

    def __init__(self, dsn: str, schema_path: Path) -> None:
        if not (dsn or "").strip():
            raise StoreUnavailable(
                "store.kind=pg but no DSN provided: set SA_STORE_DSN or DATABASE_URL, "
                "for example postgresql://user:pass@127.0.0.1:5432/kb"
            )
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise StoreUnavailable(
                "store.kind=pg requires psycopg (3.x): pip install 'psycopg[binary]'; "
                "set store.kind back to json if you do not want to install it"
            ) from exc

        self._psycopg = psycopg
        self._schema_path = Path(schema_path)
        try:
            self._conn = psycopg.connect(dsn, autocommit=False)
        except Exception as exc:  # noqa: BLE001 - the raw exception type for connection failures varies by driver version
            raise StoreUnavailable(f"failed to connect to PostgreSQL: {exc}") from exc

        try:
            self.init_schema()
        except StoreUnavailable:
            self.close()
            raise
        except Exception as exc:  # noqa: BLE001
            self.close()
            raise StoreUnavailable(f"failed to initialise schema ({self._schema_path}): {exc}") from exc

    # ------------------------------------------------------------------ Lifecycle

    def init_schema(self) -> None:
        if not self._schema_path.exists():
            raise StoreUnavailable(f"schema file does not exist: {self._schema_path}")
        statements = _split_statements(self._schema_path.read_text(encoding="utf-8"))
        with self._conn.cursor() as cursor:
            for statement in statements:
                cursor.execute(statement)
        self._conn.commit()

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001 - a close failure must not mask the caller's real error
            pass

    def __enter__(self) -> "PgStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ Index

    def save_index(self, payload: Mapping[str, Any]) -> None:
        documents = list(payload.get("documents") or [])
        chunks = list(payload.get("chunks") or [])
        vectors_payload = payload.get("vectors") or {}
        as_of = payload.get("as_of")
        built_at = payload.get("built_at")

        aggregates = self._aggregate_documents(chunks)
        doc_states = {str(item.get("path") or ""): item for item in documents}

        doc_rows = []
        for path, aggregate in aggregates.items():
            meta = doc_states.get(path, {})
            doc_rows.append(
                (
                    path,
                    aggregate["title"],
                    str(meta.get("state") or "indexed"),
                    aggregate["version_label"],
                    aggregate["deprecated"],
                    aggregate["url"],
                    float(meta.get("fidelity", 1.0)),
                    aggregate["chunks"],
                    _json(meta.get("signals") or []),
                    _json(meta.get("flags") or []),
                    str(meta.get("reason") or ""),
                )
            )

        # Documents without chunks (rejected / needs review) must still enter the catalogue: otherwise
        # /v1/documents would disagree with JsonStore, and troubleshooting would conclude a document "vanished"
        for path, meta in doc_states.items():
            if path in aggregates:
                continue
            doc_rows.append(
                (
                    path,
                    str(meta.get("title") or path),
                    str(meta.get("state") or "indexed"),
                    None,
                    False,
                    "",
                    float(meta.get("fidelity", 1.0)),
                    0,
                    _json(meta.get("signals") or []),
                    _json(meta.get("flags") or []),
                    str(meta.get("reason") or ""),
                )
            )

        chunk_rows = [
            (
                str(chunk.get("id") or ""),
                str(chunk.get("doc_path") or ""),
                str(chunk.get("doc_title") or ""),
                int(chunk.get("order", 0)),
                str(chunk.get("heading") or ""),
                str(chunk.get("text") or ""),
                str(chunk.get("url") or ""),
                list(chunk.get("identifiers") or []),
                chunk.get("version_label"),
                bool(chunk.get("deprecated")),
                float(chunk.get("fidelity", 1.0)),
                chunk.get("updated") or None,
            )
            for chunk in chunks
        ]

        vector_rows: list[tuple[str, str, int, list[float]]] = []
        model = str(vectors_payload.get("model") or "")
        dim = int(vectors_payload.get("dim") or 0)
        for chunk_id, values in (vectors_payload.get("vectors") or {}).items():
            vector_rows.append((str(chunk_id), model, dim, [float(value) for value in values]))

        with self._conn.cursor() as cursor:
            # Delete child tables first: chunk_embeddings -> chunks -> documents (FK cascade would work too, explicit is clearer)
            cursor.execute("DELETE FROM chunk_embeddings")
            cursor.execute("DELETE FROM chunks")
            cursor.execute("DELETE FROM documents")

            if doc_rows:
                cursor.executemany(
                    """
                    INSERT INTO documents
                        (path, title, state, version_label, deprecated, url, fidelity,
                         chunk_count, signals, flags, reason)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s)
                    """,
                    doc_rows,
                )
            if chunk_rows:
                cursor.executemany(
                    """
                    INSERT INTO chunks
                        (id, document_id, doc_title, ord, heading, text, url, identifiers,
                         version_label, deprecated, fidelity, updated)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    chunk_rows,
                )
            if vector_rows:
                cursor.executemany(
                    "INSERT INTO chunk_embeddings (chunk_id, model, dim, embedding) VALUES (%s, %s, %s, %s)",
                    vector_rows,
                )
                cursor.execute("UPDATE index_versions SET status = 'retired' WHERE status = 'active'")
                cursor.execute(
                    """
                    INSERT INTO index_versions (key, embed_model, dim, status, chunk_total, built_at, activated_at)
                    VALUES (%s, %s, %s, 'active', %s, now(), now())
                    ON CONFLICT (key) DO UPDATE
                        SET status = 'active', chunk_total = EXCLUDED.chunk_total, activated_at = now()
                    """,
                    (f"{model}@{dim}", model, dim, len(vector_rows)),
                )

            if as_of:
                cursor.execute(
                    """
                    INSERT INTO index_snapshots (as_of, built_at, chunk_total, document_total)
                    VALUES (%s, COALESCE(%s::timestamptz, now()), %s, %s)
                    ON CONFLICT (as_of) DO UPDATE
                        SET built_at = EXCLUDED.built_at,
                            chunk_total = EXCLUDED.chunk_total,
                            document_total = EXCLUDED.document_total
                    """,
                    (as_of, built_at, len(chunks), len(doc_rows)),
                )
        self._conn.commit()

    def load_index(self) -> dict[str, Any] | None:
        with self._conn.cursor() as cursor:
            cursor.execute("SELECT as_of, built_at FROM index_snapshots ORDER BY built_at DESC LIMIT 1")
            snapshot = cursor.fetchone()
            if snapshot is None:
                return None
            as_of, built_at = snapshot

            cursor.execute(
                """
                SELECT path, title, state, version_label, deprecated, url, fidelity,
                       chunk_count, signals, flags, reason
                FROM documents ORDER BY path
                """
            )
            documents = [
                {
                    "path": row[0],
                    "title": row[1],
                    "state": row[2],
                    "version_label": row[3],
                    "deprecated": row[4],
                    "url": row[5],
                    "fidelity": row[6],
                    "chunk_count": row[7],
                    "signals": row[8],
                    "flags": row[9],
                    "reason": row[10],
                }
                for row in cursor.fetchall()
            ]

            cursor.execute(
                """
                SELECT id, document_id, doc_title, ord, heading, text, url, identifiers,
                       version_label, deprecated, fidelity, updated
                FROM chunks ORDER BY document_id, ord
                """
            )
            chunks = [
                {
                    "id": row[0],
                    "doc_path": row[1],
                    "doc_title": row[2],
                    "order": row[3],
                    "heading": row[4],
                    "text": row[5],
                    "url": row[6],
                    "identifiers": list(row[7] or []),
                    "version_label": row[8],
                    "deprecated": row[9],
                    "fidelity": row[10],
                    "updated": row[11].isoformat() if row[11] else None,
                }
                for row in cursor.fetchall()
            ]

            cursor.execute("SELECT DISTINCT model, dim FROM chunk_embeddings")
            models = cursor.fetchall()
            vectors: dict[str, Any] | None = None
            if models:
                if len(models) > 1:
                    # Mixing vectors from multiple models in one table injects noise into retrieval; switching must be explicit (docs/04 §2.4)
                    raise StoreUnavailable(
                        f"chunk_embeddings contains multiple embedding versions: {models}; "
                        "complete the version switch per docs/04 §5 before starting"
                    )
                model, dim = models[0]
                cursor.execute("SELECT chunk_id, embedding FROM chunk_embeddings")
                vectors = {
                    "version": 1,
                    "model": model,
                    "dim": dim,
                    "vectors": {row[0]: [float(value) for value in row[1]] for row in cursor.fetchall()},
                }

        payload: dict[str, Any] = {
            "version": 1,
            "as_of": as_of.isoformat() if hasattr(as_of, "isoformat") else str(as_of),
            "built_at": built_at.isoformat() if hasattr(built_at, "isoformat") else str(built_at),
            "documents": documents,
            "chunks": chunks,
        }
        if vectors:
            payload["vectors"] = vectors
        return payload

    def documents(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        with self._conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT path, title, state, version_label, deprecated, url, fidelity, chunk_count
                FROM documents ORDER BY path LIMIT %s OFFSET %s
                """,
                (max(limit, 0), max(offset, 0)),
            )
            return [
                {
                    "path": row[0],
                    "title": row[1],
                    "state": row[2],
                    "version_label": row[3],
                    "deprecated": row[4],
                    "url": row[5],
                    "fidelity": row[6],
                    "chunk_count": row[7],
                }
                for row in cursor.fetchall()
            ]

    def count_documents(self) -> int:
        with self._conn.cursor() as cursor:
            cursor.execute("SELECT count(*) FROM documents")
            row = cursor.fetchone()
        return int(row[0]) if row else 0

    # ------------------------------------------------------------------ Audit

    def record_search(self, event: Mapping[str, Any]) -> None:
        with self._conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO retrieval_events
                    (request_id, tenant_id, query_raw, filters, per_stage_ms, candidates, returned, tier, vector_state)
                VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s)
                """,
                (
                    str(event.get("request_id") or ""),
                    event.get("tenant_id"),
                    str(event.get("query") or ""),
                    _json(event.get("filters") or {}),
                    _json(event.get("per_stage_ms") or {}),
                    _json(event.get("candidates") or []),
                    list(event.get("returned") or []),
                    str(event.get("tier") or ""),
                    str(event.get("vector_state") or ""),
                ),
            )
        self._conn.commit()

    def record_feedback(self, feedback: Mapping[str, Any]) -> None:
        with self._conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO feedback (request_id, rating, reason_tag, chunk_ids, comment)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    str(feedback.get("request_id") or ""),
                    int(feedback.get("rating", 0)),
                    feedback.get("reason_tag"),
                    list(feedback.get("chunk_ids") or []),
                    feedback.get("comment"),
                ),
            )
        self._conn.commit()

    # ------------------------------------------------------------------ Internal

    @staticmethod
    def _aggregate_documents(chunks: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        """Aggregate document-level display fields (title/version/deprecation/URL) from chunks.

        These fields are redundant on every chunk; aggregating just lifts them to the document level so
        ``/v1/documents`` does not need another join. Rules: title and URL take the first non-empty value,
        version takes the first concrete version seen (mixed versions within one document is an ingestion
        bug; this code does not try to correct it).
        """
        aggregates: dict[str, dict[str, Any]] = {}
        for chunk in chunks:
            path = str(chunk.get("doc_path") or "")
            if not path:
                continue
            aggregate = aggregates.setdefault(
                path,
                {"title": "", "version_label": None, "deprecated": False, "url": "", "chunks": 0},
            )
            aggregate["chunks"] += 1
            if not aggregate["title"]:
                aggregate["title"] = str(chunk.get("doc_title") or "")
            if not aggregate["version_label"] and chunk.get("version_label"):
                aggregate["version_label"] = chunk.get("version_label")
            if not aggregate["url"] and chunk.get("url"):
                aggregate["url"] = str(chunk.get("url") or "")
            aggregate["deprecated"] = aggregate["deprecated"] or bool(chunk.get("deprecated"))
        return aggregates
