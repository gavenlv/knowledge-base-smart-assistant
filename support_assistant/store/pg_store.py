"""PostgreSQL 存储（可选依赖 ``psycopg`` 3.x）。

定位：**与 JsonStore 同接口的持久化实现**，用于多实例部署与长期审计。
检索逻辑不在这里重复实现——``load_index()`` 还原出与 ``index.json`` 同形状的 payload
（含向量），检索仍走 ``SearchIndex`` / ``SearchService``，两条存储路径的行为因此一致。

三个刻意的取舍：

1. **快照式写入**：一次 ``save_index`` 在一个事务里整体替换 documents/chunks/embeddings。
   索引是「某一时刻的只读视图」，分区级增删改带来的部分可见状态比全量替换更危险；
   真实增量同步属于摄取层（docs/05），不是检索进程启动路径要做的事。
2. **向量列用 ``double precision[]``**：不强依赖 pgvector 扩展。数据量到不了 ANN 的规模时，
   精确余弦足够；需要 HNSW 时按 docs/04 §2.4 建 ``halfvec`` 表，接口不变。
3. **表结构是 docs/04 §2 的可执行子集**：字段语义一致，主键用 text（摄取产物里的
   ``path#order-hash``），避免为了 uuid 再引一层映射。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import StoreUnavailable


def _split_statements(sql: str) -> list[str]:
    """去掉行注释后按分号切分 DDL。

    psycopg 的 ``execute`` 不保证支持一次多条语句（与驱动版本和参数化方式有关），
    逐条执行行为最确定；schema 里不使用带分号的 DO 块，因此简单切分是安全的。
    注释必须先剥离：只含注释的语句在 PG 里等价于空查询，部分驱动会直接报错。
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
                "store.kind=pg 但未提供 DSN：设置 SA_STORE_DSN 或 DATABASE_URL，"
                "例如 postgresql://user:pass@127.0.0.1:5432/kb"
            )
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise StoreUnavailable(
                "store.kind=pg 需要 psycopg（3.x）：pip install 'psycopg[binary]'；"
                "不安装时请把 store.kind 改回 json"
            ) from exc

        self._psycopg = psycopg
        self._schema_path = Path(schema_path)
        try:
            self._conn = psycopg.connect(dsn, autocommit=False)
        except Exception as exc:  # noqa: BLE001 - 连接失败的原始异常类型随驱动版本变化
            raise StoreUnavailable(f"连接 PostgreSQL 失败：{exc}") from exc

        try:
            self.init_schema()
        except StoreUnavailable:
            self.close()
            raise
        except Exception as exc:  # noqa: BLE001
            self.close()
            raise StoreUnavailable(f"初始化 schema 失败（{self._schema_path}）：{exc}") from exc

    # ------------------------------------------------------------------ 生命周期

    def init_schema(self) -> None:
        if not self._schema_path.exists():
            raise StoreUnavailable(f"schema 文件不存在：{self._schema_path}")
        statements = _split_statements(self._schema_path.read_text(encoding="utf-8"))
        with self._conn.cursor() as cursor:
            for statement in statements:
                cursor.execute(statement)
        self._conn.commit()

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001 - 关闭失败不应掩盖调用方的真实错误
            pass

    def __enter__(self) -> "PgStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ 索引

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

        # 没有 chunk 的文档（被拒绝/待复核）也要进目录：否则 /v1/documents 与 JsonStore
        # 的口径不一致，排障时会误以为文档「消失了」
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
            # 子表先删：chunk_embeddings → chunks → documents（FK 级联亦可，显式更清楚）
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
                    # 同表混放多个模型的向量等于给检索注入噪声；切换必须显式（docs/04 §2.4）
                    raise StoreUnavailable(
                        f"chunk_embeddings 中存在多个 embedding 版本：{models}；"
                        "请按 docs/04 §5 完成版本切换后再启动"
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

    # ------------------------------------------------------------------ 审计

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

    # ------------------------------------------------------------------ 内部

    @staticmethod
    def _aggregate_documents(chunks: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        """从 chunk 聚合出文档级展示字段（标题/版本/废弃/URL）。

        这些字段在 chunk 上都有冗余，聚合只是把它们提到文档层，避免 ``/v1/documents``
        再跑一次 join。规则：标题与 URL 取第一个非空值，版本取第一个出现的具体版本
        （同一文档混版本属于摄取层错误，这里不试图纠正）。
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
