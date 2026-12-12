"""存储层测试（JsonStore 全量 + PgStore 的失败路径）。

PG 的真实读写需要外部数据库，这里**不**用「假装连上」的方式测：
- 驱动缺失 / DSN 缺失时必须给出明确错误（这是最容易在生产踩到的两个坑）；
- schema.sql 必须包含契约里承诺的表，且不能出现 ``DROP TABLE``（启动时自动执行，误删是灾难）。
真实的 PG 集成测试属于部署流水线，不在离线单测里跑。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.settings import Settings, StoreSettings  # noqa: E402
from support_assistant.store import JsonStore, PgStore, StoreUnavailable, build_store  # noqa: E402

SCHEMA_PATH = ROOT / "support_assistant" / "store" / "schema.sql"

PAYLOAD = {
    "version": 1,
    "as_of": "2026-11-22",
    "documents": [
        {"path": "docs/a.mdx", "state": "indexed", "fidelity": 1.0, "chunk_count": 2},
        {"path": "docs/b.mdx", "state": "deprecated", "fidelity": 1.0, "chunk_count": 1},
        {"path": "docs/c.mdx", "state": "indexed", "fidelity": 0.9, "chunk_count": 1},
    ],
    "chunks": [
        {
            "id": "docs/a.mdx#0-hash",
            "doc_path": "docs/a.mdx",
            "doc_title": "A",
            "heading": "部署",
            "text": "内容 A",
            "url": "https://example/a",
            "identifiers": ["ERR_A_1"],
            "version_label": "v2.3",
            "deprecated": False,
            "fidelity": 1.0,
            "updated": "2026-11-01",
        }
    ],
}


class JsonStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.store = JsonStore(self.root, index_path=self.root / "index.json")

    def test_index_roundtrip(self) -> None:
        self.assertIsNone(self.store.load_index())
        self.store.save_index(PAYLOAD)
        loaded = self.store.load_index()
        assert loaded is not None
        self.assertEqual(loaded["as_of"], PAYLOAD["as_of"])
        self.assertEqual(len(loaded["chunks"]), 1)
        # 原子写入不应留下临时文件
        self.assertEqual([path.name for path in self.root.glob("*.tmp")], [])

    def test_documents_pagination(self) -> None:
        self.store.save_index(PAYLOAD)
        self.assertEqual(len(self.store.documents(limit=2)), 2)
        self.assertEqual([doc["path"] for doc in self.store.documents(limit=2, offset=2)], ["docs/c.mdx"])

    def test_audit_appends_jsonl(self) -> None:
        self.store.record_search({"request_id": "r1", "query": "部署"})
        self.store.record_search({"request_id": "r2", "query": "探针"})
        self.store.record_feedback({"request_id": "r2", "rating": -1})

        lines = (self.root / "retrieval_events.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(line)["request_id"] for line in lines], ["r1", "r2"])
        feedback = json.loads((self.root / "feedback.jsonl").read_text(encoding="utf-8").strip())
        self.assertEqual(feedback["rating"], -1)

    def test_save_is_readable_utf8(self) -> None:
        self.store.save_index(PAYLOAD)
        raw = (self.root / "index.json").read_text(encoding="utf-8")
        self.assertIn("docs/a.mdx", raw)


class BuildStoreTest(unittest.TestCase):
    def test_default_is_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = replace(
                Settings(),
                store=StoreSettings(root=Path(directory)),
                ingest=replace(Settings().ingest, index_path=Path(directory) / "index.json"),
            )
            store = build_store(settings)
        self.assertEqual(store.kind, "json")
        self.assertIsInstance(store, JsonStore)

    def test_unknown_kind_is_rejected(self) -> None:
        settings = replace(Settings(), store=StoreSettings(kind="sqlite"))
        with self.assertRaises(StoreUnavailable):
            build_store(settings)

    def test_pg_without_dsn_is_rejected(self) -> None:
        with self.assertRaises(StoreUnavailable) as context:
            PgStore("", SCHEMA_PATH)
        self.assertIn("DSN", str(context.exception))

    def test_pg_without_driver_is_rejected(self) -> None:
        if importlib.util.find_spec("psycopg") is not None:
            self.skipTest("本环境已安装 psycopg，驱动缺失分支不适用")
        with self.assertRaises(StoreUnavailable) as context:
            PgStore("postgresql://user:pass@127.0.0.1:5432/kb", SCHEMA_PATH)
        self.assertIn("psycopg", str(context.exception))


class SchemaTest(unittest.TestCase):
    def test_schema_covers_contract_tables(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8").lower()
        for table in (
            "documents",
            "chunks",
            "chunk_embeddings",
            "index_snapshots",
            "index_versions",
            "retrieval_events",
            "feedback",
        ):
            self.assertIn(f"create table if not exists {table}", sql)

    def test_schema_is_idempotent_and_not_destructive(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8").lower()
        self.assertNotIn("drop table", sql)
        self.assertNotIn("drop schema", sql)
        # 启动时会逐条执行，空语句或仅注释的片段会被过滤；这里验证切分结果非空
        statements = [part.strip() for part in sql.split(";") if part.strip()]
        self.assertGreaterEqual(len(statements), 6)


if __name__ == "__main__":
    unittest.main()
