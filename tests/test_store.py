"""Storage layer tests (JsonStore in full + the PgStore failure paths).

Real PostgreSQL reads and writes need an external database, so this does **not** test them by
"pretending to be connected":
- a missing driver or a missing DSN must produce a clear error (these are the two easiest traps in
  production);
- schema.sql must contain the tables promised by the contract and must not contain ``DROP TABLE``
  (it is executed automatically at startup, so an accidental drop would be a disaster).
Real PG integration tests belong to the deployment pipeline and do not run in the offline unit suite.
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
        # An atomic write must not leave temporary files behind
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
            self.skipTest("psycopg is installed in this environment; the missing-driver branch does not apply")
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
        # Statements are executed one by one at startup, so empty or comment-only fragments get
        # filtered out; here we verify the split result is non-empty
        statements = [part.strip() for part in sql.split(";") if part.strip()]
        self.assertGreaterEqual(len(statements), 6)


if __name__ == "__main__":
    unittest.main()
