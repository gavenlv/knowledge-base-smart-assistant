-- Support assistant: PostgreSQL storage schema
--
-- This is the executable subset of docs/04 §2: field semantics match, with the primary key changed to
-- the text id produced by ingestion (shaped like corpus/docs/deploy/x.mdx#3-9f2c1a4b), so the local
-- implementation does not need another uuid mapping layer.
-- For production rollout, replace it with the uuid + partitioned version from docs/04 §2, keeping table
-- names and column meanings unchanged.
--
-- Conventions:
--   * All DDL is IF NOT EXISTS, so it can be re-run (executed by PgStore.init_schema at startup)
--   * The vector column uses double precision[], with no hard dependency on pgvector; create a separate
--     halfvec table when HNSW is needed
--   * Statements are separated by semicolons; the storage layer executes them one by one

CREATE TABLE IF NOT EXISTS documents (
    path          text PRIMARY KEY,
    title         text NOT NULL DEFAULT '',
    state         text NOT NULL DEFAULT 'indexed',
    version_label text,
    deprecated    boolean NOT NULL DEFAULT false,
    url           text NOT NULL DEFAULT '',
    fidelity      real NOT NULL DEFAULT 1.0,
    chunk_count   int NOT NULL DEFAULT 0,
    signals       jsonb NOT NULL DEFAULT '[]'::jsonb,
    flags         jsonb NOT NULL DEFAULT '[]'::jsonb,
    reason        text NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS chunks (
    id            text PRIMARY KEY,
    document_id   text NOT NULL REFERENCES documents(path) ON DELETE CASCADE,
    doc_title     text NOT NULL DEFAULT '',
    ord           int NOT NULL DEFAULT 0,
    heading       text NOT NULL DEFAULT '',
    text          text NOT NULL,
    url           text NOT NULL DEFAULT '',
    identifiers   text[] NOT NULL DEFAULT '{}',
    version_label text,
    deprecated    boolean NOT NULL DEFAULT false,
    fidelity      real NOT NULL DEFAULT 1.0,
    updated       date
);

CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id, ord);
CREATE INDEX IF NOT EXISTS chunks_deprecated_idx ON chunks (deprecated);

-- One vector per chunk; model + dim are stored together and their consistency is checked on read (docs/10 §2.3)
CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id  text PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    model     text NOT NULL,
    dim       int NOT NULL CHECK (dim > 0),
    embedding double precision[] NOT NULL
);

CREATE TABLE IF NOT EXISTS index_snapshots (
    as_of          date PRIMARY KEY,
    built_at       timestamptz NOT NULL DEFAULT now(),
    chunk_total    int NOT NULL DEFAULT 0,
    document_total int NOT NULL DEFAULT 0
);

-- Vector version registry: only one active entry is allowed at a time; see docs/04 §5 for the switch procedure
CREATE TABLE IF NOT EXISTS index_versions (
    key          text PRIMARY KEY,
    embed_model  text NOT NULL,
    dim          int NOT NULL,
    status       text NOT NULL CHECK (status IN ('building', 'active', 'retired')),
    chunk_total  int,
    built_at     timestamptz,
    activated_at timestamptz
);

-- Retrieval audit trail: candidates keeps the rrf/rerank score of each entry, so we can answer "was it missed or misranked"
CREATE TABLE IF NOT EXISTS retrieval_events (
    id           bigserial PRIMARY KEY,
    request_id   text NOT NULL,
    tenant_id    text,
    query_raw    text NOT NULL,
    filters      jsonb NOT NULL DEFAULT '{}'::jsonb,
    per_stage_ms jsonb NOT NULL DEFAULT '{}'::jsonb,
    candidates   jsonb NOT NULL DEFAULT '[]'::jsonb,
    returned     text[] NOT NULL DEFAULT '{}',
    tier         text NOT NULL DEFAULT '',
    vector_state text NOT NULL DEFAULT '',
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS retrieval_events_created_idx ON retrieval_events (created_at DESC);

CREATE TABLE IF NOT EXISTS feedback (
    id         bigserial PRIMARY KEY,
    request_id text NOT NULL,
    rating     smallint NOT NULL CHECK (rating IN (-1, 1)),
    reason_tag text,
    chunk_ids  text[] NOT NULL DEFAULT '{}',
    comment    text,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS feedback_request_idx ON feedback (request_id);
