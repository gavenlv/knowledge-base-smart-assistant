-- 支持助手：PostgreSQL 存储 schema
--
-- 这是 docs/04 §2 的可执行子集：字段语义一致，主键改用摄取产物里的 text id
-- （形如 corpus/docs/deploy/x.mdx#3-9f2c1a4b），避免在本地实现里再引一层 uuid 映射。
-- 生产落地时按 docs/04 §2 的 uuid + 分区版本替换，表名与列含义保持不变。
--
-- 约定：
--   * 所有 DDL 都是 IF NOT EXISTS，可重复执行（启动时由 PgStore.init_schema 执行）
--   * 向量列使用 double precision[]，不强依赖 pgvector；需要 HNSW 时另建 halfvec 表
--   * 语句之间用分号分隔，存储层按分号逐条执行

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

-- 每个 chunk 一条向量；model + dim 一起存，读取时校验一致性（docs/10 §2.3）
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

-- 向量版本登记：同一时刻只允许一个 active，切换流程见 docs/04 §5
CREATE TABLE IF NOT EXISTS index_versions (
    key          text PRIMARY KEY,
    embed_model  text NOT NULL,
    dim          int NOT NULL,
    status       text NOT NULL CHECK (status IN ('building', 'active', 'retired')),
    chunk_total  int,
    built_at     timestamptz,
    activated_at timestamptz
);

-- 检索留痕：candidates 保留每条的 rrf/rerank 分数，用于回答「是没捞到还是排错了」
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
