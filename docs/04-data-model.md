# 04 数据模型与检索契约

> 数据模型是本项目最需要一次做对的部分：一旦 chunk 结构定型，提示词、检索、评测、报告全部依赖它。
> 因此本文把「表结构」和「检索契约」写在一起——它们是一份契约的两面。

---

## 1. 实体关系

```mermaid
erDiagram
    sources ||--o{ documents : "同步来源"
    sources ||--|| source_sync_state : "增量游标"
    documents ||--o{ sections : "章节树"
    sections ||--o{ chunks : "切分单元"
    chunks ||--o{ chunk_embeddings : "向量(按模型版本分表)"
    documents ||--o{ error_codes : "错误码索引"
    documents ||--o{ doc_relations : "替代/引用关系"
    conversations ||--o{ messages : "对话"
    messages ||--o{ feedback : "反馈"
    messages ||--|| retrieval_events : "检索留痕"
    ingest_runs ||--o{ ingest_failures : "失败明细"
```

---

## 2. 核心表 DDL

### 2.1 来源与游标

```sql
CREATE TABLE sources (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    kind          text NOT NULL CHECK (kind IN ('github','confluence','ticket')),
    name          text NOT NULL,
    scope         text NOT NULL CHECK (scope IN ('public','tenant')),
    tenant_id     text,                         -- scope='tenant' 时必填
    config        jsonb NOT NULL,               -- repos/include/exclude/branch/labels 等
    enabled       boolean NOT NULL DEFAULT true,
    created_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (kind, name)
);

-- 增量游标：GitHub 存 last_commit_sha；Confluence 存 last_sync_time + 页面版本
CREATE TABLE source_sync_state (
    source_id       uuid PRIMARY KEY REFERENCES sources(id) ON DELETE CASCADE,
    checkpoint      jsonb NOT NULL DEFAULT '{}',
    last_success_at timestamptz,
    last_error      text
);
```

### 2.2 文档与章节

```sql
CREATE TABLE documents (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id       uuid NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    external_id     text NOT NULL,              -- repo:path@branch / confluence:pageId
    path            text NOT NULL,
    title           text NOT NULL,
    doc_type        text NOT NULL,              -- md | mdx | html | code | image | yaml
    url             text NOT NULL,              -- 稳定深链（含 commit sha / page version）
    commit_sha      text,
    version_label   text,                       -- 从路径/front-matter 抽取的平台版本，如 v2.3
    lang            text,                       -- zh | en | mixed
    front_matter    jsonb NOT NULL DEFAULT '{}',
    content_hash    text NOT NULL,              -- 规范化后正文的 sha256
    status          text NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active','deprecated','deleted')),
    deprecated_reason text,
    deprecated_detected_by text,                -- front_matter | path | banner | manual | link_check
    superseded_by   uuid REFERENCES documents(id),
    scope           text NOT NULL CHECK (scope IN ('public','tenant')),
    tenant_id       text,
    indexed_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (source_id, external_id)
);
CREATE INDEX ON documents (path);
CREATE INDEX ON documents (status, scope);
```

### 2.3 章节与 chunk（分层：章节用于上下文，chunk 用于召回）

```sql
CREATE TABLE sections (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id  uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_id    uuid REFERENCES sections(id) ON DELETE CASCADE,
    ord          int  NOT NULL,
    heading_path text[] NOT NULL,      -- {'部署','Helm','values.yaml'}
    heading_level int NOT NULL,
    body         text NOT NULL,        -- 该章节完整正文（不含子章节）
    token_count  int NOT NULL,
    content_hash text NOT NULL
);
CREATE INDEX ON sections (document_id, ord);

CREATE TABLE chunks (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    section_id   uuid NOT NULL REFERENCES sections(id) ON DELETE CASCADE,
    document_id  uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    kind         text NOT NULL
                 CHECK (kind IN ('prose','code','table','config','summary','image_desc')),
    ord          int NOT NULL,
    text         text NOT NULL,           -- 展示与拼上下文用（含标题路径前缀）
    embed_text   text NOT NULL,           -- 实际送去嵌入的文本（可能附加字段名/错误码）
    token_count  int NOT NULL,
    -- 检索用索引列
    ts           tsvector NOT NULL,
    identifiers  text[] NOT NULL DEFAULT '{}',
    -- 可见性（冗余，避免检索期 JOIN 过滤）
    scope        text NOT NULL CHECK (scope IN ('public','tenant')),
    tenant_id    text,
    status       text NOT NULL DEFAULT 'active'
                 CHECK (status IN ('active','deprecated','superseded')),
    valid_from   timestamptz NOT NULL DEFAULT now(),
    valid_to     timestamptz,
    content_hash text NOT NULL,
    metadata     jsonb NOT NULL DEFAULT '{}'   -- language, symbol, line_start, err_codes...
)
PARTITION BY LIST (scope);

CREATE TABLE chunks_public  PARTITION OF chunks FOR VALUES IN ('public');
CREATE TABLE chunks_tenant  PARTITION OF chunks FOR VALUES IN ('tenant');

CREATE INDEX ON chunks_public USING gin (ts);
CREATE INDEX ON chunks_public USING gin (identifiers);
CREATE INDEX ON chunks_public USING gin (text gin_trgm_ops);
CREATE INDEX ON chunks_public (document_id, status);
-- chunks_tenant 同结构，另加 (tenant_id, status) B-Tree
CREATE INDEX ON chunks_tenant (tenant_id, status);
```

> **为什么按 `scope` 分区而不是按 `tenant_id` 分区**：公共知识是所有租户共享、无过滤条件的查询——这是流量主路径，必须走「无过滤的 HNSW 扫描」才能保证召回与延迟。租户私有内容量小且有过滤，单独放一个分区即可，即使退化到 seq scan 也能接受。用分区把「有无过滤」这条物理差异表达出来，比在同一张表上靠谓词选择性更重要。

### 2.4 向量：按 embedding 模型版本独立分表

```sql
-- 每个模型版本一张表，列维度随模型而定；表名由配置映射，不硬编码在 SQL 里
CREATE TABLE emb_v1 (
    chunk_id  uuid PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    embedding halfvec(1024) NOT NULL
);
CREATE INDEX emb_v1_hnsw ON emb_v1
    USING hnsw (embedding halfvec_l2_ops)
    WITH (m = 16, ef_construction = 64);

-- 版本登记
CREATE TABLE index_versions (
    key          text PRIMARY KEY,           -- v1 / v2
    embed_model  text NOT NULL,
    dim          int  NOT NULL,
    table_name   text NOT NULL,
    status       text NOT NULL CHECK (status IN ('building','active','retired')),
    chunk_total  int,
    built_at     timestamptz,
    activated_at timestamptz
);
```

**为什么拆表而不是加一列**：换嵌入模型意味着「全部向量作废」。拆表让切换变成「建新表 → 回填 → 改一个配置项」，旧的保留即可回滚，最终 `DROP TABLE` 瞬间释放磁盘（不产生 `DELETE` 造成的膨胀）。代价是需要额外一张表和一段配置映射，可接受。

### 2.5 错误码目录（排障入口）

```sql
CREATE TABLE error_codes (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    code          text NOT NULL,            -- 原始形态，如 ERR_BUILD_1042
    normalized    text NOT NULL,            -- 去除大小写/分隔符，用于精确匹配
    meaning       text,
    category      text,                     -- build | runtime | network | quota | auth
    document_id   uuid REFERENCES documents(id) ON DELETE SET NULL,
    chunk_ids     uuid[] NOT NULL DEFAULT '{}',
    first_seen_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (normalized, document_id)
);
CREATE INDEX ON error_codes (normalized);
```

这张表是从「文档/代码」里正则抽取 + LLM 归纳出来的。它的作用是让排障问题的**第一跳不依赖向量相似度**：用户贴出 `ERR_BUILD_1042`，系统直接命中确定的文档与代码位置，再围绕它补检索。这是排障准确率的关键。

### 2.6 会话、消息、反馈、检索留痕

```sql
CREATE TABLE conversations (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id  text NOT NULL,
    user_id    text NOT NULL,
    title      text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON conversations (tenant_id, updated_at DESC);

CREATE TABLE messages (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            text NOT NULL CHECK (role IN ('user','assistant')),
    content         text NOT NULL,
    citations       jsonb NOT NULL DEFAULT '[]',
    intent          text,
    confidence      real,
    model           text,
    degraded        boolean NOT NULL DEFAULT false,
    tokens_in       int, tokens_out int,
    latency_ms      int,
    created_at      timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON messages (conversation_id, created_at);

CREATE TABLE feedback (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    message_id      uuid NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    rating          smallint NOT NULL CHECK (rating IN (-1, 1)),
    reason_tag      text,        -- wrong_answer | outdated | too_vague | not_found | other
    bad_citations   uuid[] NOT NULL DEFAULT '{}',
    comment         text,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE retrieval_events (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    message_id      uuid NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    query_raw       text NOT NULL,
    query_rewritten text,
    filters         jsonb NOT NULL DEFAULT '{}',
    per_stage_ms    jsonb NOT NULL DEFAULT '{}',
    candidates      jsonb NOT NULL,   -- [{chunk_id, ranks:{vec:1,ide:3,trgm:7}, rrf, rerank}]
    returned        uuid[] NOT NULL
);
```

`retrieval_events.candidates` 保留每路的排名，是后续调参与归因的唯一依据：当一条负反馈进来，我们能回答「是召回没捞到，还是捞到了但排序错了，还是排序对了但模型没用」。

### 2.7 任务与审计

```sql
CREATE TABLE ingest_runs (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id  uuid REFERENCES sources(id) ON DELETE CASCADE,
    trigger    text NOT NULL,               -- cron | webhook | manual
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    status     text NOT NULL DEFAULT 'running' CHECK (status IN ('running','ok','partial','failed')),
    stats      jsonb NOT NULL DEFAULT '{}'  -- added/updated/deleted/skipped/tokens/embed_cost
);

CREATE TABLE ingest_failures (
    id        bigserial PRIMARY KEY,
    run_id    uuid REFERENCES ingest_runs(id) ON DELETE CASCADE,
    external_id text NOT NULL,
    error     text NOT NULL,
    attempts  int NOT NULL DEFAULT 1,
    resolved  boolean NOT NULL DEFAULT false
);

CREATE TABLE job_queue (            -- 轻量队列，替代 Redis/Celery
    id          bigserial PRIMARY KEY,
    kind        text NOT NULL,
    payload     jsonb NOT NULL,
    run_after   timestamptz NOT NULL DEFAULT now(),
    locked_at   timestamptz,
    locked_by   text,
    attempts    int NOT NULL DEFAULT 0,
    done_at     timestamptz
);
CREATE INDEX ON job_queue (run_after) WHERE done_at IS NULL;
```

消费方式是标准写法，不引入任何队列组件：

```sql
-- worker 取任务
WITH picked AS (
    SELECT id FROM job_queue
    WHERE done_at IS NULL AND run_after <= now()
      AND (locked_at IS NULL OR locked_at < now() - interval '30 minutes')
    ORDER BY run_after
    LIMIT 10
    FOR UPDATE SKIP LOCKED
)
UPDATE job_queue q SET locked_at = now(), locked_by = $1
FROM picked WHERE q.id = picked.id
RETURNING q.*;
```

---

## 3. 可见性模型

三层可见性，全部在 SQL 谓词里落地：

| 层 | 数据 | 可见范围 | 检索谓词 |
|---|---|---|---|
| L0 公共 | 平台文档、公共代码、架构图 | 所有租户 | `scope='public'`（无租户过滤） |
| L1 租户私有 | 租户挂载的仓库/文档 | 仅该租户 | `scope='tenant' AND tenant_id = :tid` |
| L2 部门共享 | 部门级内部约定（可选） | 同部门租户 | `scope='tenant' AND tenant_id = ANY(:allowed)` |

- `:tid` **只能**来自已验签的接入令牌，绝不接受请求体或查询参数传入（否则可越权）。
- 兜底：在 `chunks` 上启用 RLS，`SET LOCAL app.tenant_id` 由连接池在事务开始时注入；即使某条 SQL 忘写谓词，行级策略也会拦下。
- 私有内容与公共内容**分路检索、分别召回后再融合**，而不是合并后过滤——理由见 §2.3 的分区说明。

---

## 4. 混合检索的 SQL 形状

四路召回（公共向量 / 租户向量 / 标识符 / 模糊串）用一次 CTE 完成（伪代码，参数化）：

```sql
WITH q AS (
    SELECT $1::halfvec(1024) AS vec, $2::text[] AS idents, $3::text AS raw
),
vec AS (  -- 语义召回：公共分区无过滤，走 HNSW
    SELECT c.id, row_number() OVER (ORDER BY e.embedding <-> q.vec) AS rnk
    FROM emb_v1 e JOIN chunks_public c ON c.id = e.chunk_id, q
    WHERE c.status = 'active'
    ORDER BY e.embedding <-> q.vec
    LIMIT 50
),
vec_t AS ( -- 语义召回的租户分区（带过滤，迭代扫描兜底）
    SELECT c.id, row_number() OVER (ORDER BY e.embedding <-> q.vec) AS rnk
    FROM emb_v1 e JOIN chunks_tenant c ON c.id = e.chunk_id, q
    WHERE c.status = 'active' AND c.tenant_id = $4
    ORDER BY e.embedding <-> q.vec
    LIMIT 20
),
ide AS (  -- 标识符精确召回
    SELECT c.id, row_number() OVER (ORDER BY cardinality(c.identifiers & q.idents) DESC) AS rnk
    FROM chunks_public c, q
    WHERE c.status='active' AND c.identifiers && q.idents
    LIMIT 50
),
trgm AS ( -- 模糊串召回（错误片段、近似拼写）
    SELECT c.id, row_number() OVER (ORDER BY similarity(c.text, q.raw) DESC) AS rnk
    FROM chunks_public c, q
    WHERE c.status='active' AND c.text % q.raw
    LIMIT 30
)
SELECT id,
       SUM(1.0 / (60 + rnk)) AS rrf_score   -- RRF, k=60
FROM (SELECT * FROM vec UNION ALL SELECT * FROM vec_t
      UNION ALL SELECT * FROM ide UNION ALL SELECT * FROM trgm) u
GROUP BY id
ORDER BY rrf_score DESC
LIMIT 30;
```

**为什么用 RRF 而不是加权分数**：三路的分数量纲完全不同（余弦距离、集合重合度、trigram 相似度），归一化后加权需要持续调参且对分布漂移敏感。RRF 只用排名，无需校准，在异构信号融合上稳健得多——这是本设计里少数「用简单方法换稳定性」的地方。

**必须配置的 pgvector 参数**（写入连接初始化语句）：

```sql
SET hnsw.ef_search = 80;
SET hnsw.iterative_scan = relaxed_order;   -- 过滤场景下保证候选数量
SET hnsw.max_scan_tuples = 20000;
```

**加了一层保险的健康检查**：定期对固定查询跑「ANN 结果 vs 精确 seq scan 结果」对比，召回率低于阈值即告警。HNSW 是近似索引，出问题往往是静默的。

---

## 5. 索引版本切换流程（换 embedding 模型 / 重建）

```mermaid
stateDiagram-v2
    [*] --> building: 建 emb_v2 + HNSW
    building --> dual: 回填历史 chunk（分批，限速）
    dual --> active: 离线评测通过（召回对比 ≥ 基线）
    active --> retired: 观察 7 天无异常
    retired --> [*]: DROP TABLE 释放空间
    dual --> failed: 评测不达标
    failed --> [*]: DROP 新表，保持 v1
```

- `config.embed.active_version` 是唯一的切换开关，API 进程热读（每 30 秒刷新）；
- `building` 与 `dual` 阶段**不阻塞线上服务**，v1 继续提供检索；
- 回填按 `chunk_id` 分页限速，避免占满 PG IO 影响线上；
- 回滚只需把配置指回 v1。

---

## 6. 检索契约（服务间与前后端共享）

### 6.1 检索请求

```json
{
  "query": "Pod 一直 CrashLoopBackOff，日志里是 OOMKilled",
  "tenant_id": "t-8f2c",
  "filters": {
    "version_label": ["v2.3", "v2.4"],
    "doc_type": ["md", "mdx", "yaml"],
    "include_deprecated": false,
    "path_prefix": ["docs/deploy/"]
  },
  "top_k": 30
}
```

### 6.2 检索响应（内部结构，未截断）

```json
{
  "items": [
    {
      "chunk_id": "…",
      "doc": {
        "title": "资源规格与 OOM 排查",
        "path": "docs/deploy/resources.mdx",
        "url": "https://github.xxx/…/blob/9f2c1a/docs/deploy/resources.mdx#L40-L88",
        "version_label": "v2.3",
        "deprecated": false
      },
      "heading_path": ["部署", "资源规格", "OOM 排查"],
      "kind": "prose",
      "text": "…",
      "parent_context": "…",       // 所属章节全文，供模型理解上下文
      "scores": { "vec_rank": 1, "ident_rank": 4, "trgm_rank": null, "rrf": 0.048, "rerank": 0.87 },
      "flags": []
    }
  ],
  "stats": { "candidates": 137, "returned": 8, "took_ms": 286, "index_version": "v1" }
}
```

### 6.3 引用对象（对前端）

```json
{
  "n": 1,
  "title": "资源规格与 OOM 排查",
  "url": "https://github.xxx/…/blob/9f2c1a/docs/deploy/resources.mdx#L40-L88",
  "source": "github",
  "locator": "docs/deploy/resources.mdx#L40-L88",
  "version_label": "v2.3",
  "deprecated": false,
  "snippet": "当容器内存超过 limits.memory 时…"
}
```

契约的三条硬规则：
1. **`url` 必须带 commit sha**。否则文档一改，引用就指向了与答案不一致的内容——这是「可信引用」的底线。
2. **`deprecated=true` 的引用必须在前端显式标注**，并附 `superseded_by` 链接。
3. **`parent_context` 与 `text` 分离**：召回用小块，喂模型用父章节，避免为了精确检索把上下文切碎。

> **实现映射（与代码同步）**
>
> - [support_assistant/store/schema.sql](../support_assistant/store/schema.sql) 是 §2 的可执行子集：表名与字段语义一致；主键使用摄取产物的 text id（`path#order-hash`）以避免本地再引一层 uuid 映射；向量列用 `double precision[]`，保持「psycopg 可选、pgvector 可选」。
> - [support_assistant/api.py](../support_assistant/api.py) 实现 §6：`POST /v1/search`、`POST /v1/ask`、`GET /v1/documents`、`POST /v1/feedback`、`GET /healthz`；错误统一为 `{"error": {"code", "message"}}`。
> - §4 的四路召回在本地实现为内存线性扫描（`SearchIndex.recall`），名次与 RRF 语义和 SQL 形状一一对应；接 pgvector 时替换这一层实现，上层契约不变。

---

## 7. 容量与估算（用于验证单库方案可行）

| 项 | 估算 | 说明 |
|---|---|---|
| 文档数 | 2千–1万 篇 | 平台文档 + Confluence 页面 |
| 章节数 | 5万–25万 | 平均每篇 10–25 个章节 |
| chunk 数 | 15万–60万 | 平均每章节 2–3 个 chunk |
| 向量存储 | 60万 × 1024 × 2B ≈ **1.2 GB** | `halfvec` |
| HNSW 索引 | ≈ 1.5–2.5 GB | 与 M 相关，常驻内存 |
| 文本与索引 | ≈ 3–5 GB | 含 tsvector 与 GIN |
| 单查询延迟 | 检索 200–400 ms（P95） | 四路召回并行 + RRF + rerank |

结论：**单实例 PostgreSQL（16 GiB 内存 / 200 GB 磁盘）足以支撑**，无需专用向量库。触发扩容的信号写入 08 的看板（chunk > 200 万、检索 QPS > 50、PG 内存使用率持续 > 80%）。

---

## 8. 数据保留与合规

| 数据 | 保留期 | 理由 |
|---|---|---|
| `messages` / `retrieval_events` | 90 天（可配） | 满足质量分析，避免长期留存用户内容 |
| `feedback` | 长期（去标识化） | 作为评测资产 |
| `ingest_failures` | 30 天 | 排障用 |
| 原始文档内容 | 不落库（只存 chunk 文本） | 源头是权威，避免副本与源头不一致 |
| 索引产物 | 与文档同生命周期 | 删除即 tombstone + 物理清理 |

用户可请求删除自己的会话记录；删除接口同时清理 `retrieval_events` 与 `feedback` 中的关联内容（`feedback.comment` 置空但保留评分用于统计）。
