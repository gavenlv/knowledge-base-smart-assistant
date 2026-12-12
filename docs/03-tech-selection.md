# 03 技术选型与漏洞治理

> 选型标准不是「哪个最强」，而是 **在满足需求的前提下，出问题时的修复路径最短**。
> 因此本文对每个选型都回答三件事：为什么是它、它坏在哪、换掉它的成本。

---

## 1. 选型准则（按权重排序）

| 权重 | 准则 | 判定方法 |
|---|---|---|
| 1 | **可修复性** | 出现高危 CVE 时，我们能否在 SLA 内独立完成升级？升级是否会引起连锁破坏性变更？ |
| 2 | **暴露面小** | 直接依赖数、传递依赖数、是否引入 native 编译、是否引入额外常驻网络服务 |
| 3 | **团队可维护** | 团队是否熟悉；出问题时能否读懂源码；社区/厂商是否有明确安全响应通道 |
| 4 | **能力匹配** | 是否原生支持本项目必需的能力（向量检索、全文检索、流式输出） |
| 5 | **退出成本** | 若必须替换，需要改动多少代码、迁移多少数据 |

**由此推导出的硬性规则**：
- 不为单一功能引入「平台型」框架（LangChain/LlamaIndex/Celery/Redis/向量库）；
- 直接依赖数硬上限 **25 个**，超过需 ADR；
- 依赖必须精确锁版本 + 哈希锁（`uv.lock` / `package-lock.json`），禁止 `^`/`~` 浮动；
- 基础镜像用 digest 锁定，不使用 `latest`；
- 任何新依赖必须回答「它坏了我们怎么修」。

---

## 2. 技术栈总览

```mermaid
flowchart TB
    subgraph 前端
        F1[React 19 + TypeScript]
        F2[Vite 构建 → 静态产物]
        F3[react-markdown + rehype-sanitize<br/>Shiki 代码高亮]
    end
    subgraph 后端
        B1[Python 3.12]
        B2[FastAPI + Uvicorn]
        B3[SQLAlchemy 2.0 Core + asyncpg]
        B4[httpx 调用网关]
        B5[PyJWT + cryptography 验签]
    end
    subgraph 数据
        D1[PostgreSQL 16]
        D2[pgvector 0.8]
        D3[pg_trgm / 全文检索]
    end
    subgraph 运行
        R1[单镜像双入口<br/>api / worker]
        R2[Distroless 非 root]
        R3[OTel → 平台 collector]
    end
    F2 -->|静态托管| B2
    B2 --> B3 --> D1
    B3 --> D2
    B3 --> D3
    B2 --> B4
```

---

## 3. 逐项选型与理由

### 3.1 后端语言与框架

**选定：Python 3.12 + FastAPI + Uvicorn**

| 候选 | 优势 | 劣势 | 判定 |
|---|---|---|---|
| **Python + FastAPI** | AI 生态最完整（解析、评测、视觉）；团队迭代快；类型注解可做静态检查 | 传递依赖相对多；GIL 下限需要靠异步与多进程 | ✅ 选定 |
| Java 25 + Spring Boot + Spring AI | 与公司既有服务标准一致；强类型；企业安全基线成熟 | AI 侧解析/评测生态弱；Spring 依赖树庞大，修复窗口长；迭代节奏慢 | ❌ 备选：若组织强制统一 Java 基线则切此方案，架构其余部分不变 |
| Go + 自研 HTTP | 依赖极少、单二进制、性能好 | AI 生态需大量自研；文档解析能力弱 | ❌ 团队效率代价过高 |
| Node/TypeScript 全栈 | 前后端同语言 | 文档解析与数据处理生态弱于 Python | ❌ |

选择 Python 的理由不是「AI 用 Python」，而是**摄取流水线的复杂度主要在解析与文本处理**（MDX、HTML 宏、代码结构、图片描述），这部分 Python 的成熟度优势明显，而它恰好是本项目最容易出质量问题的地方。

**框架极简化的具体做法**
- 不用 ORM 的模型层，用 **SQLAlchemy 2.0 Core**（`select()` 构造 + `text()` 手写 SQL），省掉 Alembic autogenerate 的隐式行为，迁移脚本手写、可评审；
- 不引入 Pydantic Settings / DI 框架 / 任务队列客户端；
- 路由手写，不用 APIRouter 嵌套超过一层。

### 3.2 数据存储：单库多模

**选定：PostgreSQL 16 + pgvector 0.8**

一个 PostgreSQL 同时承担四种索引：

| 需求 | 实现 | 关键参数 |
|---|---|---|
| 向量召回 | `halfvec(1024)` + HNSW | `m=16, ef_construction=64`，查询期 `hnsw.ef_search=80` |
| 标识符精确召回 | `text[]` 列 + GIN 索引，`identifiers && $1` | 每条 chunk 抽取 `CrashLoopBackOff` / `values.yaml` 这类 token |
| 全文召回 | `tsvector`（`simple` 配置）+ GIN | 不做词干化，避免 `deploying`→`deploy` 破坏标识符 |
| 模糊串召回 | `pg_trgm` GIN | 错误日志片段、近似拼写的配置项 |

**多租户过滤下的召回质量**：带 `WHERE visibility = ANY(...)` 的 HNSW 查询存在「过滤后候选不足」问题。pgvector 0.8 的 `hnsw.iterative_scan = relaxed_order` + `hnsw.max_scan_tuples` 正是为此设计，必须在建库时显式配置，否则私有知识层上线后召回会莫名变差。（详见 04 §4）

**被否决的方案**

| 方案 | 否决理由 |
|---|---|
| Milvus / Qdrant / Weaviate | 多一个需 HA、需备份、需独立权限模型的常驻服务；本规模（<100 万 chunk）无性能必要 |
| Elasticsearch / OpenSearch | JVM + 大依赖树，历史上高危 CVE 多且升级牵涉集群滚动，修复窗口长；且仍需再引入向量能力 |
| 独立缓存（Redis） | 会话与队列都可用 PG 承担，Redis 只带来新的暴露面 |
| 消息队列（Kafka/RabbitMQ） | 摄取是低频批处理，PG 的 `SKIP LOCKED` 队列足够 |

### 3.3 模型接入

**选定：公司大模型网关（OpenAI 兼容）+ 官方 `openai` SDK 指向自定义 `base_url`**

- 只用 1 个传输层客户端，通过配置切换模型名（GPT / DeepSeek / Claude / Gemini 由网关适配）；
- **不引入 LiteLLM**：它本身是一个较重的依赖树，而网关已承担多厂商适配；
- 抽象一个 ~200 行的 `LLMClient`：`chat_stream()` / `chat_json()` / `embed()` / `rerank()`，内含超时、重试、熔断、用量记账、按租户配额；
- 模型分层（成本关键）：

| 用途 | 档位 | 说明 |
|---|---|---|
| 意图分类 / 实体抽取 / 查询改写 | 小模型 | 结构化 JSON 输出，缓存命中率高 |
| 重排序 | 小模型或专用 reranker | 只在候选集上做，输入通过 |
| 文档摘要 / 错误码抽取 / 图片描述 | 中档模型 | 离线批量，可并发、可降级 |
| 最终回答（尤其排障） | 强模型 | 唯一值得花大钱的地方 |

- **嵌入模型**：通过网关 `/embeddings`，选定后**维度与模型名一起写入索引版本**（见 04 §5）。候选为 `bge-m3`（中文与代码混合场景强）或 `text-embedding-3-large`，最终以 §6 的评测结果定。

### 3.4 前端

**选定：React 19 + TypeScript + Vite，静态产物由 API 进程直接托管**

| 决策 | 理由 |
|---|---|
| 不用 Next.js / SSR | 本项目无 SEO 需求，SSR 引入 Node 运行时与更大的依赖面；首屏性能用预渲染骨架即可 |
| 不引入 UI 组件库全家桶 | 直接依赖数不可控；用少量无样式 primitives（如 Radix 的 Dialog/Tooltip）+ 自写样式 |
| 样式用原生 CSS 变量 + 少量工具类 | 避免 Tailwind 之外的 CSS-in-JS 运行时依赖；同时便于实现整页明暗主题切换 |
| Markdown 渲染 `react-markdown` + `remark-gfm` + **`rehype-sanitize`** | 模型输出与文档内容都是不可信输入，**必须**经过 sanitize；react-markdown 不产生 `innerHTML`，天然规避 XSS 主路径 |
| 代码高亮 `shiki`（构建期） | 不引入运行时 eval；主题在构建时确定 |
| 流式消费 | 用 `fetch` + `ReadableStream` 手动解析 SSE（需要 POST + Authorization 头，`EventSource` 不支持） |

**关键安全点**：前端的信任边界在「模型输出」和「检索到的文档片段」。两者都按不可信 HTML/Markdown 处理，禁止链接 `javascript:` 协议（sanitize schema 白名单），外链加 `rel="noopener noreferrer"`。

### 3.5 运行时与交付

| 项 | 选定 | 理由 |
|---|---|---|
| 镜像 | 多阶段构建，运行阶段 `python:3.12-slim` 自建最小层（或 distroless） | 无 shell、无包管理器；前端产物在构建阶段注入 |
| 用户 | 非 root（`10001`），只读根文件系统 | 满足平台准入策略 |
| 进程模型 | `uvicorn --workers N`（API）；`worker` 为一次性任务 | 不做自研调度器 |
| 定时 | 平台 CronJob 调 `worker ingest` / `worker eval` | 不引入 APScheduler/Celery Beat |
| 队列 | PG 表 + `SELECT ... FOR UPDATE SKIP LOCKED` | 无额外中间件 |
| 迁移 | 独立 `migrate` Job，纯 SQL 脚本 + 版本表 | 不用 Alembic autogenerate，脚本可评审 |
| 可观测 | OpenTelemetry SDK（OTLP）→ 平台 collector | 复用平台既有链路，不引入额外后端 |

### 3.6 开发与质量工具

| 目的 | 工具 | 说明 |
|---|---|---|
| 格式化/lint | `ruff` | 一个工具替代 flake8+isort+black |
| 类型检查 | `mypy --strict` | 生产代码全量 ；第三方库缺类型用 `types-*` 或局部队注 |
| 单测 | `pytest` + `httpx.ASGITransport` | 不起真服务 |
| 集成测试 | `pytest` + 一次性 PG（容器） | 覆盖向量/FTS/RLS 真实行为 |
| 契约测试 | 检索结果结构快照 | 防止检索契约悄悄变形 |
| 安全静态扫描 | `semgrep`（规则集）+ `bandit`（仅高风险规则） | CI 阻断高危 |
| 依赖漏洞 | `pip-audit`（Python）+ `npm audit`（前端）+ `Trivy`（镜像与 SBOM） | 三道闸门 |
| 密钥扫描 | `gitleaks`（CI）+ 运行时摄取闸门（自研规则复用） | 双重防护 |
| SBOM | CycloneDX（Python 与 npm 各一份） | 随镜像归档，供安全团队审计 |

---

## 4. 依赖预算（直接依赖清单与上限）

目标：Python 侧直接依赖 ≤ 20，前端 ≤ 12。

**Python（预计 16 个）**

| 依赖 | 用途 | 不可替代性 | 若出高危漏洞的修复路径 |
|---|---|---|---|
| `fastapi` | HTTP 框架 | 低（可退到 Starlette 裸写） | 通常随 `starlette` 升级；破坏性小 |
| `uvicorn` | ASGI 服务器 | 低（可换 `granian`/`hypercorn`） | 直接升级 |
| `pydantic` | 请求/响应校验 | 中 | 升级；锁定 v2 |
| `sqlalchemy` | SQL 构造与连接池 | 中（可退到 `asyncpg` 裸 SQL） | 升级；只影响 DAO 层 |
| `asyncpg` | PG 驱动 | 中（可换 `psycopg3`） | 升级或换驱动，改动集中在连接层 |
| `httpx` | 出站 HTTP（网关/GitHub/Confluence） | 低 | 升级 |
| `openai` | 网关客户端 | 低（可直接用 `httpx` 手写） | 升级；或退化为手写客户端 |
| `pyjwt` | 令牌验签 | 中 | 升级；算法白名单固定为 `RS256` |
| `cryptography` | JWKS/RSA | 中 | 升级（关注 OpenSSL 关联 CVE） |
| `markdown-it-py` | MD 解析 | 中 | 升级或换 `mistune` |
| `beautifulsoup4`+`lxml` | HTML（Confluence）解析 | 中 | 升级；`lxml` 需注意 native 漏洞 |
| `pyyaml` | YAML 清单解析 | 低 | 升级；只用 `safe_load` |
| `pillow` | 图片元信息/尺寸（非必需可裁剪） | 低 | 升级；若不需处理图片可移除 |
| `orjson` | 快速 JSON | 低（标准库够用时可移除） | 升级或回退 `json` |
| `structlog` | 结构化日志 | 低 | 升级或回退标准库 |
| `opentelemetry-sdk` | 可观测 | 低 | 升级；缺失不影响功能 |

> `markdown-it-py` 之外**不引入**任何 LangChain/LlamaIndex/向量库客户端/调度器/模板引擎。

**前端（预计 8 个）**：`react`、`react-dom`、`vite`、`typescript`、`react-markdown`、`remark-gfm`、`rehype-sanitize`、`shiki`。

---

## 5. 漏洞治理机制（这是选型的一部分，不是附属流程）

### 5.1 闸门位置

```mermaid
flowchart LR
    P[提交 PR] --> S1[密钥扫描 gitleaks]
    S1 --> S2[SAST semgrep]
    S2 --> S3[依赖扫描 pip-audit / npm audit]
    S3 --> S4[单测 + 集成测试 + 检索契约测试]
    S4 --> S5[黄金集回归<br/>指标低于基线则阻断]
    S5 --> M[构建镜像]
    M --> S6[镜像扫描 Trivy<br/>含 SBOM 生成]
    S6 --> S7[平台安全扫描<br/>平台既有能力]
    S7 --> D[发布]
```

### 5.2 修复 SLA

| 严重度 | 条件 | 修复时限 | 手段 |
|---|---|---|---|
| Critical | 可远程利用、无鉴权、在调用路径上 | 24 小时内 | 优先升级；不可升级则关闭相关功能入口（配置开关） |
| High | 需特定条件利用 | 7 天 | 升级；或加输入校验/网络策略缓解 |
| Medium | 需本地或高权限前置 | 30 天 | 随常规版本升级 |
| Low | 理论风险 | 季度清理 | 批量升级 |

**「可快速修复」的工程保障**（这才是选型真正的落点）：
1. **依赖精确锁定 + 单一升级入口**：Python 用 `uv`（锁文件带哈希），前端用 `npm ci`；升级只需改锁文件并跑回归。
2. **功能开关兜底**：把「调用外部模型的每个能力」做成可关闭开关（rerank、图片描述、摘要）。高危漏洞落在某依赖上且无法及时升级时，可通过开关下线该能力而不下线整个产品。
3. **适配层隔离**：DB 访问收敛到 DAO 层、模型访问收敛到 `LLMClient`、解析收敛到 `parsers/`。这三个目录是唯一可能被替换的技术依赖接触面。
4. **回归基线**：黄金集（50–200 条真实问题）在 CI 中跑，任何依赖升级都要过这道门，避免「为了修漏洞引入功能回归」。
5. **SBOM 归档**：每个镜像的 CycloneDX 制品随版本保存，安全团队可随时做全局 CVE 影响面排查（「这个 CVE 我们哪些版本受影响」能在分钟内回答）。

### 5.3 明确排除的技术（及其风险原因）

| 排除项 | 原因 |
|---|---|
| LangChain / LlamaIndex | 传递依赖数十个、破坏性变更频繁、CVE 牵连面广，且核心能力（分块、检索、编排）我们自己写的代码量并不大 |
| JVM 系全文检索 / 向量库 | 见 3.2 |
| `pickle` / `torch.load` 等反序列化 | 反序列化即代码执行；本项目全程只用 JSON 与纯文本 |
| 运行时 `eval` / 动态加载插件 | 同上；插件化需求通过配置表实现，不加载第三方代码 |
| 前端 `dangerouslySetInnerHTML` | XSS 主路径；全部走 `react-markdown` + sanitize |
| 自签 JWT / 自研加密 | 使用平台 SSO + 成熟库的标准算法 |

---

## 6. 决策记录（ADR 摘要）

| ID | 决策 | 备选 | 理由（一句话） | 可逆性 |
|---|---|---|---|---|
| ADR-001 | PostgreSQL 单库承担向量+全文+关系 | Milvus/Qdrant + ES | 组件数从 4 降到 1，规模足够 | 中（检索层已抽象，可替换） |
| ADR-002 | 自研薄 RAG 编排，不用框架 | LangChain / LlamaIndex | 依赖面与升级风险不可控 | 高 |
| ADR-003 | 单镜像双入口（api/worker） | 两个独立服务 | 消除摄取/问答侧的 schema 与代码漂移 | 高 |
| ADR-004 | 平台 CronJob 定时，PG 做队列 | Celery + Redis + Beat | 少两个中间件 | 高 |
| ADR-005 | 索引按 embedding 模型版本分表 | 单表原地重建 | 换模型零停机、可回滚 | 高 |
| ADR-006 | 可见性在 SQL 层过滤 + RLS 兜底 | 应用层过滤 | 安全边界下移，防越权 | 低（需重构检索 SQL） |
| ADR-007 | 不索引全量业务代码，按白名单筛选 | 全量索引 | 信噪比与密钥风险 | 高（改配置即可扩范围） |
| ADR-008 | 嵌入模型最终由评测决定 | 先定厂商 | 避免被单一厂商绑定 | 高 |
| ADR-009 | React + Vite 静态托管，不用 SSR | Next.js | 无 SEO 需求，少一个运行时 | 中 |
| ADR-010 | 前端 Markdown 强制 sanitize | 信任模型输出 | XSS 红线 | 低（不可放宽） |

---

## 7. 选型的已知代价（诚实记录）

1. **PG 单库是规模上限**：当 chunk 数进入「千万级」或并发检索达到数百 QPS 时，HNSW 的内存与重建成本会成为瓶颈。缓解：按租户/版本分区、`halfvec` 降内存、把公共库与私有库拆实例。触发条件写进 08 的容量看板。
2. **PG 队列不适合高频任务**：若未来做到「每次提交即摄取」（而非每日），`SKIP LOCKED` 的轮询开销会显现。届时再引入轻量队列，属于有依据的演化。
3. **不做 ORM 模型层的代价**：手写 SQL 更啰嗦，需要更强的 code review 纪律；换来的是执行计划可控（这对检索性能是决定性的）。
4. **Python 的类型安全弱于 Java**：靠 `mypy --strict` + 集成测试兜。DAO 层与 `LLMClient` 是重点覆盖区。
