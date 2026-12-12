# 02 总体架构

> 架构目标：**一个镜像、一个数据库、两个进程角色**。
> 任何需要新增一个中间件才能实现的能力，都要先在 ADR 里论证（见 03）。

---

## 1. 设计原则

| 原则 | 具体含义 | 反面案例（本设计刻意规避） |
|---|---|---|
| 有界依赖 | 运行时只有 API 进程、Worker 进程、PostgreSQL 三者 | 引入向量库 + 消息队列 + 缓存 + 调度器四件套 |
| 单库多模 | 关系数据、向量、全文、标识符索引全部在 PostgreSQL | 向量存一份、元数据存一份、全文存一份，一致性靠应用维护 |
| 内容即数据，不是指令 | 检索到的文档/代码一律按不可信数据处理 | 把文档内容直接拼进 system prompt |
| 可见性下推到查询 | 租户过滤是 SQL 谓词，不是检索后的 Python 过滤 | 先查 top-50 再按租户筛，导致私有内容命中率崩塌 |
| 降级优于失败 | 模型不可用时返回检索结果与引用，明确说明「仅检索」 | 网关 500 直接给用户一个错误页 |
| 可回滚的索引 | 索引按 embedding 模型版本分表，切换靠别名/视图 | 换模型必须原地重建，失败即全线不可用 |
| 冷热分离的预算 | 分类、改写、rerank 用小模型；只有最终回答用强模型 | 一句话也用最强模型 → 成本不可控 |

---

## 2. 系统上下文

```mermaid
flowchart TB
    subgraph 租户侧
        U1[租户工程师<br/>浏览器]
    end

    subgraph 平台侧
        SSO[平台 SSO / OIDC]
        PAAS[app.xxx 部署平台<br/>构建·扫描·发布·运维]
        GW[公司大模型网关<br/>OpenAI Compatible]
        CRON[平台定时工作负载<br/>CronJob]
    end

    subgraph 内部知识源
        GH[内部 GitHub<br/>MD·MDX·Chart·CRD·流水线模板]
        CF[Confluence<br/>页面树·附件]
        TICKET[工单系统<br/>二期]
    end

    subgraph 本应用 support-assistant
        API[API 进程<br/>问答·反馈·管理]
        WK[Worker 进程<br/>摄取·索引·评测·报告]
        PG[(PostgreSQL 16<br/>pgvector + pg_trgm + FTS)]
    end

    U1 -->|HTTPS| API
    API -->|校验令牌| SSO
    API -->|对话·反馈| U1
    GW -->|模型调用| API
    GW -->|模型调用| WK
    GH -->|只读 API / Webhook| WK
    CF -->|只读 REST API| WK
    TICKET -.->|二期读取| WK
    API --> PG
    WK --> PG
    CRON -->|触发增量摄取| WK
    PAAS -->|部署·托管| API
    PAAS -->|部署·托管| WK
```

**关键点**：API 与 Worker 是**同一个镜像的两个入口**（`python -m app api` / `python -m app worker`）。这不是为了省事，而是为了保证「问答侧看到的 chunk 结构」与「摄取侧写入的结构」永远来自同一份代码，避免版本漂移。Worker 不做常驻服务，按任务启动、做完退出。

---

## 3. 容器视图（组件职责）

```mermaid
flowchart LR
    subgraph API 进程
        direction TB
        A1[Auth 中间件<br/>OIDC 校验·租户解析]
        A2[Chat 编排器]
        A3[检索服务]
        A4[反馈服务]
        A5[管理台 API]
        A1 --> A2 --> A3
        A1 --> A4
        A1 --> A5
    end

    subgraph 检索服务内部
        direction TB
        R1[查询理解<br/>意图·实体·版本]
        R2[四路召回<br/>向量 / 标识符 / 关键词 / 模糊串]
        R3[RRF 融合]
        R4[重排序]
        R5[上下文组装<br/>去重·预算·引用槽]
        R1 --> R2 --> R3 --> R4 --> R5
    end

    subgraph Worker 进程
        direction TB
        W1[源同步<br/>GitHub·Confluence]
        W2[解析与规范化<br/>MD/MDX·HTML]
        W3[分块]
        W4[富化<br/>摘要·错误码·图片描述]
        W5[嵌入与写库]
        W6[评测与报告]
        W1 --> W2 --> W3 --> W4 --> W5
    end

    A2 -->|SSE| CLIENT[前端 React]
    A3 --> PG[(PostgreSQL)]
    A2 --> GW[模型网关]
    W5 --> PG
    W6 --> PG
```

| 组件 | 职责 | 不做什么 |
|---|---|---|
| Auth 中间件 | 校验 OIDC 接入令牌，解析 `tenant_id` / `dept_id` / 角色，注入请求上下文 | 不签发令牌、不管用户生命周期 |
| Chat 编排器 | 多轮状态、意图路由、模型选择、流式输出、引用装配、降级策略 | 不直接写 SQL |
| 检索服务 | 查询理解 → 四路召回 → 融合 → 重排 → 上下文组装 | 不生成自然语言答案 |
| 反馈服务 | 采集评分、原因标签、错误引用标注，落库并进入评测候选池 | 不做实时模型微调 |
| 管理台 API | 数据源配置、摄取任务触发与状态、索引版本切换、指标查询 | 不暴露原始表结构给前端 |
| 源同步 | 按仓库/空间做增量 diff，产出变更清单 | 不解析内容 |
| 解析与规范化 | MD/MDX/HTML/代码 → 统一中间表示（章节树 + 代码块 + 表格） | 不做分块决策 |
| 分块 | 结构化切分，保留标题路径与父子关系 | 不做语义摘要 |
| 富化 | 文档级摘要、错误码抽取、图片视觉描述 | 不写向量 |
| 嵌入与写库 | 批量嵌入、事务写 chunk、维护索引版本 | 不做检索 |
| 评测与报告 | 黄金集回归、线上采样评测、缺口聚类 | 不自动修改知识库 |
| 工单分诊（Jira） | 拉取未完成工单 → 复用检索/问答生成回复草稿 → 人工确认后写评论 | 不绕过人工确认、不改工单状态与经办人 |

---

## 4. 关键流程

### 4.1 增量摄取流程（每夜 + 事件触发）

```mermaid
sequenceDiagram
    autonumber
    participant T as 触发器<br/>(CronJob / Webhook)
    participant W as Worker
    participant GH as GitHub
    participant PG as PostgreSQL
    participant GW as 模型网关

    T->>W: 启动 ingest --source=github
    W->>PG: 读取 source_sync_state（上次 commit SHA）
    W->>GH: 拉取 tree（新 SHA）与 commit diff
    GH-->>W: 变更文件清单（新增/修改/删除/重命名）
    W->>PG: 对照 file_state 做内容哈希二次判定<br/>（SHA 变但内容未变 → 跳过）
    loop 每个实际变更文件
        W->>GH: 取 blob
        W->>W: 密钥扫描闸门（命中即拒绝入库并告警）
        W->>W: 解析 → 章节树 → 分块
        alt 文档级内容哈希变化
            W->>GW: 生成摘要 / 抽取错误码 / 图片描述
        end
        W->>GW: 批量嵌入（按 embedding 模型版本）
        W->>PG: 事务内 upsert 章节与 chunk<br/>旧版本置 valid_to、status=superseded
    end
    W->>PG: 处理删除与重命名（tombstone，迁移历史引用）
    W->>PG: 写 ingest_runs 统计与质量指标
    W->>PG: 更新 source_sync_state = 新 SHA
```

要点：
- **两级变更判定**（commit SHA → 文件内容哈希）。git 里「仅改格式/仅改时间戳」的提交很常见，只靠 SHA 会浪费大量嵌入成本。
- **单文件事务**。一个文件失败不拖垮整批，失败进入 `ingest_failures` 并在下次重试；连续失败超阈值则告警。
- **先扫描后索引**。密钥扫描是硬闸门，宁可不索引也不能把密钥送进向量库或模型。

### 4.2 问答流程

```mermaid
sequenceDiagram
    autonumber
    participant C as 前端
    participant A as API
    participant PG as PostgreSQL
    participant GW as 模型网关

    C->>A: POST /v1/chat (SSE, Bearer token)
    A->>A: 校验令牌 → 解析 tenant_id / 可见性集合
    A->>GW: 查询理解（小模型）<br/>意图 · 实体 · 版本 · 是否需多轮改写
    Note over A,GW: 可缓存（同问题哈希 → 结果），失败则退化为规则解析
    A->>PG: 四路召回（带可见性谓词与状态谓词）
    PG-->>A: 候选 chunk + 元数据
    A->>A: RRF 融合 → 取 top-N
    A->>GW: 重排序（cross-encoder 或小模型 listwise）
    A->>A: 上下文组装：按章节去重、按预算截断、分配引用槽
    A->>GW: 最终生成（强模型，流式）
    A-->>C: event: citations（先给引用卡片）
    loop 流式生成
        A-->>C: event: token
    end
    A-->>C: event: done(usage, confidence, degradation)
```

关键顺序：**先推引用，再推正文**。用户在等待第一个 token 时就能看到「依据了哪些文档」，这既是信任建设，也在模型故障时保住了有用信息。

### 4.3 反馈闭环流程

```mermaid
flowchart LR
    F[用户评分 / 原因标签<br/>错误引用标注] --> S[(feedback 表)]
    S --> C[夜间评测任务]
    G[(黄金集<br/>仓库内 YAML)] --> C
    S -->|低分且高相似度聚簇| K[知识缺口候选]
    C --> M[指标：召回 / 引用准确 / 拒答正确]
    M -->|低于阈值| R[阻断本轮提示词或索引变更]
    K --> H[人工确认]
    H -->|文档缺失| D[提 PR / 建文档任务]
    H -->|文档错误| E[提 Issue 给文档 owner]
    D --> I[下次摄取自动生效]
    E --> I
```

闭环的判定标准很简单：**一条负反馈，最终能不能落到「某份文档被改了」或「某条提示词被改了」**。落不下去的反馈就不该采集。

### 4.4 工单回复流程（Jira，草稿优先）

```mermaid
sequenceDiagram
    autonumber
    participant OP as 支持人员
    participant A as 本应用 API
    participant J as Jira REST
    participant Q as 草稿队列<br/>(JSONL / 后续 PG)

    OP->>A: POST /v1/jira/sync
    A->>J: GET /search(jql) 未完成工单
    J-->>A: 工单列表（summary + 描述）
    A->>A: 检索知识库 → 生成草稿 + 质量门禁
    A->>Q: 写入 draft（按工单去重）
    A-->>OP: scanned / created / skipped / sent
    OP->>A: GET /v1/jira/drafts
    A-->>OP: 待确认草稿（含 blockers 与引用）
    OP->>A: POST /v1/jira/drafts/{id}/confirm {"confirm":true}
    A->>J: POST /issue/{key}/comment
    A->>Q: 标记 sent（失败则保留 draft 供重试）
```

两条路径共用同一个 `send`：**自动发送**只在配置总开关、项目白名单与草稿门禁同时成立时触发；默认只生成草稿，人工确认是唯一会对外发言的动作（门禁细节见 07 §10）。

工单系统本身还有一层运行期开关（界面 toggle / `POST /v1/jira/enable`），状态落 `data/jira/state.json`：关闭后连工单都不再读取，用于值班交接、排障或临时止损，不需要改配置或重启进程。

---

## 5. 部署拓扑

```mermaid
flowchart TB
    subgraph NS[support-assistant 命名空间]
        direction TB
        ING[Ingress<br/>support-assistant.app.xxx<br/>TLS 终止 · 限流]
        subgraph DEP_API[Deployment: api]
            P1[Pod 1<br/>2 vCPU / 2 GiB]
            P2[Pod 2<br/>2 vCPU / 2 GiB]
        end
        JOB[CronJob: ingest<br/>02:00 · 2 vCPU / 4 GiB]
        JOB2[CronJob: eval-nightly<br/>04:00]
        MIG[Job: migrate<br/>随版本发布执行一次]
    end

    subgraph DATA[数据层]
        PG[(PostgreSQL 16<br/>4 vCPU / 16 GiB<br/>HA + PITR)]
    end

    ING --> DEP_API
    DEP_API --> PG
    JOB --> PG
    JOB2 --> PG
    MIG --> PG
```

- **无状态 API**：会话状态全部在 PG，Pod 可任意扩缩；SSE 需要关闭代理侧缓冲（`proxy-buffering: off`）。
- **迁移与发布分离**：`migrate` Job 先执行，失败则不推进新版本（前向兼容的迁移策略：只加列不删列）。
- **可选外部依赖只有一个**：模型网关。GitHub/Confluence 只在 Worker 侧访问，API 进程不申请这些出口权限（最小权限）。
- **资源与容量**（按 20 万 chunk 规模估算）：HNSW 索引约 0.5–1 GB 常驻，加上聚簇表与 GIN 索引，PG 16 GiB 内存充裕；API 单 Pod 常驻约 300 MB。

---

## 6. 失败模式与降级矩阵

架构评审时最该被追问的是这张表，而不是框图。

| 依赖故障 | 表现 | 系统行为 | 用户可见 |
|---|---|---|---|
| 模型网关超时/429 | 生成不可用 | 指数退避 + 备用模型；仍失败则返回「仅检索」模式 | 显示引用文档与原片段，提示「智能总结暂不可用」 |
| 模型网关仅小模型可用 | 强模型不可用 | 关闭 rerank 与摘要，改用向量+标识符召回，用中档模型回答并标注 | 回答带「降级」标识 |
| 嵌入模型不可用 | 新内容无法入库 | 摄取任务挂起并保留变更清单，下轮重试；**已索引内容照常服务** | 无感（可能不含最新文档） |
| GitHub 不可达 | 无增量 | 保留上次 SHA，跳过本轮，告警 | 无感 |
| Confluence 限流 | 部分页面未更新 | 按页面级重试与退避，记录缺口 | 无感 |
| PG 连接池耗尽 | 全面不可用 | 检索超时 500ms 直接降级为「建议联系支持」+ 工单入口 | 明确错误与替代路径 |
| HNSW 索引损坏 | 向量召回异常 | 健康检查探测召回数量，异常时切换 seq scan 兜底并告警 | 延迟上升，功能可用 |
| 密钥扫描器误报泛滥 | 摄取阻塞 | 白名单需人工审批并留痕，不允许自动放行 | 无感 |

---

## 7. 为什么是这种形状（与常见方案的差异）

| 常见做法 | 本项目做法 | 原因 |
|---|---|---|
| 向量库（Milvus/Qdrant）+ ES + Redis + Celery | PG 单库 + `FOR UPDATE SKIP LOCKED` 队列 | 多一个组件 = 多一份 CVE、多一套备份、多一份权限模型。当前规模（<100 万 chunk）单库完全够用 |
| 用 LangChain/LlamaIndex 编排 | 自研约 1500 行的薄编排 | 这两个框架的传递依赖在几十个量级、API 破坏性变更频繁，是漏洞与升级成本的主要来源 |
| 全量重索引 | 文件级增量 + 模型版本分表 | 全量重建在文档增长后从「分钟级」变成「小时级」，且每次都是可用性风险 |
| 检索后按租户过滤 | SQL 层可见性谓词 + RLS | 后置过滤在私有内容占比高时召回率崩塌，且有越权风险 |
| 把文档塞进超长上下文窗口 | 检索 + 结构化组装的有限上下文 | 长上下文成本线性增长且注意力稀释；引用精度也更差 |

---

## 8. 待补充的架构细节（进入设计评审前需定稿）

1. **会话与记忆边界**：多轮对话保留多少轮？跨会话是否记忆？建议：单会话保留最近 6 轮 + 滚动摘要；跨会话不做隐式记忆（隐私），仅保留显式的「我的常用组件」设置。
2. **索引版本切换机制**：影子表 → 双写 → 别名切换的具体步骤与回滚预案（见 04 §5）。
3. **工单系统集成协议**：二期确认，但一期需预留 `ticket_draft` 数据结构的落点。
4. **私有知识层的配额**：单租户可挂载仓库数、chunk 上限、每日摄取频率上限，防止单租户挤占共享资源。
