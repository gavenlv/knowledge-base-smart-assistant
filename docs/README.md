# Support Assistant 设计文档集

`support-assistant.app.xxx` —— 为多租户 PaaS 平台 `app.xxx` 提供智能支持的子系统。

本目录是完整的设计基线：需求分析、总体架构、技术选型、数据模型、摄取流水线、检索与问答、安全、运维与评测、路线图。
**所有决策都可回溯到 [01 需求](01-context-and-requirements.md) 中的某条编号。**

---

## 一页纸结论

**问题**：平台的价值主张是「租户只管业务代码」，但理解平台使用方式的成本被转嫁给了租户，并以工单形式回传给平台团队。知识散落在 GitHub、Confluence、代码与个人经验中，通道是人工一对一，不可扩展，且不沉淀。

**方案**：把「平台怎么用」这件事本身做成一个产品的知识层。
多源增量摄取（GitHub MDX / Confluence / 平台代码与配置 / 架构图）→ 混合检索（语义 + 标识符精确 + 模糊串）→ 带 commit 级引用的流式问答 → 反馈闭环驱动知识库与文档改进。

**三条不可妥协的设计主线**

| 主线 | 具体含义 | 为什么 |
|---|---|---|
| 有界依赖 | 一个镜像、一个 PostgreSQL、两个进程角色；直接依赖 ≤ 25 | 漏洞面与升级成本随依赖数超线性增长；公司对安全漏洞零容忍 |
| 引用即可信 | 每条结论绑定到 `path@commit`，答不出来显式说答不出来 | 一个会编造配置项的助手比没有助手更危险 |
| 可见性下推 | 租户隔离在 SQL 谓词 + RLS，不在应用层过滤 | 越权与召回崩塌的双重风险 |

**关键选型**

- PostgreSQL 16 + pgvector 0.8（向量 + 全文 + 标识符 + 关系，单库承担）— 组件从 4 个降到 1 个
- Python 3.12 + FastAPI + SQLAlchemy Core + asyncpg — AI 侧的解析与评测生态成熟度是关键
- 自研薄 RAG 编排（约 1500 行），不用 LangChain / LlamaIndex — 传递依赖与破坏性变更是主要风险源
- React 19 + Vite 静态托管，`rehype-sanitize` 强制清洗 — 无 SSR 运行时，XSS 主路径被切断
- 平台 CronJob + PG `SKIP LOCKED` 队列 — 不引入 Celery / Redis

**必须先做的验证**：黄金集（50 条真实工单问题）→ 基线报告 → 召回命中 ≥ 65% 才继续叠功能。见 [09 §1](09-roadmap-and-risks.md)。

---

## 文档索引

| 文档 | 内容 | 读者 |
|---|---|---|
| [01 背景与需求](01-context-and-requirements.md) | 现状痛点、用户画像、知识资产盘点、功能/非功能需求、范围边界、成功度量 | 所有人（先读这篇） |
| [02 总体架构](02-architecture.md) | 设计原则、上下文图、组件职责、三条关键流程、部署拓扑、**失败降级矩阵** | 架构评审、后端 |
| [03 技术选型与漏洞治理](03-tech-selection.md) | 选型准则、逐项对比与被否决方案、依赖预算、CVE 修复 SLA、ADR 记录 | 架构评审、安全团队 |
| [04 数据模型与检索契约](04-data-model.md) | DDL、可见性模型、混合检索 SQL、索引版本切换、请求/响应契约、容量估算 | 后端 |
| [05 知识摄取流水线](05-ingestion.md) | 增量与去重、密钥闸门、**MDX 处理**、代码索引范围、**废弃/陈旧检测**、分块参数、成本模型 | 后端、文档 owner |
| [06 检索与问答编排](06-retrieval-and-answering.md) | 意图路由、排障专用路径、上下文组装、提示词结构、引用强制与后校验、降级 | AI 侧、后端 |
| [07 安全与威胁模型](07-security.md) | 身份与授权、三层租户隔离、**提示注入四层防御**、脱敏、供应链、威胁对照表、上线验收清单 | 安全团队、所有人 |
| [08 运维与评测](08-operations-and-eval.md) | 三层观测指标、黄金集构造（含**从工单构造**）、评测执行与阻断条件、成本治理、故障处置手册 | SRE、AI 侧 |
| [09 路线与风险](09-roadmap-and-risks.md) | 阶段划分与退出条件、第一条代码路径、风险登记、待确认事项（含 Q1/Q3 结论）、反模式清单 | 项目负责人 |
| [10 模型能力层与重排降级](10-model-capability-layer.md) | 网关能力探测、能力矩阵、rerank 三档（专用/L2 listwise/L3 结构化先验）、维度与索引版本联动、降级与评测、**实现状态与本地验证** | 后端、AI 侧 |

---

## 学习材料（原理向）

[learning/](learning/README.md) 与上面的设计文档是**互补关系**：设计文档记录"我们选了 X，因为 Y"，学习材料解释"X 是什么、为什么会有 X、换一种做法会怎样"。适合新人入门、跨角色对齐、以及排障时补背景。

| 篇目 | 内容 |
|---|---|
| [01 LLM 是怎么工作的](learning/01-how-llm-works.md) | token / 自回归 / attention、训练三阶段、能力边界与幻觉根源 |
| [02 上下文与提示词](learning/02-context-and-prompt.md) | 上下文预算、提示词骨架、幻觉四型、提示注入为何无法根除 |
| [03 让 LLM 知道你的知识库](learning/03-make-llm-know-your-kb.md) | 微调 / 长上下文 / RAG 三条路对比与决策树 |
| [04 RAG 全链路](learning/04-rag-pipeline.md) | 摄取 → 分块 → 索引 → 召回 → 融合 → 重排 → 组装 → 校验，逐步拆解 |
| [05 检索与准确性](learning/05-retrieval-and-accuracy.md) | 准确性分层模型、调优手册、向量召回坑、「症状 → 指标 → 改哪里」 |
| [06 评测与反馈](learning/06-evaluation-and-feedback.md) | 黄金集构造、指标口径、三种评测形态、发布门禁 |
| [07 术语与 FAQ](learning/07-glossary-faq.md) | 术语表 + 20 个高频疑问 |

---

## 回归测试数据

[testdata/](../testdata/README.md) 是本设计的**可执行版本**：不是示例片段，而是一份冻结的、带已知答案的语料。

| 内容 | 作用 |
|---|---|
| `corpus/docs/**`（20 篇） | 模拟平台文档仓库：onboarding、5 个运行平台、网络、PG Maker、构建、扫描、部署、运维、v1、archive |
| `corpus/code/**` | 模拟平台代码：Chart/values/schema、CRD、构建模板、错误文案表（10 个错误码） |
| `corpus/confluence/`、`corpus/assets/` | Confluence 宏与页面树、架构图源码 |
| `adversarial/` | 提示注入、隐藏文本、密钥泄漏、未知组件（必须被正确处理） |
| `scenarios/` | 增量变更的 5 种形态：新增 / 仅格式 / 重命名 / 删除 / 废弃 |
| `golden/` | 黄金集 45 条 + 回归断言 + 24 条模拟工单 |
| `tools/check_fixtures.py` | 数据自洽校验（**测试数据本身也会腐坏**） |

```bash
python testdata/tools/check_fixtures.py     # 退出码 0 才算数据健康
```

语料中的 10 个错误码（`ERR_AUTH_1003` … `ERR_IVM_6201`）在文档表格、代码文案表与 README 三处必须一致，由脚本强制校验；任何一处改动而其余未跟上，都会立刻失败。

这份语料同时是实现的输入，不是示例片段：

```bash
python scripts/build_index.py    # 摄取 24 个文件 → 155 个 chunk，快照日 2026-11-22
python scripts/ask.py "ERR_DEPLOY_3308 怎么排查" --show-breakdown
```

`tests/test_ingest.py` 与 `tests/test_retrieval.py` 把 [expectations.yaml](../testdata/golden/expectations.yaml) 的断言逐条钉死（文件级状态、废弃信号、密钥闸门、注入隔离、标识符召回、版本过滤、废弃降权），因此改语料或改规则时两处必须同时改，不会出现「测试全绿但流水线判错」。

---

## 汇报版

需要向管理层或评审会汇报时，使用单文件汇报版报告：[architecture-report.html](architecture-report/architecture-report.html)（自带明暗主题切换、架构图与指标图，无外部依赖）。

---

## 三分钟读懂架构

```mermaid
flowchart LR
    subgraph 知识源
        GH[GitHub<br/>MDX·Chart·CRD·模板]
        CF[Confluence]
        IMG[架构图]
    end
    subgraph 摄取
        W[Worker<br/>增量·解析·分块·富化·嵌入]
    end
    subgraph 存储
        PG[(PostgreSQL<br/>向量·全文·标识符·关系)]
    end
    subgraph 服务
        A[API<br/>意图·检索·重排·生成·引用]
    end
    subgraph 使用
        U[租户工程师]
        FB[反馈 → 评测 → 缺口报告]
    end
    GH --> W
    CF --> W
    IMG --> W
    W --> PG
    U --> A
    A -->|多路召回 + RRF| PG
    A --> U
    U --> FB
    FB -->|驱动文档与提示词改进| W
```

一次提问：`校验令牌 → 意图识别 → 多路召回（公共无过滤 / 私有带租户谓词）→ RRF 融合 → 重排 → 按章节去重组装 → 证据充分性判定 → 生成并强制引用 → 出口校验 → 流式返回`。
任一模型故障时退化为纯检索模式，仍返回「该看哪几篇文档」。

---

## 阅读建议

- **做决策**：读 01 → 03 §6（ADR）→ 09 §4（待确认事项）。
- **做实现**：读 04（契约）→ 05（摄取）→ 06（编排）→ 02 §4（流程）。
- **做评审**：重点看 02 §6（失败矩阵）、07 §8（威胁对照）、09 §6（反模式）。
- **做对接**：02 §5（部署拓扑）、03 §3.6（工具链）、09 §5（团队职责）。
