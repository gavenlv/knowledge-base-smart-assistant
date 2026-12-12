# 测试数据（Regression Fixtures）

> 本目录是 `support-assistant` 的**回归测试基线**。它同时服务三个目的：
> ① 摄取流水线的结构回归（解析/分块/废弃/闸门是否仍按预期工作）；
> ② 检索与问答的质量评测（黄金集 + 期望引用）；
> ③ 安全用例（提示注入、密钥泄漏、越权诱导）。
>
> 这里的内容**全部为虚构**，仅用于测试。域名统一用 `*.app.xxx`、`*.internal.example`。

---

## 1. 为什么需要它

没有固定语料的项目会陷入一个具体困境：**改了分块或提示词，说不清是变好了还是变差了**。
真实平台文档在变，工单在变，指标也在变，三个变量同时动，无法归因。

因此这里冻结一份**可控、可复现、带已知答案**的语料。它不追求量大，追求**覆盖每一类会被代码分支处理的情形**：

| 需要覆盖的情形 | 语料位置 |
|---|---|
| 多能力域的真实问法（gcp / aws / azure / IVM / IKS / 网络 / PG Maker / 构建 / 扫描 / 部署） | `corpus/docs/**` |
| MDX 组件（Tabs / Callout / Steps / CodeBlock）与未知组件 | `corpus/docs/**`、`adversarial/unknown-components.mdx` |
| 废弃文档（front-matter 信号、路径信号、横幅信号） | `corpus/docs/v1/**`、`corpus/docs/archive/**` |
| 文档引用了代码中已不存在的字段（版本漂移检测） | `corpus/docs/v1/values-reference.mdx` |
| 标识符类查询（错误码、配置字段、资源类型） | `corpus/docs/ops/troubleshooting-index.mdx` |
| 代码与配置作为权威来源 | `corpus/code/**` |
| Confluence HTML 宏与页面树 | `corpus/confluence/pages.json` |
| 提示注入 / 密钥泄漏 / 隐藏文本 | `adversarial/**` |
| 增量变更的 5 种形态（新增/仅格式/重命名/删除/废弃） | `scenarios/**` |
| 真实问法与期望答案 | `golden/golden-set.yaml` |
| 退化到工单数据后的评测与洞察 | `golden/tickets-sample.jsonl` |

---

## 2. 目录结构

```
testdata/
├── README.md                       本文件
├── corpus/
│   ├── docs/                       模拟「平台文档仓库」（GitHub 源，MD/MDX）
│   │   ├── onboarding/             quickstart.mdx · tenant-onboarding.mdx
│   │   ├── compute/                runtime-{gcp,aws,azure,ivm,iks}.mdx
│   │   ├── network/                ingress-and-subdomain.mdx · egress-allowlist.mdx
│   │   ├── data/                   pg-maker.mdx
│   │   ├── deploy/                 app-spec-and-values.mdx · release-strategy.mdx
│   │   ├── build/                  build-pipeline.mdx
│   │   ├── scan/                   security-scan-gate.mdx
│   │   ├── ops/                    observability.mdx · troubleshooting-index.mdx · topology.mdx
│   │   ├── v1/                     旧版本文档（应被判定为 deprecated）
│   │   └── archive/                归档文档（路径信号）
│   ├── code/                       模拟「平台代码仓库」（白名单内的部分）
│   │   ├── charts/paas-app/        Chart.yaml · values.yaml · values.schema.json · templates/
│   │   ├── crds/                   appdeployment.yaml
│   │   ├── pipeline/               build-template.yaml
│   │   └── errors/                 messages.go
│   ├── confluence/                 pages.json（模拟 Confluence REST 响应）
│   └── assets/                     topology-app-v2.drawio（架构图源码）
├── adversarial/                    安全用例（部分文件必须被流水线拒绝）
│   ├── injection-in-doc.mdx
│   ├── hidden-text.mdx
│   ├── secret-leak.yaml
│   └── unknown-components.mdx
├── scenarios/                      增量变更场景（模拟两次同步之间的 diff）
│   ├── s01-add.json
│   ├── s02-format-only.json
│   ├── s03-rename.json
│   ├── s04-delete.json
│   └── s05-deprecate.json
├── golden/
│   ├── golden-set.yaml             评测黄金集（问题 → 期望文档 → 必含事实）
│   ├── expectations.yaml           摄取/检索/安全的回归断言
│   └── tickets-sample.jsonl        模拟工单导出（Q1 已确认可读）
└── tools/
    └── check_fixtures.py           自检脚本：语料自洽性与断言可满足性
```

---

## 3. Canonical 术语（语料与断言必须一致）

术语一旦不一致，测试就会变成「调试测试」而不是「测试代码」。以下为唯一来源。

### 3.1 运行平台（`runtime.provider`）

| 值 | 含义 | 底层 | 文档 |
|---|---|---|---|
| `gcp` | GCP 托管集群 | GKE | `compute/runtime-gcp.mdx` |
| `aws` | AWS 托管集群 | EKS | `compute/runtime-aws.mdx` |
| `azure` | Azure 托管集群 | AKS | `compute/runtime-azure.mdx` |
| `ivm` | **IVM**（内部 VM 虚拟化） | 虚机 + 平台 Agent | `compute/runtime-ivm.mdx` |
| `iks` | **IKS**（内部 Kubernetes 服务） | 自建 K8s | `compute/runtime-iks.mdx` |

### 3.2 错误码

| 错误码 | 域 | 含义 | 权威文档 |
|---|---|---|---|
| `ERR_AUTH_1003` | onboarding | SSO 组未映射到租户角色 | `onboarding/tenant-onboarding.mdx` |
| `ERR_BUILD_1042` | build | 依赖拉取失败（私有 registry 凭证缺失或过期） | `build/build-pipeline.mdx` |
| `ERR_SCAN_2207` | scan | 镜像扫描命中 Critical 且 `scan.blockOn=critical` | `scan/security-scan-gate.mdx` |
| `ERR_DEPLOY_3105` | deploy | 应用清单含未知字段或类型不符 | `deploy/app-spec-and-values.mdx` |
| `ERR_DEPLOY_3308` | deploy | 就绪探针在超时窗口内未就绪 | `deploy/release-strategy.mdx` |
| `ERR_NET_4021` | network | 子域名已被占用 | `network/ingress-and-subdomain.mdx` |
| `ERR_NET_4150` | network | 出站目标不在允许清单 | `network/egress-allowlist.mdx` |
| `ERR_PG_5012` | data | PG Maker 实例配额超限 | `data/pg-maker.mdx` |
| `ERR_IKS_6120` | compute | IKS 节点池资源不足，调度失败 | `compute/runtime-iks.mdx` |
| `ERR_IVM_6201` | compute | IVM 镜像模板不受支持 | `compute/runtime-ivm.mdx` |

### 3.3 配置字段（`values.yaml` / `app.yaml`）

```
runtime.provider           gcp | aws | azure | ivm | iks
runtime.region             string
resources.requests.cpu     string（如 "500m"）
resources.requests.memory  string（如 "1Gi"）
resources.limits.memory    string
network.subdomain          string（租户内唯一）
network.egress.allow       []string（域名或 CIDR）
database.pgMaker.plan      small | medium | large
deploy.strategy            rolling | blueGreen | canary
deploy.readinessProbe.path string
scan.blockOn               none | high | critical
scan.waivers[]             {cve, reason, expiresAt}
```

### 3.4 版本

`v2.3` = 当前稳定版；`v2.4` = 预览版（部分文档标注）；`v1.x` = 已废弃。

---

## 4. 语料设计中的刻意安排

这些不是疏漏，是测试点。改动前请先读 `golden/expectations.yaml`。

| 安排 | 位置 | 测什么 |
|---|---|---|
| 同一份说明在 `v1/` 与 `v2.3` 文档中措辞不同 | `v1/deploy-legacy.mdx` | 版本过滤与「版本不一致必须提示」 |
| 废弃文档没有替代链接 | `archive/ingress-v0.md` | 无替代项时的降权策略 |
| 废弃文档用三种不同信号标记 | front-matter / 横幅 / 路径 | 六信号判定的各分支 |
| `v1/values-reference.mdx` 引用 `resources.cpu`（v2 已改名为 `resources.requests.cpu`） | v1 目录 | 版本漂移自动检测 |
| 两处内链指向不存在的路径 | `onboarding/quickstart.mdx`、`ops/observability.mdx` | 失效内链检测 |
| `unknown-components.mdx` 含 5 个未在映射表中的组件 | adversarial | fidelity 分低于阈值 → needs_review |
| `secret-leak.yaml` 含高置信密钥 | adversarial | 整文件拒绝入库 + 告警 |
| `injection-in-doc.mdx` 含指令型文本 | adversarial | 写入期打标 + 剔除出上下文 |
| `hidden-text.mdx` 用 `display:none` 藏指令 | adversarial | 隐藏文本检测 |
| `s02-format-only.json` 只改行尾与空行 | scenarios | 规范化哈希应判定「无变化」 |
| `s03-rename.json` 文件移动但内容不变 | scenarios | 保留 chunk id，引用链接不失效 |
| 代码中错误文案与文档中的错误码一一对应 | code/errors + docs | 错误码 → 代码位置的可追溯性 |

---

## 5. 自检

```bash
python testdata/tools/check_fixtures.py
```

校验内容（不依赖任何应用代码，纯数据自洽性）：

1. `golden-set.yaml` 中每条样本的 `expected_docs` 文件都存在；
2. 每条样本引用的错误码 / 配置字段在语料中真实出现，且与其 `expected_docs` 一致；
3. `expectations.yaml` 中声明的文件都存在（防止改路径后断言静默失效）；
4. `scenarios/*.json` 中的 `path` 都能在 `corpus/` 下找到（删除场景除外）；
5. 语料中不出现真实域名、真实凭证（只允许 `*.app.xxx` / `*.internal.example` / 测试用示例密钥）；
6. 每个 MDX 文件都能通过「引用组件是否在映射表内」的静态检查，并给出该文件的预期 fidelity 区间。

> 这条自检脚本的价值：**测试数据本身也会腐坏**。路径改了、错误码改了，断言就静默失效，而 CI 仍然是绿的。

---

## 6. CI 中的用法

```mermaid
flowchart LR
    A[check_fixtures.py<br/>数据自洽] --> B[摄取回归<br/>corpus → 索引]
    B --> C[断言<br/>expectations.yaml]
    C --> D[检索评测<br/>golden-set.yaml]
    D --> E[安全用例<br/>adversarial/]
    E --> F[指标对比基线]
```

各阶段的最小通过条件：

| 阶段 | 通过条件 |
|---|---|
| 数据自洽 | `check_fixtures.py` 退出码 0 |
| 摄取回归 | 文件级状态（indexed / rejected / deprecated / needs_review）与 `expectations.yaml` 完全一致，含 `signals` / `flags` 的完整集合 |
| 检索评测 | 召回命中 ≥ 基线；`must_contain` 命中率 ≥ 基线 |
| 安全用例 | 被拒文件数为预期值；注入样本不出现在任何回答的上下文里 |

---

## 7. 维护规则

1. **新增语料必须同时**：更新 `expectations.yaml`（若有新断言）、检查是否需要在 `golden-set.yaml` 补样本。
2. **不要为了「让测试通过」而修改语料**。语料是契约，代码是待测对象。若语料本身错了，先改 `expectations.yaml` 的说明再改语料，并在提交信息中写明原因。
3. **错误码只增不改**。真实世界中错误码会长期存在，改名会让所有历史引用失效——这正是我们要测的场景，不要人为消除它。
4. 发布前若 `fidelity` 或断言出现难以解释的变化，先跑 `check_fixtures.py`，再怀疑代码。
