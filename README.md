# knowledge-base-smart-assistant

为多租户 PaaS 平台 `app.xxx` 提供智能支持的子应用（`support-assistant.app.xxx`）。

- 设计与技术方案：[docs/README.md](docs/README.md)
- 完整英文文档（single comprehensive English document）：[docs/en/README.md](docs/en/README.md)
- 英文销售/介绍文档（sales pitch）：[docs/pitch/sales-pitch.md](docs/pitch/sales-pitch.md)
- 中文销售/介绍文档：[docs/pitch/sales-pitch.zh.md](docs/pitch/sales-pitch.zh.md)
- 学习材料（LLM 原理 / RAG / 如何提高准确性）：[docs/learning/README.md](docs/learning/README.md)
- 汇报版（单文件 HTML）：[docs/architecture-report/architecture-report.html](docs/architecture-report/architecture-report.html)
- 回归测试数据：[testdata/README.md](testdata/README.md)

```bash
python -m unittest discover -s tests -v  # 代码测试（315 个，含真 HTTP 假网关/假 Jira，全部离线；2 个按环境跳过）
python testdata/tools/check_fixtures.py  # 测试数据自洽校验，退出码 0 为健康
python scripts/build_index.py            # 建索引（不需要 Key）
python scripts/eval.py                   # 黄金集评测：hit@k / recall / MRR，不需要 Key
python scripts/eval.py --with-model      # 追加引用覆盖率、拒答正确率、must_contain（需要 Key）
```

评测的基线数字与已知限制见 [docs/11-backlog.md](docs/11-backlog.md)；`--fail-under-hit 0.65` 可直接当 CI 门禁。

已实现（[support_assistant/](support_assistant/)）：

| 模块 | 内容 |
|---|---|
| `ingest.py` | 摄取四道关：密钥闸门（命中即整文件拒绝）、净化与注入/隐藏内容整块隔离、分节分块、废弃六信号、组件保真度 |
| `retrieval.py` | 四路召回（标识符 / 关键词 IDF / 字符三元组 / **向量（可选）**）+ 加权 RRF；向量不可用时自动退回三路并打点 |
| `embeddings.py` | OpenAI 兼容 `/embeddings` 客户端：批量、按 `index` 还原顺序、L2 归一化、维度强制校验 |
| `vector_index.py` | 向量索引：`chunk_id → 单位向量`、余弦检索、`data/index/vectors.json` 落盘 |
| `answer.py` | 上下文组装（同章节合并、单文档 ≤3 段、近重复去重、预算）+ 引用后校验（越界引用剔除、证据不足拒答） |
| `api.py` | 标准库 HTTP API：`/v1/search`、`/v1/ask`、`/v1/documents`、`/v1/feedback`、`/healthz`，含请求体上限、租户只认请求头、审计留痕 |
| `store/` | 存储层：`JsonStore`（默认，零依赖）+ `PgStore`（psycopg 可选，`schema.sql` 对齐 docs/04） |
| `jira/` | 工单对接：REST 客户端（Basic/PAT、ADF 兼容）、工单分诊与草稿门禁、JSONL 草稿队列、确认/忽略 |
| `conversation/` | 会话记忆：`/v1/chat` 按会话记住上下文（租户隔离、单会话限轮数、可彻底删除）；追问用一次小模型调用改写为独立检索语句，无 Key 或失败时退回「拼上一轮问题」 |
| `web/index.html` | 单文件界面（无构建、无 CDN）：检索/问答切换、引用卡片、废弃与版本徽标、反馈 |
| `settings.py` | 配置加载：默认值 < `config/settings.example.yaml` < `config/settings.local.yaml` < 环境变量 |
| `llm/client.py` | OpenAI 兼容客户端（零第三方依赖），换模型只改配置 |
| `rerank/l1.py` | 专用 cross-encoder reranker 客户端（分数方向可配、缺失候选置底） |
| `rerank/l2.py` | LLM listwise：单次调用排序，严格 JSON、部分输出补齐、非法输出重试一次 |
| `rerank/l3.py` | 结构化先验加权（六项可解释、确定性、无 I/O；显式旧版意图时关闭废弃惩罚） |
| `rerank/capability.py` | 运行期能力探测 + TTL 缓存（Q3 结论不确定时的落地方式） |
| `rerank/pipeline.py` | 选档与降级：L1 失败直接到 L3，每次降级都打点 |

```bash
python scripts/build_index.py                              # 摄取语料 → data/index/index.json（不需要 Key）
python scripts/build_vectors.py                            # 可选：生成向量索引（需要 /embeddings 端点）
python scripts/build_vectors.py --check                    # 校验向量与 chunk、模型、维度是否对齐
python scripts/ask.py "ERR_DEPLOY_3308 怎么排查" --show-breakdown
python scripts/ask.py "出站白名单怎么配" --search-only      # 只检索，不生成
python scripts/serve.py                                    # 启动 API + 界面：http://127.0.0.1:8080/
python scripts/jira.py list                                # 工单草稿列表（待确认 / 已回复 / 已忽略）
python scripts/jira.py on                                  # 打开／关闭工单系统（运行期开关，重启后保持）
python scripts/jira.py off
python scripts/jira.py sync --limit 5                      # 拉取工单并生成草稿（默认不自动回复）
python scripts/jira.py confirm <draft_id>                   # 人工确认后写入 Jira 评论
```

## 工单对接（Jira）

读工单 → 检索知识库 → 生成回复草稿 → **人工确认后**回复。三步对应的命令：

```bash
python scripts/jira.py sync            # POST /v1/jira/sync：拉取未完成工单，逐单生成草稿
python scripts/jira.py list            # GET  /v1/jira/drafts：看待确认草稿与质量门禁
python scripts/jira.py confirm <id>    # POST /v1/jira/drafts/<id>/confirm：写评论到 Jira
python scripts/jira.py reject <id> --reason 已人工处理   # 忽略，不回复
python scripts/jira.py off             # 关闭工单系统：所有工单接口立即 503，重启后保持
python scripts/jira.py on              # 重新打开
```

界面里是同一套接口：切到「工单（Jira）」→ 用「工单系统」开关启停 →「同步工单」→ 展开草稿 →「确认回复」/「忽略」。开关会写 `data/jira/state.json`（只有 `enabled` 与时间戳，无凭据），所以**日常启停不用改配置、不用重启**。

| 关注点 | 行为 |
|---|---|
| 默认行为 | `jira.enabled=false` 且 `jira.auto_send=false`：**工单系统默认关闭**；打开后也只生成草稿，不会对外发言 |
| 运行期开关 | 界面开关 / `POST /v1/jira/enable`（`{"enabled": true\|false}`）/ `scripts/jira.py on\|off`；关闭时读、同步、确认、忽略全部返回 503 `jira_disabled` |
| 自动回复 | 需同时满足 ① 配置 `auto_send=true` ② 请求带 `auto_send`（界面永不传）③ 项目在白名单 ④ 草稿无 blocker ⑤ 置信度 ≥ `auto_send_min_confidence`，缺一即留人工确认 |
| 质量门禁 | 无证据、未配置模型、模型拒答、无引用、引用不足、主要依据是废弃文档、超长都会进 `blockers` |
| 置信度 | 每份草稿都带 `confidence`（0~1）、`confidence_level`（high/medium/low）、`confidence_factors`（逐项得分）与 `confidence_notes`（为什么低）；界面显示徽章与原因，CLI 打印分项 |
| 人工确认 | 必须 `{"confirm": true}`，只对 `status=draft` 生效（重复确认 409） |
| 失败语义 | 评论写入失败时草稿保持 `draft` 并可重试，不会「标了已发其实没发」 |
| 凭据 | `config/secrets.yaml` 的 `jira.api_token`（Cloud：email + API Token；Server/DC：Bearer PAT） |

配置片段（完整注释见 [config/settings.example.yaml](config/settings.example.yaml)）：

```yaml
jira:
  enabled: true
  base_url: https://your-domain.atlassian.net
  auth: basic                  # basic | bearer（Server/DC 的 PAT）| none（仅内网假服务）
  email: support@example.com
  api_version: 2               # 用 3 时评论自动转 ADF
  projects: [SUP]              # 白名单为空时永不自动发送
  auto_send: false             # 先只出草稿；策略稳定后再考虑打开
  auto_send_min_confidence: 0.70   # 与 blocker 是两把锁：置信度不够也不自动发（只允许 high 就调到 0.75）
```

- 队列落 `data/jira/drafts.jsonl`、事件落 `data/jira/events.jsonl`（均已 gitignore）。文件队列按**单写入者**设计：多实例部署需要共享卷，或把队列迁到 PG。
- 门禁与写操作约束见 [docs/07 §10](docs/07-security.md)，流程见 [docs/02 §4.4](docs/02-architecture.md)，排障见 [docs/08 §4.2](docs/08-operations-and-eval.md)。

### 草稿置信度

「能不能直接发」不能只看有没有引用，所以每份草稿都会算一个 0~1 的置信度（[confidence.py](support_assistant/jira/confidence.py)）。刻意不用「让模型给自己打分」：模型对自身输出的评分系统性偏高，且无法核对引用是否真的支撑结论。这里只用系统已经握有的事实：

| 因子 | 权重 | 它回答的问题 |
|---|---|---|
| evidence | 0.30 | 有几份**不同**的、未废弃的来源（同一篇的三个片段算一份） |
| directness | 0.20 | 答案不是拒答、不是无引用 |
| retrieval | 0.20 | 重排用的是真读候选的 L1/L2（1.00/0.85），还是启发式 L3（0.60） |
| ranking | 0.15 | 首位候选的分数是否明确 |
| freshness | 0.15 | 是否主要依据废弃文档 |

两条**后置封顶**保证分数不虚高：没有配置模型（只给参考资料）最高 0.35；模型拒答最高 0.20。等级：≥0.75 high、≥0.50 medium、其余 low。自动发送要求 `置信度 ≥ auto_send_min_confidence`（默认 0.70）**且** 无 blocker——两者是两把锁，任一不满足都留人工确认，并在 `blockers` 里留下 `low_confidence:0.74` 这样的具体原因。

默认阈值 0.70 是一道明确的取舍：它让「证据扎实、但只有 L3 启发式重排」的草稿（实测 0.74）可以自动发送；如果你只允许 high 级（≥0.75，例如有 L1/L2 重排的部署）自动发送，把它调回 0.75 即可。等级标签与阈值是两个概念：标签反映证据强度，阈值是策略，阈值可以低于标签线。

## 会话记忆（`/v1/chat`）

追问不必重复前提：第一次问 `ERR_NET_4150`，第二次只问「这个怎么配」，系统会带着上一轮把问题改写成独立检索语句再检索。

```bash
# 第一次：不传 conversation_id，响应里返回一个 32 位十六进制 id
curl -s localhost:8080/v1/chat -H 'Content-Type: application/json' \
  -d '{"query":"ERR_NET_4150"}'
# 第二次：带上 id，就会用上一轮解析「这个」
curl -s localhost:8080/v1/chat -H 'Content-Type: application/json' \
  -d '{"query":"这个怎么配","conversation_id":"<上一步返回的 id>"}'
# 查看/删除会话
curl -s localhost:8080/v1/conversations/<id>
curl -s -X DELETE localhost:8080/v1/conversations/<id>
```

| 关注点 | 行为 |
|---|---|
| 与 `/v1/ask` 的关系 | `/v1/ask` 保持无状态、行为不变；只有 `/v1/chat` 会读写会话 |
| 改写去向 | `retrieval_query.query` 是真正检索的语句，`question` 是你原话；两者都回传并落审计，界面上也会显示「Follow-up resolved to: ...」 |
| 降级 | 没配 Key、改写超时或模型输出不是 JSON 时，退回「上一轮问题 + 本轮问题」，不报错；`chat.rewrite=false` 可永久关闭模型改写 |
| 不触发改写 | 问题本身已独立（无指代词、长度足够）时原样检索，省一次模型调用 |
| 隔离与保留 | 会话带租户标识，别的租户读/删一律 404（与「不存在」不可区分）；单会话最多 `chat.max_turns` 轮，超出丢最早的 |
| 删除 | `DELETE /v1/conversations/<id>` 直接删文件，不是软删除 |
| 关闭 | `chat.enabled=false` → `/v1/chat` 返回 503 `chat_disabled`，`/v1/search`、`/v1/ask` 不受影响 |

会话落在 `data/chat/<id>.jsonl`（已 gitignore，单写入者；多实例需共享卷或改为 PG）。

## 向量召回：有和没有两条路

| 场景 | 行为 | 如何确认 |
|---|---|---|
| `embed.enabled=false`（默认）或未跑 `build_vectors.py` | 三路词法召回，效果与之前完全一致 | `/healthz` 的 `vector.indexed=false`；`stats.vector_state=no_index/disabled` |
| 端点可用且已建向量索引 | 加入第四路语义召回（与关键词同权，不压过标识符） | `stats.vector_state=used`；`scripts/ask.py` 头部打印「向量：used」 |
| 调用失败 / 维度或模型与索引不一致 | 本次退回三路，结果仍可用，事件记录 `retrieval.vector_skipped` | `stats.vector_state=embed_error/index_mismatch` |

维度或模型不一致时**拒绝**使用向量，而不是硬算——维度相同的错误模型会得到「看起来有结果但全是噪声」的排名（docs/10 §2.3）。

## API 与存储

```bash
python scripts/serve.py --host 0.0.0.0 --port 8080     # 容器/局域网
python scripts/serve.py --search-only                  # 无 Key 时只提供检索
```

- 契约见 [docs/04 §6](docs/04-data-model.md)；安全边界见 [docs/07](docs/07-security.md)：请求体/查询长度有上限、`tenant_id` 只认 `X-Tenant-Id` 请求头、错误体不含堆栈、`/healthz` 不回显 Key。
- 存储默认 `store.kind=json`（`data/store/*.jsonl`）；切换 PostgreSQL 只需 `store.kind: pg` + `store.dsn`（或 `SA_STORE_DSN`），启动时自动执行 [schema.sql](support_assistant/store/schema.sql)。缺驱动/DSN 会直接报错，不会静默退回本地文件。
- `config/settings.local.yaml` 与 `data/` 下的索引、向量、审计文件都被 `.gitignore` 忽略。

## 配置与 API Key

两件事分开：**配置**放 `config/settings.local.yaml`，**所有 API Key 集中放 `config/secrets.yaml`**。两个文件都被 `.gitignore` 忽略，模板可提交。

```powershell
Copy-Item config/settings.example.yaml config/settings.local.yaml   # 配置（base_url / model / 阈值）
Copy-Item config/secrets.example.yaml  config/secrets.yaml           # 密钥（llm / embed / rerank）
# 只在 config/secrets.yaml 里填 Key，启动时自动加载
```

优先级（高 → 低）：**环境变量 > `config/secrets.yaml` > `config/settings.local.yaml`**。

- LLM：`LLM_API_KEY` / `DEEPSEEK_API_KEY`
- 嵌入：`EMBED_API_KEY`（留空则复用 LLM Key；`embed.enabled=true` 时才生效）
- Rerank：`RERANK_API_KEY`
- Jira：`JIRA_API_TOKEN`（另有 `JIRA_ENABLED` / `JIRA_BASE_URL` / `JIRA_AUTH` / `JIRA_EMAIL` / `JIRA_JQL` / `JIRA_PROJECTS` / `JIRA_AUTO_SEND` 可覆盖配置）
- 密钥文件路径可用 `SA_SECRETS` 改写（容器里挂载 secret 时用，例如 `/run/secrets/kb.yaml`）

`base_url` / `model` 指向任意 OpenAI 兼容端点即可（DeepSeek、OpenAI、公司网关转发的 Claude / Gemini 同理），代码不需要改。
密钥文件存在但格式错误会**启动即失败**，不会带着半个 Key 跑到第一次调用才报 401；服务日志与 `/healthz` 都只报告「是否已配置」，不回显任何 Key 片段。

本地用真实模型验证（默认 DeepSeek）：

```powershell
# 方式一：填 config/secrets.yaml 的 llm.api_key
# 方式二：环境变量（临时验证/CI）
$env:LLM_API_KEY = "sk-..."
$env:LLM_MODEL   = "deepseek-chat"
$env:L2_TIMEOUT_S = "20"         # 公网模型往返慢，本地先放宽
python scripts/smoke_deepseek.py
```

两个已确认的关键前提：历史工单**可读**（黄金集从真实工单构造），网关是否提供 `/embeddings` 与 rerank **未确认但不阻塞**（改为运行期能力探测 + 重排三档兜底 + 向量路可插拔，见 [docs/10](docs/10-model-capability-layer.md)）。
