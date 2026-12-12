# knowledge-base-smart-assistant

为多租户 PaaS 平台 `app.xxx` 提供智能支持的子应用（`support-assistant.app.xxx`）。

- 设计与技术方案：[docs/README.md](docs/README.md)
- 汇报版（单文件 HTML）：[docs/architecture-report/architecture-report.html](docs/architecture-report/architecture-report.html)
- 回归测试数据：[testdata/README.md](testdata/README.md)

```bash
python -m unittest discover -s tests -v  # 代码测试（195 个，含真 HTTP 假网关，全部离线；1 个 PG 分支按环境跳过）
python testdata/tools/check_fixtures.py  # 测试数据自洽校验，退出码 0 为健康
```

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
```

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
