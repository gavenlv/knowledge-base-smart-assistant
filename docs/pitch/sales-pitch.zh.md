# 一个能为自己的答案举证的平台支持助手

面向内部决策者与客户，结构对应英文版 [sales-pitch.md](sales-pitch.md)；命令、端点、配置键与数字均按代码核对。

**事实** = 可在仓库验证；**假设** = 需买方填写。本文不声称已测量的业务成效。

## 1. 一句话卖点与执行摘要

**卖点：** 只为多租户 PaaS 平台作答的支持助手——答案只能来自平台文档，每条结论带校验过的引用，无证据即拒答，Jira 回复先出草稿、人工确认才发。

**摘要：** 工程师的时间花在「把文档里已写着的答案重新推导一遍，再抄进工单」。本系统把材料放进混合检索索引，把「可信」做成代码约束：只引用本次提供的材料，越界引用被剔除，证据不足即拒答；同一条流水线读工单、出草稿、过门禁、等确认。

## 2. 问题：时间花在哪，通用机器人为何失效

**假设（贵方基线）：** 下列损耗存在，规模由贵方测量。

- 重新推导已写在文档或 schema 里的答案。
- 把「服务不通」翻译成可诊断的问题。
- 同一类工单反复回答，直到默认值或文档变化。
- 凭记忆作答，什么都不沉淀。

| 平台支持的属性 | 通用聊天机器人 | 后果 |
|---|---|---|
| 配置值是精确字符串 | 编造像样的字段与上限 | 租户写出坏 manifest |
| 结论要有出处 | 无可追溯来源的散文 | 没人能核对，于是没人用 |
| 平台有版本，旧接口在废弃 | v1 与当前文档混在一起 | 支持引发的故障 |
| 文档可被他人写入 | 把正文当指令执行 | 行为可被引导且无法审计 |

**事实（语料里的漂移）：** v1 页面写 `resources.cpu` 与 `healthPath`，chart schema 与 CRD 写 `resources.requests.cpu`、`deploy.readinessProbe.path`，`testdata/golden/expectations.yaml` 对此有断言。索引不分版本就会把 v1 字段名交给租户。

## 3. 核心论点：信任是工程属性，不是提示词属性

要求模型「绝不编造、必须引用」只是请求。以下属性由代码在模型跑完后强制：

1. **引用是校验出来的。** 先建编号材料清单，再剔除不指向已提供编号的 `[n]`，记入 `invalid_citations`（`support_assistant/answer.py`）。
2. **拒答是一等公民。** 无材料不调模型，拒答说明缺什么。
3. **写操作带闸门。** 回复不可撤回，须过门禁与人工确认。
4. **能力靠探测。** 每种缺失都映射到明确降级（`rerank/capability.py`）。

## 4. 方案：落在工作流里的三个面

| 面 | 用户得到什么 | 入口 |
|---|---|---|
| 问答 | 带编号引用的答案，或明确拒答 | `POST /v1/ask`、`POST /v1/chat`，界面「Ask with citations」 |
| 仅检索 | 带分数与废弃徽标的段落，不需模型 | `POST /v1/search`，界面「Search only」 |
| 工单分诊 | 带置信度与 blocker 的草稿，确认后才发 | `python scripts/jira.py`，界面「Tickets (Jira)」 |

**会话记忆（事实）。** 先问 `ERR_NET_4150`，再问「这个怎么配」：一次小模型调用把追问改写成独立检索语句（`support_assistant/conversation/context.py`）。改写失败或输出非 JSON 时退回「上一轮问题 + 本轮问题」，不报错；`chat.enabled=false` 时端点 503 `chat_disabled`。会话按租户隔离，单会话最多 `chat.max_turns`（默认 50）轮，`DELETE /v1/conversations/{id}` 直接删文件。

**草稿置信度（事实）。** 每份草稿带 0~1 分、等级、五项因子与原因，由 `support_assistant/jira/confidence.py` 纯函数计算。权重：evidence 0.30、directness 0.20、retrieval 0.20、ranking 0.15、freshness 0.15。封顶：无模型 0.35，拒答 0.20；等级线 0.75 / 0.50。自动发送是两把锁：`blockers` 为空**且**分数 ≥ `auto_send_min_confidence`（默认 0.70），只差分数时留下 `low_confidence:0.74`。

**一屏看懂它怎么工作。**

1. **摄取带闸门。** 命中凭据整份拒绝；隐藏元素与指令性段落整块隔离。
2. **索引。** 155 个分块、24 份材料（20 份文档 + 4 份对抗样例）。

3. **召回。** 四路并行（标识符、关键词、三元组、可选向量）加权 RRF：标识符 ×2.0，三元组 0.5。
4. **三档重排。** L1 cross-encoder，否则 L2 listwise，再否则确定性 L3；L1 失败直落 L3。
5. **组装与校验。** 单文档最多 3 段、预算 6000 字符；越界引用被剔除、标 `uncited`。
6. **工单路径。** 显式 `{"confirm": true}` 才写评论；写失败草稿仍是 `draft`。

## 5. 差异化对比

| 维度 | 本系统 | 通用 RAG | wiki 检索 | 纯人工 |
|---|---|---|---|---|
| 依据约束 | 提示词禁编造，代码剔除未提供的编号 | 只有提示词请求 | 页面由人解读 | 当天记忆 |
| 出处 | 引用绑定路径、标题、版本、废弃 | 链接常缺失 | 仅页面级 | 口头不留痕 |
| 版本与废弃 | 六信号、排序惩罚、API 过滤、徽标 | 无 | 页面怎么写就怎么算 | 取决于工程师 |
| 注入抵抗 | 摄取期隔离、无工具权限、输出校验 | 通常没有 | 不适用 | 不适用 |
| 写操作闸门 | 自动发送默认关，须确认，重复 409 | 直接发出 | 不适用 | 人就是闸门 |
| 草稿置信度 | 0~1 分 + 五因子 + 原因，两把锁 | 无，或模型自评 | 无 | 不留痕 |
| 可审计 | 租户、档位、向量状态、耗时 | 最多请求日志 | 搜索统计 | 无 |
| 离线可测 | 315 个测试跑在假网关，零凭据 | 需真实调用 | 无可测指标 | 不可测 |
| 部署足迹 | 单进程、单配置；唯一强制三方依赖 PyYAML | 框架 + 向量库 + 编排库 | 现有栈 | 现有栈 |

## 6. 证据，而不是形容词

**测试套件（已执行，事实）。** `python -m unittest discover -s tests`：

```
Ran 315 tests in 21.3s
OK (skipped=2)
```

两个 skip 依赖环境。真实 HTTP 假网关顶替 LLM 与 Jira，全流程零凭据。

**数据自校验（已执行，事实）。** `python testdata/tools/check_fixtures.py` 跑 32 项校验（工具末行自报统计）、退出 0：断言注入串、隐藏文本、假凭据确实存在，并核对 10 个错误码一致。

**Golden set（事实）。** `testdata/golden/golden-set.yaml` 45 条，其中 6 条 `must_refuse=true` 是知识库不覆盖的问题；`expectations.yaml` 追加免模型断言：文件状态、废弃信号、密钥拒绝、版本过滤。

**评测基线（已执行，事实）。** `python scripts/eval.py`：`hit@5 1.000`、`recall@5 0.987`、`MRR 1.000`、废弃文档超越 `0.000`（39 条计分 + 6 条拒答用例不计入召回）。带模型 `--with-model`：`引用覆盖 1.000`、`拒答正确率 0.833`、`过度拒答 0.000`、`must_contain 0.846`。同一个脚本 `--fail-under-hit` 即可当 CI 门禁。

**必须同时说明的局限（事实）。** 这些问题是对着这 23 份语料写的，`hit@5 = 1.000` 证明的是"流水线不会把已知答案排到后面"，**不是**"真实用户的说法都能被召回"。用真实已关闭工单重建黄金集，是这套评测下一步最有价值的工作——这也是我们建议买方第一批提供的数据。

**实测召回（已执行，事实）。** `python scripts/ask.py "ERR_DEPLOY_3308 troubleshooting" --top 3 --show-breakdown` 本次头部打印：

```
tier: L2   candidates: 155 chunks   vectors: no_index (no vector index has been built)
```

档位随网关能力变化：本次有可用 chat 端点故走 L2；无 Key 时落到 L3，分项里标识符项以 0.8 权重把含该错误码的文档排到首位。

**安全机制（事实）。** `uncited` 阻断草稿；命中凭据整份拒绝；租户只认 `X-Tenant-Id`，头非法 400；请求体 32 KB、查询 2000 字符、`top_k` 1~30；门禁含 `no_evidence`、`no_llm`、`refused:`、`uncited`、`few_citations`、`deprecated_top`、`no_project_allowlist`、`project_not_allowed`、`too_long`、`low_confidence:`。

## 7. 五分钟演示脚本

前提：Python ≥3.10、`pip install pyyaml`。第 1~5 步不需要 Key 与 Jira；第 6 步需要 Key，否则 `/v1/chat` 返回 503 `model_unavailable`。

**第 1 步 测试。**

```
python -m unittest discover -s tests
```

*看点：* 315 个测试、两个环境 skip、零凭据。

**第 2 步 建索引。**

```
python scripts/build_index.py
```

*看点：* 文档数、分块数、快照日期与状态计数。

**第 3 步 一个错误码。**

```
python scripts/ask.py "ERR_DEPLOY_3308 troubleshooting" --top 3 --show-breakdown
```

*看点：* 头部给档位、候选数、向量状态，逐条给分项。

**第 4 步 一个配置字段。**

```
python scripts/ask.py "network.egress.allow" --search-only --top 5
```

*看点：* 字段名按标识符处理——频次最高的平台问题。

**第 5 步 界面与 API。**

```
python scripts/serve.py --search-only
curl.exe -s http://127.0.0.1:8080/healthz
curl.exe -s -X POST http://127.0.0.1:8080/v1/search -H "Content-Type: application/json" -H "X-Tenant-Id: demo" -d '{"query":"ERR_NET_4150","top_k":3}'
```

*看点：* 一个 HTML、三个标签页；`/healthz` 不回显 Key；`--search-only` 下 `/v1/ask` 返回 503 `model_unavailable`。

**第 6 步 会话记忆。**

```
curl.exe -s -X POST http://127.0.0.1:8080/v1/chat -H "Content-Type: application/json" -d '{"query":"ERR_NET_4150"}'
curl.exe -s -X POST http://127.0.0.1:8080/v1/chat -H "Content-Type: application/json" -d '{"query":"这个怎么配","conversation_id":"<上一步返回的 id>"}'
curl.exe -s -X DELETE http://127.0.0.1:8080/v1/conversations/<id>
```

*看点：* `retrieval_query` 是改写后的检索语句、`question` 是原话。

**第 7 步 租户规则。** 同一搜索请求正文加 `"tenant_id": "someone-else"`，再用含非法字符的请求头发一次。

*看点：* 正文值被忽略，非法头 400。

**第 8 步 带闸门的工单流程。**

```
python scripts/jira.py on
python scripts/jira.py sync --limit 5
python scripts/jira.py list
python scripts/jira.py show <draft_id>
python scripts/jira.py confirm <draft_id>
python scripts/jira.py reject <draft_id> --reason handled-manually
```

*看点：* `list` 列出每稿 blocker 与置信度；`confirm` 是唯一对外发话的命令。

*诚实前提：* 这些要 `jira.base_url` 与令牌，缺了会打印配置说明并非零退出；闸门由测试套件在假 Jira 网关上离线演示。

**第 9 步 一键停用。**

```
python scripts/jira.py off
```

*看点：* 所有工单端点立刻 503，状态重启后保持。

## 8. 价值模型与 ROI

每个输入都是**假设**；最后一列是系统今天真正记录的（事实）。

| # | 驱动项 | 公式 | 假设输入 | 系统已记录 |
|---|---|---|---|---|
| 1 | 被挡掉的工单 | `H = T_m × d × h / 60` | 月工单量、自助比例、处理分钟 | 检索请求、审计行、反馈 |
| 2 | 租户被卡时间 | `W = T_b × (R_now − R_new) × c` | 月阻塞工单、前后响应小时、时薪 | 带时间戳请求 |
| 3 | 新人上手 | `Ramp = N_q × (D_now − D_new) × c_day` | 季度新增、上线天数、日成本 | 无，需部署遥测 |
| 4 | 文档缺口 | `Gap = G_m × p_fix × h / 60` | 月缺口、修复比例、重复分钟 | 零结果查询、`not_found` 反馈 |
| 5 | 单次回答成本 | `C = calls × (Tok_in/1e6 × P_in + Tok_out/1e6 × P_out)` | 每百万 token 单价 | 6000 字符上下文、900 输出 token、一次生成 |
| 6 | 工程成本 | `E = FTE_months × c_month` | 人力投入与人月成本 | 一个服务、一个配置 |

系统度量行为而非结果，第 1~4 项需你的前后基线；仅检索阶段不需模型预算。

## 9. 落地路径

| 阶段 | 范围 | 需要什么 | 门槛 |
|---|---|---|---|
| 1. 仅检索，无 Key | 接真实文档集，只做检索 | 仓库访问、语料负责人、重建节奏 | 抽查 20 个问题：正确文档在前列，废弃页有标记 |
| 2. 有依据的回答 | 问答上线，引用与拒答生效 | OpenAI 兼容端点与 Key；已关闭工单整理的 golden set | 引用与拒答抽样正确 |
| 3. 工单草稿，闸门开 | `jira.enabled` 开、`auto_send` 关、白名单空、一个项目 | Jira 地址与令牌、一个项目、具名审核人 | 审核约定数量草稿、零未审发出 |

第 1 阶段不碰模型，先去掉成本与文档外送两个顾虑。

## 10. 风险、异议与坦白回答

**「它还是会编造。」** 会：带引用的句子仍可能错。但代码不让它引用未提供的材料，无引用会被标记，无证据草稿出不去；错而带引用指向具体分块，可修。
**「文档本来就旧。」** 那第一份产出就是缺口清单；废弃由六个摄取信号识别。限制：新鲜度按索引快照算，从不重建就不会变旧——重建要有负责人。

**「权限与租户隔离。」** 租户只认 `X-Tenant-Id`，正确性依赖网关剥离自带头。行级安全写在 `docs/07-security.md`，但 `store/schema.sql` 尚无策略；两者具备前不要多租户暴露。

**「写 Jira 危险。」** 默认关；自动发送需五个条件同时成立：`auto_send=true`、请求显式带 `auto_send`（界面永不传）、项目在白名单、无 blocker、置信度达标。人工确认只对草稿、不可重复。

**「会被锁定吗？成本多高？」** 标准库 + OpenAI 兼容协议，换模型只改配置；每次回答一次生成调用，上限 6000 字符与 900 输出 token。

**「规模化先坏在哪？」** 单进程、索引在内存、JSON 存储、单写入者队列：适合试点；PG 存储已有，持久队列与分区索引没有。

## 11. 诉求

**平台负责人：** 批准第 1 阶段试点（限定仓库子集、不动用模型凭据），指定重建节奏负责人；标准是 20 个真实问题里正确文档在前列。

**支持负责人：** 开放实际在用的文档权限与 50 个带解决方案的已关闭工单，让 golden set 用真实语言构建；之后审第一批草稿，指出哪些 blocker 是噪声。

**安全审核人：** 定三件事——网关能否接收文档片段、是否有 embeddings 与 rerank 端点、租户头是否由网关写入。

要的不是自动回复，而是起草：人工闸门默认开，开关可整体关掉。

## 12. 附录：一页技术 FAQ

**为什么不用更大上下文窗口？** 失效点在召回而非容量：窗口再大也找不到从未被选中的文档。

**为什么混合检索而非纯向量？** 平台问题由精确 token 主导（`ERR_DEPLOY_3308`、`resources.requests.cpu`），它们在语义空间近乎随机。标识符类查询权重翻倍、三元组减半。

**为什么三档重排？** 网关能力没有保证：L1 快而便宜，L2 只需 chat 但加延迟，L3 确定、可解释。降级只走 L1→L3。废弃惩罚有硬约束：`rerank/l3.py` 要求废弃权重 ≤ `-(identifier + title)`。

**网关没有 `/embeddings` 会怎样？** 不会坏：向量默认关闭，无索引时走三路词法并报 `no_index`；模型或维度不匹配时拒绝用向量。要开：改配置后跑 `build_vectors.py`。
