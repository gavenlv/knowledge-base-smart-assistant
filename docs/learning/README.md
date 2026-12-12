# 学习材料：LLM 如何工作，以及如何让它「懂」你的知识库

> 这套材料回答的是**原理与方法**，不是本项目的设计决策。
> 设计文档（[docs/01-10](../README.md)）说「我们选了 X，因为 Y」；这里说「X 是什么、为什么会存在 X、换一种做法会发生什么」。

---

## 怎么读

| 你的目标 | 阅读顺序 | 时间 |
|---|---|---|
| 只想搞懂概念 | 01 → 03 → 04 | 一小时内 |
| 要动手做/改这套系统 | 01 → 03 → 04 → 05 → 06 | 半天 |
| 效果不好要排查 | 05 的「症状 → 指标 → 改哪里」表 → 06 | 按需 |
| 面试/汇报讲清楚 RAG | 01 → 02 → 03 → 05 的分层模型 | 一小时 |

## 篇目

| 文档 | 一句话 | 你会得到什么 |
|---|---|---|
| [01 LLM 是怎么工作的](01-how-llm-works.md) | 它本质上是「给定前文预测下一个 token」的概率模型 | 理解为什么它会幻觉、会忘事、不知道你的文档 |
| [02 上下文与提示词](02-context-and-prompt.md) | 上下文窗口是它唯一的工作内存 | 理解 system prompt 的作用边界、幻觉的四种成因、提示注入为何无法根除 |
| [03 让 LLM 知道你的知识库](03-make-llm-know-your-kb.md) | 微调、长上下文硬塞、RAG 三条路的取舍 | 知道为什么本项目的答案是 RAG，以及什么时候微调才值得 |
| [04 RAG 全链路](04-rag-pipeline.md) | 摄取 → 分块 → 索引 → 召回 → 融合 → 重排 → 组装 → 校验 | 能对着一条链路说清每一步的输入输出与失败点 |
| [05 检索与准确性](05-retrieval-and-accuracy.md) | 准确性是分层的，先修检索再修提示词 | 拿到一份可操作的调优手册与反模式清单 |
| [06 评测与反馈闭环](06-evaluation-and-feedback.md) | 「感觉变好了」不是证据 | 能构造黄金集、定义指标、设置上线门禁 |
| [07 术语与 FAQ](07-glossary-faq.md) | 术语表 + 20 个高频疑问 | 查漏补缺与向他人解释 |

## 与代码的对照

每篇末尾都有「对照本项目」，指向真实文件。几个最常用的入口：

| 想理解 | 看代码 | 看设计文档 |
|---|---|---|
| 一次问答的编排顺序 | [retrieval.py](../../support_assistant/retrieval.py)、[answer.py](../../support_assistant/answer.py) | [06](../06-retrieval-and-answering.md) |
| 四路召回与加权 RRF 的权重 | [retrieval.py](../../support_assistant/retrieval.py#L43-L58) | [06 §1.1](../06-retrieval-and-answering.md) |
| 分块与废弃识别 | [ingest.py](../../support_assistant/ingest.py) | [05 §8、§6](../05-ingestion.md) |
| 重排三档与降级 | [rerank/](../../support_assistant/rerank/) | [10](../10-model-capability-layer.md) |
| 提示词的六条规则 | [answer.py SYSTEM_PROMPT](../../support_assistant/answer.py#L41-L49) | [06 §5](../06-retrieval-and-answering.md) |
| 端到端跑一遍 | `python scripts/build_index.py` → `python scripts/ask.py "ERR_DEPLOY_3308 怎么排查"` | — |

## 一条贯穿全篇的主线

**检索决定上限，模型决定表达，引用决定可信。**

模型再强，也救不回「正确的那段话没被检索进来」；检索再准，也可能被模型说歪；而两者都对了，如果用户无法点开原始文档核对，这个答案在工程上依然是不可信的。三层缺一不可，而成本几乎全在第一层。

---

## 建议的动手顺序

```bash
python scripts/build_index.py                              # 建立索引（不看模型，先让检索可用）
python scripts/ask.py "ERR_DEPLOY_3308 怎么排查" --search-only   # 只看检索，判断「资料找对了吗」
python scripts/ask.py "ERR_DEPLOY_3308 怎么排查"            # 加上生成，对比模型有没有说歪
python scripts/build_vectors.py                            # 可选：开启向量召回，再跑一遍对比
```

先跑「仅检索」，再跑「带生成」——这样出问题时你能立刻判断该修检索还是该改提示词，而不是笼统地"调 prompt"。
