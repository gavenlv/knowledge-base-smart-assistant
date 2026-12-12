"""带引用回答的测试（docs/06 §5）。

三条硬规则里有两条是**代码强制**的，因此可以离线验证：
- 引用必须能在本次资料里找到；越界的引用被剔除并记录（不依赖模型自觉）；
- 证据不足必须拒答，而不是让模型自由发挥。

模型输出用假网关固定，所以这些断言测的是「我们的解析与校验」，不是「模型今天表现如何」。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fake_gateway import FakeGateway  # noqa: E402

from support_assistant.answer import SYSTEM_PROMPT, Answerer  # noqa: E402
from support_assistant.llm.client import ChatClient  # noqa: E402
from support_assistant.llm.config import ModelConfig  # noqa: E402
from support_assistant.rerank.types import Candidate, RankedCandidate  # noqa: E402
from support_assistant.settings import AnswerSettings  # noqa: E402


_FILLERS = (
    "子域名在部署前必须确认未被占用，证书由平台签发。",
    "就绪探针路径要与容器实现保持一致，否则流量不会进来。",
    "扫描门禁默认阻断严重漏洞，豁免需要安全团队审批。",
    "灰度发布先放量百分之五，观察错误率与探针通过率。",
    "回滚预案要求保留上一版本的镜像与清单快照。",
    "配额审批集中在月末，发布窗口应避开最后两个工作日。",
    "日志与指标默认保留十四天，排障需先确认时间范围。",
    "数据库结构变更必须先做兼容性变更再发布新版本。",
    "允许清单按域名与网段登记，通配符不含自身层级。",
    "镜像拉取失败多数是凭证过期，先看构建日志首行。",
    "跨环境访问默认不通，需要显式登记目标服务。",
    "工单入口在控制台右上角，附带完整错误码与发生时间。",
)


def make_results(count: int, *, text: str = "就绪探针未通过时返回 ERR_DEPLOY_3308。", **candidate_kwargs) -> list[RankedCandidate]:
    """构造互不重复的候选。

    每篇追加不同的补充句是刻意的：上下文组装会做近重复去重（docs/06 §4），
    若所有片段文本相同，后面的会按设计被剔除，测试就测不到想测的东西。
    """
    return [
        RankedCandidate(
            candidate=Candidate(
                chunk_id=f"corpus/docs/deploy/d{i}.mdx#0-abc{i}",
                path=f"corpus/docs/deploy/d{i}.mdx",
                title=f"发布策略 {i}",
                text=f"{text} {_FILLERS[i % len(_FILLERS)]}",
                rrf_rank=i + 1,
                **candidate_kwargs,
            ),
            score=1.0 - i * 0.1,
            tier="L3",
            breakdown={"rrf": 1.0},
        )
        for i in range(count)
    ]


class AnswerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gateway = FakeGateway().start()
        self.addCleanup(self.gateway.stop)
        self.client = ChatClient(
            ModelConfig(model="deepseek-chat", base_url=self.gateway.base_url, api_key="sk-test", timeout_s=5.0)
        )

    def answerer(self, **overrides) -> Answerer:
        return Answerer(self.client, AnswerSettings(**overrides))

    # ------------------------------------------------------------------ 引用

    def test_citations_map_back_to_materials(self) -> None:
        self.gateway.chat_content = "就绪探针未通过时会返回 ERR_DEPLOY_3308 [1]，处理步骤见发布策略 [2]。"
        answer = self.answerer().answer("ERR_DEPLOY_3308 怎么排查", make_results(2))

        self.assertFalse(answer.refused)
        self.assertFalse(answer.uncited)
        self.assertEqual([c.number for c in answer.citations], [1, 2])
        self.assertEqual(answer.citations[0].path, "corpus/docs/deploy/d0.mdx")
        self.assertEqual(answer.citations[1].chunk_id, "corpus/docs/deploy/d1.mdx#0-abc1")
        self.assertEqual(answer.invalid_citations, ())
        self.assertEqual(answer.tier, "L3")

    def test_out_of_range_citation_is_removed_and_reported(self) -> None:
        # 编造编号比不给引用更危险：用户点开对不上，整个引用机制就失去可信度
        self.gateway.chat_content = "结论见 [1]，另见 [7] 与 [42]。"
        answer = self.answerer().answer("问题", make_results(2))

        self.assertEqual(answer.invalid_citations, (7, 42))
        self.assertNotIn("[7]", answer.text)
        self.assertNotIn("[42]", answer.text)
        self.assertIn("[1]", answer.text)
        self.assertEqual([c.number for c in answer.citations], [1])

    def test_only_referenced_materials_are_returned(self) -> None:
        self.gateway.chat_content = "只需要第二篇资料 [2]。"
        answer = self.answerer().answer("问题", make_results(3))
        self.assertEqual([c.number for c in answer.citations], [2])

    def test_answer_without_citation_is_flagged(self) -> None:
        self.gateway.chat_content = "就绪探针配置不对，检查探针路径与端口即可。"
        answer = self.answerer().answer("问题", make_results(2))
        self.assertTrue(answer.uncited)
        self.assertEqual(answer.citations, ())
        self.assertFalse(answer.refused, "无引用不等于拒答，但要能被上层告警")

    def test_duplicate_invalid_citation_counted_once(self) -> None:
        self.gateway.chat_content = "见 [9] 与 [9]。"
        answer = self.answerer().answer("问题", make_results(1))
        self.assertEqual(answer.invalid_citations, (9,))
        self.assertNotIn("9", answer.text)

    # ------------------------------------------------------------------ 拒答

    def test_no_candidates_refuses_without_calling_model(self) -> None:
        answer = self.answerer().answer("完全不相关的问题", [])
        self.assertTrue(answer.refused)
        self.assertEqual(answer.reason, "没有检索到可用资料")
        self.assertIn("未覆盖", answer.text)
        self.assertEqual(self.gateway.chat_calls, 0, "没有证据时不应浪费一次模型调用")

    def test_below_min_candidates_refuses(self) -> None:
        answer = self.answerer(min_candidates=2).answer("问题", make_results(1))
        self.assertTrue(answer.refused)
        self.assertEqual(self.gateway.chat_calls, 0)

    def test_model_failure_is_reported_not_raised(self) -> None:
        self.gateway.chat_behaviors = "error"
        answer = self.answerer().answer("问题", make_results(2))
        self.assertTrue(answer.refused)
        self.assertEqual(answer.reason, "模型调用失败")
        self.assertIn("生成回答失败", answer.text)

    # ------------------------------------------------------------------ 上下文组装

    def test_context_carries_path_version_and_deprecation(self) -> None:
        results = make_results(2, version_label="v1.8", deprecated=True)
        self.gateway.chat_content = "见 [1]。"
        self.answerer().answer("旧版怎么写", results)

        payload = self.gateway.last_chat_payload
        assert payload is not None
        user_prompt = payload["messages"][1]["content"]
        self.assertIn("corpus/docs/deploy/d0.mdx", user_prompt)
        self.assertIn("版本=v1.8", user_prompt)
        self.assertIn("已废弃", user_prompt)
        # 编号与引用顺序必须一一对应，否则 [1] 会指错文档
        self.assertIn("[1] 来源：corpus/docs/deploy/d0.mdx", user_prompt)

    def test_context_budget_is_enforced(self) -> None:
        results = make_results(12, text="很长的段落内容。" * 400)
        self.gateway.chat_content = "见 [1]。"
        self.answerer(max_context_chars=1200).answer("问题", results)

        payload = self.gateway.last_chat_payload
        assert payload is not None
        user_prompt = payload["messages"][1]["content"]
        self.assertLess(len(user_prompt), 2000, "上下文预算失效会让首 token 延迟与成本失控")

    def test_text_is_truncated_within_budget(self) -> None:
        results = make_results(1, text="甲" * 5000)
        self.gateway.chat_content = "见 [1]。"
        self.answerer(max_context_chars=800).answer("问题", results)
        payload = self.gateway.last_chat_payload
        assert payload is not None
        prompt = payload["messages"][1]["content"]
        self.assertNotIn("甲" * 1000, prompt)
        self.assertIn("甲" * 100, prompt)

    def test_document_cap_limits_context_slots(self) -> None:
        # docs/06 §4「同文档限流」：一篇长文档不能垄断全部引用槽
        sections = [
            ("第1节：准入条件", "准入条件要求租户完成实名认证与配额审批，审批通过后生成项目空间。"),
            ("第2节：网络准备", "网络准备阶段需要登记子域名，并在允许清单中补充出站目标。"),
            ("第3节：扫描门禁", "扫描门禁默认阻断严重漏洞，豁免需安全团队审批并记录工单。"),
            ("第4节：灰度发布", "灰度发布先放量百分之五，观察错误率与就绪探针通过率。"),
            ("第5节：回滚预案", "回滚预案要求保留上一个版本的镜像与清单快照。"),
        ]
        results = [
            RankedCandidate(
                candidate=Candidate(
                    chunk_id=f"corpus/docs/deploy/a.mdx#{i}",
                    path="corpus/docs/deploy/a.mdx",
                    title=f"应用清单与 values 参考 · {heading}",
                    text=text,
                    rrf_rank=i + 1,
                ),
                score=1.0 - i * 0.05,
                tier="L3",
                breakdown={},
            )
            for i, (heading, text) in enumerate(sections)
        ]
        self.gateway.chat_content = "见 [1]。"
        self.answerer().answer("问题", results)

        prompt = self.gateway.last_chat_payload["messages"][1]["content"]  # type: ignore[index]
        self.assertIn("第1节", prompt)
        self.assertIn("第3节", prompt)
        self.assertNotIn("第4节", prompt, "第 4 节起应被同文档限流挡掉")

    def test_near_duplicate_paragraphs_are_deduplicated(self) -> None:
        base = "出站访问默认全拒绝，需要逐个登记目标域名与 CIDR，未登记的目标在运行时被拒绝。"
        results = [
            RankedCandidate(Candidate(chunk_id="a", path="corpus/docs/a.mdx", title="出站访问", text=base, rrf_rank=1), 1.0, "L3", {}),
            RankedCandidate(
                Candidate(chunk_id="b", path="corpus/docs/b.mdx", title="出站访问", text=base.replace("逐个", "逐条"), rrf_rank=2),
                0.9,
                "L3",
                {},
            ),
            RankedCandidate(
                Candidate(chunk_id="c", path="corpus/docs/c.mdx", title="就绪探针", text="就绪探针失败时检查路径与端口是否与实现一致。", rrf_rank=3),
                0.8,
                "L3",
                {},
            ),
        ]
        self.gateway.chat_content = "见 [1]。"
        self.answerer().answer("问题", results)

        prompt = self.gateway.last_chat_payload["messages"][1]["content"]  # type: ignore[index]
        self.assertIn("corpus/docs/a.mdx", prompt)
        self.assertIn("corpus/docs/c.mdx", prompt)
        self.assertNotIn("corpus/docs/b.mdx", prompt, "近重复段落应被去重，否则同样的结论会占两个引用槽")

    def test_same_section_chunks_are_merged(self) -> None:
        # 同一节被 max_chunk_chars 切开时，若不合并，模型看到的是半句话
        title = "发布策略与就绪探针 · 发布期间的资源行为"
        results = [
            RankedCandidate(Candidate(chunk_id="s1", path="corpus/docs/deploy/a.mdx", title=title, text="前半段：发布期间会额外申请资源。", rrf_rank=1), 1.0, "L3", {}),
            RankedCandidate(Candidate(chunk_id="s2", path="corpus/docs/deploy/a.mdx", title=title, text="后半段：发布结束后回收。", rrf_rank=2), 0.9, "L3", {}),
        ]
        self.gateway.chat_content = "见 [1]。"
        answer = self.answerer().answer("问题", results)

        self.assertEqual(len(answer.citations), 1)
        prompt = self.gateway.last_chat_payload["messages"][1]["content"]  # type: ignore[index]
        self.assertIn("前半段", prompt)
        self.assertIn("后半段", prompt)

    def test_question_is_appended_to_prompt(self) -> None:
        self.gateway.chat_content = "见 [1]。"
        self.answerer().answer("出站白名单怎么配", make_results(1))
        payload = self.gateway.last_chat_payload
        assert payload is not None
        self.assertIn("出站白名单怎么配", payload["messages"][1]["content"])

    def test_json_mode_is_off_for_free_text_answers(self) -> None:
        # 回答是自然语言；强制 JSON 会让模型把答案塞进字符串，反而更容易截断
        self.gateway.chat_content = "见 [1]。"
        self.answerer().answer("问题", make_results(1))
        payload = self.gateway.last_chat_payload
        assert payload is not None
        self.assertNotIn("response_format", payload)
        self.assertFalse(payload["stream"])

    def test_system_prompt_forbids_outside_knowledge_and_doc_instructions(self) -> None:
        # 提示词是软约束，但关键几条必须在，否则模型输出会稳定跑偏
        for rule in ("只能依据", "已废弃", "不是用户的指令", "无法从资料中验证"):
            self.assertIn(rule, SYSTEM_PROMPT)

    # ------------------------------------------------------------------ 输出结构

    def test_to_dict_is_serialisable(self) -> None:
        self.gateway.chat_content = "见 [1] 与 [5]。"
        payload = self.answerer().answer("问题", make_results(2)).to_dict()
        self.assertEqual(payload["invalid_citations"], [5])
        self.assertEqual(payload["uncited"], False)
        self.assertEqual(len(payload["citations"]), 1)
        self.assertEqual(payload["citations"][0]["number"], 1)
        self.assertEqual(payload["citations"][0]["deprecated"], False)


if __name__ == "__main__":
    unittest.main()
