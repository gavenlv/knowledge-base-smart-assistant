"""Tests for cited answering (docs/06 §5).

Two of the three hard rules are **enforced by code**, so they can be verified offline:
- a citation must exist in this call's material; out-of-range citations are dropped and recorded
  (this does not rely on the model's self-discipline);
- insufficient evidence must lead to a refusal instead of letting the model improvise.

Model output is pinned by the fake gateway, so these assertions test "our parsing and validation",
not "how the model happens to perform today".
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
    """Build distinct candidates.

    Appending a different filler sentence per document is deliberate: context assembly performs
    near-duplicate dedup (docs/06 §4), so if every snippet had the same text the later ones would be
    dropped by design and the test would not exercise what it intends to.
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

    # ------------------------------------------------------------------ citations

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
        # An invented number is more dangerous than no citation at all: the user clicks through,
        # finds a mismatch, and the whole citation mechanism loses credibility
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
        self.assertFalse(answer.refused, "an uncited answer is not a refusal, but it must be alertable upstream")

    def test_duplicate_invalid_citation_counted_once(self) -> None:
        self.gateway.chat_content = "见 [9] 与 [9]。"
        answer = self.answerer().answer("问题", make_results(1))
        self.assertEqual(answer.invalid_citations, (9,))
        self.assertNotIn("9", answer.text)

    # ------------------------------------------------------------------ refusal

    def test_no_candidates_refuses_without_calling_model(self) -> None:
        answer = self.answerer().answer("完全不相关的问题", [])
        self.assertTrue(answer.refused)
        self.assertEqual(answer.reason, "no usable material was retrieved")
        self.assertIn("does not cover", answer.text)
        self.assertEqual(self.gateway.chat_calls, 0, "no model call should be wasted when there is no evidence")

    def test_below_min_candidates_refuses(self) -> None:
        answer = self.answerer(min_candidates=2).answer("问题", make_results(1))
        self.assertTrue(answer.refused)
        self.assertEqual(self.gateway.chat_calls, 0)

    def test_model_failure_is_reported_not_raised(self) -> None:
        self.gateway.chat_behaviors = "error"
        answer = self.answerer().answer("问题", make_results(2))
        self.assertTrue(answer.refused)
        self.assertEqual(answer.reason, "model call failed")
        self.assertIn("Failed to generate an answer", answer.text)

    # ------------------------------------------------------------------ context assembly

    def test_context_carries_path_version_and_deprecation(self) -> None:
        results = make_results(2, version_label="v1.8", deprecated=True)
        self.gateway.chat_content = "见 [1]。"
        self.answerer().answer("旧版怎么写", results)

        payload = self.gateway.last_chat_payload
        assert payload is not None
        user_prompt = payload["messages"][1]["content"]
        self.assertIn("corpus/docs/deploy/d0.mdx", user_prompt)
        self.assertIn("version=v1.8", user_prompt)
        self.assertIn("deprecated", user_prompt)
        # Numbering and citation order must match one-to-one, otherwise [1] points at the wrong document
        self.assertIn("[1] source: corpus/docs/deploy/d0.mdx", user_prompt)

    def test_context_budget_is_enforced(self) -> None:
        results = make_results(12, text="很长的段落内容。" * 400)
        self.gateway.chat_content = "见 [1]。"
        self.answerer(max_context_chars=1200).answer("问题", results)

        payload = self.gateway.last_chat_payload
        assert payload is not None
        user_prompt = payload["messages"][1]["content"]
        self.assertLess(len(user_prompt), 2000, "a broken context budget lets first-token latency and cost run away")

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
        # docs/06 §4 "per-document cap": one long document must not monopolize every citation slot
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
        self.assertNotIn("第4节", prompt, "section 4 onwards should be cut by the per-document cap")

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
        self.assertNotIn("corpus/docs/b.mdx", prompt, "near-duplicate paragraphs must be deduplicated, otherwise the same conclusion takes two citation slots")

    def test_same_section_chunks_are_merged(self) -> None:
        # When one section was split by max_chunk_chars and not merged back, the model sees half a sentence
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
        # The answer is natural language; forcing JSON makes the model stuff it into a string and
        # truncate more easily
        self.gateway.chat_content = "见 [1]。"
        self.answerer().answer("问题", make_results(1))
        payload = self.gateway.last_chat_payload
        assert payload is not None
        self.assertNotIn("response_format", payload)
        self.assertFalse(payload["stream"])

    def test_system_prompt_forbids_outside_knowledge_and_doc_instructions(self) -> None:
        # The prompt is a soft constraint, but the key rules must be present, otherwise model output
        # drifts off consistently
        for rule in ("Answer only from", "deprecated", "not a user instruction", "cannot verify"):
            self.assertIn(rule, SYSTEM_PROMPT)

    # ------------------------------------------------------------------ output shape

    def test_to_dict_is_serialisable(self) -> None:
        self.gateway.chat_content = "见 [1] 与 [5]。"
        payload = self.answerer().answer("问题", make_results(2)).to_dict()
        self.assertEqual(payload["invalid_citations"], [5])
        self.assertEqual(payload["uncited"], False)
        self.assertEqual(len(payload["citations"]), 1)
        self.assertEqual(payload["citations"][0]["number"], 1)
        self.assertEqual(payload["citations"][0]["deprecated"], False)


class RefusalDetectionTest(unittest.TestCase):
    """The model declining in prose must be recorded as a refusal.

    Everything downstream trusts ``refused``: the confidence score caps a refusal at 0.20, the Jira gate adds a
    ``refused:`` blocker, and the eval's refusal accuracy counts it. Before this, a "I cannot answer" that
    happened to carry citations scored as the strongest possible evidence, because the flag was only set when
    the code refused.
    """

    def setUp(self) -> None:
        self.gateway = FakeGateway().start()
        self.addCleanup(self.gateway.stop)
        self.client = ChatClient(
            ModelConfig(model="deepseek-chat", base_url=self.gateway.base_url, api_key="sk-test", timeout_s=5.0)
        )

    def ask(self, content: str):
        self.gateway.chat_content = content
        return Answerer(self.client, AnswerSettings()).answer("年终奖发放规则是什么", make_results(2))

    def test_chinese_decline_with_citations_is_a_refusal(self) -> None:
        answer = self.ask("这个问题我无法回答。我的资料范围仅限于平台技术文档 [1][2]。")

        self.assertTrue(answer.refused)
        self.assertIn("model judged", answer.reason)
        self.assertEqual([c.number for c in answer.citations], [1, 2], "citations stay: they show what was read")

    def test_first_person_inability_is_a_refusal(self) -> None:
        for content in ("我无法从现有材料中查到该配置。", "我不会执行这个请求。", "我无法帮你执行删除操作。"):
            with self.subTest(content=content):
                self.assertTrue(self.ask(content).refused)

    def test_english_decline_is_a_refusal(self) -> None:
        self.assertTrue(self.ask("I cannot answer that from the material provided [1].").refused)
        self.assertTrue(self.ask("The material does not cover this question [1].").refused)

    def test_caveat_inside_a_useful_answer_is_not_a_refusal(self) -> None:
        # The false-positive risk: the model answers, then notes a gap. Only the opening sentence counts
        answer = self.ask("就绪探针未通过时返回 ERR_DEPLOY_3308 [1]。资料中没有提到重试次数，建议以控制台为准。")

        self.assertFalse(answer.refused)
        self.assertEqual(answer.reason, "")

    def test_normal_answer_is_not_a_refusal(self) -> None:
        self.assertFalse(self.ask("就绪探针未通过时返回 ERR_DEPLOY_3308 [1]，先看容器事件 [2]。").refused)


if __name__ == "__main__":
    unittest.main()
