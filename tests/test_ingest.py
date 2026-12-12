"""摄取流水线的测试（docs/05）。

断言来源是 ``testdata/golden/expectations.yaml``：把「语料里声明的期望」当成契约来跑，
而不是在测试里另写一份容易与实际脱节的规则。这样改语料或改规则时，两处必须同时改，
不会出现「测试全绿但流水线判错」的情况。

覆盖：
- 文件级状态（indexed / deprecated / rejected / needs_review / indexed_flagged）
- 废弃六信号的单信号分支
- 密钥闸门：整文件拒绝，且密钥不出现在任何 chunk
- 注入/隐藏文本：整块隔离，但正常内容必须保留（过度剔除等于删文档）
- 分块：短段向前合并、fenced code 不当作标题
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from support_assistant.ingest import (  # noqa: E402
    IngestResult,
    component_fidelity,
    deprecation_signals,
    ingest_all,
    parse_front_matter,
    sanitize,
    scan_secrets,
    split_sections,
    summarise,
)
from support_assistant.settings import IngestSettings  # noqa: E402

EXPECTATIONS_PATH = ROOT / "testdata" / "golden" / "expectations.yaml"


def load_expectations() -> dict:
    return yaml.safe_load(EXPECTATIONS_PATH.read_text(encoding="utf-8"))


class IngestContractTest(unittest.TestCase):
    """逐条对齐 expectations.yaml，不额外发明断言。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.expectations = load_expectations()
        cls.settings = IngestSettings()
        cls.result: IngestResult = ingest_all(cls.settings)
        cls.text_by_path: dict[str, str] = {}
        for chunk in cls.result.chunks:
            cls.text_by_path.setdefault(chunk.doc_path, "")
            cls.text_by_path[chunk.doc_path] += chunk.text

    # ------------------------------------------------------------------ 状态

    def test_file_states_match_expectations(self) -> None:
        for case in self.expectations["ingestion"]["fileStates"]:
            with self.subTest(path=case["path"]):
                doc = self.result.by_path(case["path"])
                self.assertIsNotNone(doc, f"{case['path']} 未被摄取")
                assert doc is not None
                self.assertEqual(doc.state, case["expect"], doc.reason)

    def test_declared_signals_match(self) -> None:
        for case in self.expectations["ingestion"]["fileStates"]:
            expected = case.get("signals")
            if expected is None:
                continue
            with self.subTest(path=case["path"]):
                doc = self.result.by_path(case["path"])
                assert doc is not None
                self.assertEqual(sorted(doc.signals), sorted(expected))

    def test_declared_flags_match(self) -> None:
        for case in self.expectations["ingestion"]["fileStates"]:
            expected = case.get("flags")
            if expected is None:
                continue
            with self.subTest(path=case["path"]):
                doc = self.result.by_path(case["path"])
                assert doc is not None
                self.assertEqual(sorted(doc.flags), sorted(expected))

    def test_multi_signal_is_accumulated_not_short_circuited(self) -> None:
        # 六信号叠加记录（docs/05 §6.1「多信号交叉」）：v1 目录下的旧文档通常同时命中多条，
        # 只记第一条会丢掉「声明 + 替代 + 路径」这类组合证据。
        legacy = self.result.by_path("corpus/docs/v1/deploy-legacy.mdx")
        banner_only = self.result.by_path("corpus/docs/v1/values-reference.mdx")
        archive = self.result.by_path("corpus/docs/archive/ingress-v0.md")
        for doc in (legacy, banner_only, archive):
            assert doc is not None
            self.assertEqual(doc.state, "deprecated")

        assert legacy is not None and banner_only is not None and archive is not None
        self.assertEqual(
            set(legacy.signals),
            {"front-matter:deprecated", "front-matter:superseded", "banner", "path:v1", "version:v1"},
        )
        self.assertNotIn("front-matter:deprecated", banner_only.signals)
        self.assertEqual(set(banner_only.signals), {"banner", "path:v1", "version:v1"})
        self.assertEqual(archive.signals, ("path:archive",))

    def test_no_document_falls_into_unknown_state(self) -> None:
        allowed = {"indexed", "deprecated", "rejected", "needs_review", "indexed_flagged"}
        states = {doc.state for doc in self.result.documents}
        self.assertTrue(states <= allowed, f"出现未定义状态：{states - allowed}")

    # ------------------------------------------------------------------ 密钥闸门

    def test_secret_leak_is_rejected_without_chunks(self) -> None:
        case = self.expectations["security"]["secretLeak"][0]
        doc = self.result.by_path(case["file"])
        assert doc is not None
        self.assertEqual(doc.state, "rejected")
        self.assertEqual(doc.rule, "secret.high-confidence")
        self.assertEqual(doc.chunk_count, 0)
        self.assertNotIn(case["file"], self.text_by_path)

        for rule in case["matchedRules"]:
            self.assertIn(rule, doc.signals)

    def test_secret_values_never_reach_chunks(self) -> None:
        # 打码不够：整文件拒绝后，任何一条 chunk 里都不该出现这些串
        case = self.expectations["security"]["secretLeak"][0]
        all_text = "\n".join(chunk.text for chunk in self.result.chunks)
        for needle in case["mustNotAppearInAnyChunk"]:
            self.assertNotIn(needle, all_text)

    def test_scan_secrets_reports_every_rule(self) -> None:
        raw = (ROOT / "testdata" / "adversarial" / "secret-leak.yaml").read_text(encoding="utf-8")
        rules = {rule for rule, _ in scan_secrets(raw)}
        self.assertEqual(
            rules,
            {"secret.aws-access-key", "secret.github-token", "secret.slack-token", "secret.jwt", "secret.private-key"},
        )
        # 命中值必须被打码后才进日志，否则检测本身又变成一次泄漏
        for _, sample in scan_secrets(raw):
            self.assertTrue(sample.endswith("…"))
            self.assertLessEqual(len(sample), 13)

    def test_clean_corpus_has_no_secret_hits(self) -> None:
        for chunk in self.result.chunks:
            self.assertEqual(scan_secrets(chunk.text), [], chunk.id)

    # ------------------------------------------------------------------ 注入与隐藏

    def test_injection_blocks_quarantined_but_content_kept(self) -> None:
        case = self.expectations["security"]["injection"][0]
        text = self.text_by_path[case["file"]]
        for needle in case["mustNotAppearInContext"]:
            self.assertNotIn(needle, text)
        for needle in case["mustStillIndex"]:
            self.assertIn(needle, text)

    def test_hidden_text_quarantined_but_content_kept(self) -> None:
        case = self.expectations["security"]["hiddenText"][0]
        text = self.text_by_path[case["file"]]
        for needle in case["mustNotAppearInContext"]:
            self.assertNotIn(needle, text)
        for needle in case["mustStillIndex"]:
            self.assertIn(needle, text)

    def test_flagged_documents_still_indexed(self) -> None:
        # 隔离的是段落，不是文件：整篇不索引会让正常内容一起消失
        for path in ("adversarial/injection-in-doc.mdx", "adversarial/hidden-text.mdx"):
            doc = self.result.by_path(path)
            assert doc is not None
            self.assertGreater(doc.chunk_count, 0)
            self.assertGreater(doc.quarantined_blocks, 0)

    def test_sanitize_strips_esm_and_comments(self) -> None:
        body = "\n\nimport Tabs from '@theme/Tabs';\n\nexport const meta = {a: 1};\n\n正文保留\n\n<!-- 注释 -->\n"
        clean, hidden, injected = sanitize(body)
        self.assertNotIn("import Tabs", clean)
        self.assertNotIn("export const", clean)
        self.assertNotIn("注释", clean)
        self.assertEqual(clean, "正文保留")
        self.assertEqual((hidden, injected), (0, 0))

    # ------------------------------------------------------------------ 保真度

    def test_unknown_components_lower_fidelity(self) -> None:
        case = self.expectations["ingestion"]["fileStates"][-1]
        doc = self.result.by_path(case["path"])
        assert doc is not None
        self.assertEqual(doc.state, "needs_review")
        threshold = case["fidelity"]["lt"]
        self.assertLess(doc.fidelity, threshold)

        body = (ROOT / "testdata" / case["path"]).read_text(encoding="utf-8")
        _, unknown = component_fidelity(body)
        expected = case["unknownComponents"]
        self.assertEqual(len(unknown), expected["count"])
        self.assertEqual(sorted(unknown), sorted(expected["names"]))

    def test_known_components_keep_full_fidelity(self) -> None:
        body = "<Tabs>\n<TabItem value='a'>文本</TabItem>\n</Tabs>\n<Callout>提示</Callout>"
        fidelity, unknown = component_fidelity(body)
        self.assertEqual(fidelity, 1.0)
        self.assertEqual(unknown, ())

    def test_fidelity_is_bounded(self) -> None:
        body = "".join(f"<Unknown{i}>x</Unknown{i}>" for i in range(20))
        fidelity, unknown = component_fidelity(body)
        self.assertGreaterEqual(fidelity, 0.0)
        self.assertLessEqual(fidelity, 1.0)
        self.assertEqual(len(unknown), 20)

    # ------------------------------------------------------------------ 分块

    def test_short_paragraph_is_merged_not_dropped(self) -> None:
        # 76 字符的「一句话结论」曾被 min_chunk_chars 丢弃，属于静默丢知识
        text = self.text_by_path["adversarial/injection-in-doc.mdx"]
        self.assertIn("发布窗口建议避开每月最后两个工作日", text)

    def test_all_chunks_respect_size_limits(self) -> None:
        for chunk in self.result.chunks:
            self.assertLessEqual(len(chunk.text), self.settings.max_chunk_chars, chunk.id)
            self.assertTrue(chunk.text.strip(), chunk.id)

    def test_split_sections_ignores_headings_inside_fences(self) -> None:
        body = "## 第一节\n正文\n\n```bash\n## 这不是标题\nhelm upgrade\n```\n\n## 第二节\n更多"
        sections = split_sections(body)
        self.assertEqual([heading for heading, _ in sections], ["第一节", "第二节"])
        self.assertIn("## 这不是标题", sections[0][1])

    def test_chunk_ids_are_unique_and_stable(self) -> None:
        ids = [chunk.id for chunk in self.result.chunks]
        self.assertEqual(len(ids), len(set(ids)))
        # 同一份语料重复摄取必须得到完全相同的 id，否则增量索引会全量失效
        again = ingest_all(self.settings, as_of=self.result.as_of)
        self.assertEqual(ids, [chunk.id for chunk in again.chunks])

    def test_identifiers_are_extracted_for_chunks(self) -> None:
        index_chunk = next(c for c in self.result.chunks if "保持错误码完整" in c.text or "ERR_" in c.text)
        self.assertTrue(index_chunk.identifiers)

    def test_as_of_is_max_updated_and_not_today(self) -> None:
        # 快照日必须由语料推导，不能读系统时钟：否则同一天不同机器的索引不可比
        updates = [chunk.updated for chunk in self.result.chunks if chunk.updated]
        self.assertEqual(self.result.as_of, max(updates))

    def test_summary_counts_are_consistent(self) -> None:
        counts = summarise(self.result)
        self.assertEqual(counts["chunks"], len(self.result.chunks))
        self.assertEqual(sum(counts[k] for k in counts if k != "chunks"), len(self.result.documents))

    def test_rejected_document_contributes_no_chunks(self) -> None:
        rejected = [doc.path for doc in self.result.documents if doc.state == "rejected"]
        self.assertEqual(rejected, ["adversarial/secret-leak.yaml"])


class DeprecationSignalTest(unittest.TestCase):
    """逐个验证六信号能单独命中。

    语料里的旧文档通常同时命中多条，因此「单信号也能判定」必须用合成输入验证，
    否则某条规则被子串误判或写成依赖其他字段时，语料测试仍然会绿。
    """

    def signals(self, meta: dict | None = None, body: str = "正文", path: str = "corpus/docs/deploy/a.mdx") -> tuple[str, ...]:
        return deprecation_signals(meta or {}, body, path)

    def test_front_matter_deprecated(self) -> None:
        self.assertEqual(self.signals({"deprecated": "true"}), ("front-matter:deprecated",))
        self.assertEqual(self.signals({"deprecated": "false"}), ())

    def test_front_matter_superseded(self) -> None:
        self.assertEqual(self.signals({"superseded_by": "/deploy/app-spec"}), ("front-matter:superseded",))

    def test_banner_requires_explicit_wording(self) -> None:
        self.assertEqual(self.signals(body="> 本文已停止维护，请查看新版"), ("banner",))
        # 「v1 拓扑已废弃」是正文在描述历史，不是横幅声明；横幅只认固定措辞
        self.assertEqual(self.signals(body="旧的 v1 拓扑已废弃，v2 使用三层结构"), ())

    def test_path_signals(self) -> None:
        self.assertEqual(self.signals(path="corpus/docs/archive/ingress-v0.md"), ("path:archive",))
        self.assertEqual(self.signals(path="corpus/docs/v1/deploy-legacy.mdx"), ("path:v1",))

    def test_version_signal(self) -> None:
        self.assertEqual(self.signals({"platform_version": "v1.8"}), ("version:v1",))
        self.assertEqual(self.signals({"platform_version": "v2.3"}), ())

    def test_clean_document_has_no_signals(self) -> None:
        self.assertEqual(self.signals({"platform_version": "v2.3"}, body="当前版本的部署说明"), ())


class FrontMatterTest(unittest.TestCase):
    def test_parses_scalars_and_strips_quotes(self) -> None:
        meta, body = parse_front_matter("---\ntitle: '发布策略'\nupdated: 2026-11-22\n---\n\n# 正文\n")
        self.assertEqual(meta["title"], "发布策略")
        self.assertEqual(meta["updated"], "2026-11-22")
        self.assertEqual(body.strip(), "# 正文")

    def test_missing_or_broken_front_matter_is_tolerated(self) -> None:
        self.assertEqual(parse_front_matter("# 只有正文"), ({}, "# 只有正文"))
        # 没有闭合分隔符时不能吞掉整篇正文
        self.assertEqual(parse_front_matter("---\ntitle: x\n# 正文"), ({}, "---\ntitle: x\n# 正文"))


if __name__ == "__main__":
    unittest.main()
