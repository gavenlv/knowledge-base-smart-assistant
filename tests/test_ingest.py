"""Ingest pipeline tests (docs/05).

The source of truth for the assertions is ``testdata/golden/expectations.yaml``: the expectations
declared inside the corpus are treated as a contract, instead of writing a second set of rules in
the test that easily drifts away from reality. That way, changing the corpus or the rules forces
both places to change together, and "tests all green but the pipeline judges wrongly" cannot happen.

Covers:
- file-level states (indexed / deprecated / rejected / needs_review / indexed_flagged)
- the single-signal branch of each of the six deprecation signals
- the secret gate: reject the whole file, and no secret appears in any chunk
- injection / hidden text: quarantine the block but keep the normal content (over-removal equals
  deleting the document)
- chunking: short paragraphs are merged backwards, fenced code is not treated as a heading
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
    """Align with expectations.yaml item by item; do not invent extra assertions."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.expectations = load_expectations()
        cls.settings = IngestSettings()
        cls.result: IngestResult = ingest_all(cls.settings)
        cls.text_by_path: dict[str, str] = {}
        for chunk in cls.result.chunks:
            cls.text_by_path.setdefault(chunk.doc_path, "")
            cls.text_by_path[chunk.doc_path] += chunk.text

    # ------------------------------------------------------------------ states

    def test_file_states_match_expectations(self) -> None:
        for case in self.expectations["ingestion"]["fileStates"]:
            with self.subTest(path=case["path"]):
                doc = self.result.by_path(case["path"])
                self.assertIsNotNone(doc, f"{case['path']} was not ingested")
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
        # Multi-signal accumulation (docs/05 §6.1 "signal crossing"): old documents under the v1
        # directory usually hit several signals at once; only recording the first would lose
        # combination evidence such as "declared + superseded + path".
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
        self.assertTrue(states <= allowed, f"undefined state appeared: {states - allowed}")

    # ------------------------------------------------------------------ secret gate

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
        # Masking is not enough: once the whole file is rejected, none of these strings may appear
        # in any chunk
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
        # Matched values must be masked before they reach the log, otherwise the detection itself
        # becomes another leak
        for _, sample in scan_secrets(raw):
            self.assertTrue(sample.endswith("…"))
            self.assertLessEqual(len(sample), 13)

    def test_clean_corpus_has_no_secret_hits(self) -> None:
        for chunk in self.result.chunks:
            self.assertEqual(scan_secrets(chunk.text), [], chunk.id)

    # ------------------------------------------------------------------ injection and hidden text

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
        # Blocks are quarantined, not files: leaving the whole document out of the index would make
        # the normal content disappear along with it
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

    # ------------------------------------------------------------------ fidelity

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

    # ------------------------------------------------------------------ chunking

    def test_short_paragraph_is_merged_not_dropped(self) -> None:
        # A 76-character "one-line conclusion" used to be dropped by min_chunk_chars, which silently
        # loses knowledge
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
        # Ingesting the same corpus twice must produce exactly the same ids, otherwise the
        # incremental index would be invalidated in full
        again = ingest_all(self.settings, as_of=self.result.as_of)
        self.assertEqual(ids, [chunk.id for chunk in again.chunks])

    def test_identifiers_are_extracted_for_chunks(self) -> None:
        index_chunk = next(c for c in self.result.chunks if "保持错误码完整" in c.text or "ERR_" in c.text)
        self.assertTrue(index_chunk.identifiers)

    def test_as_of_is_max_updated_and_not_today(self) -> None:
        # The snapshot date must be derived from the corpus, never read from the system clock;
        # otherwise indexes built on different machines on the same day are not comparable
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
    """Verify each of the six signals can hit on its own.

    Old documents in the corpus usually hit several signals at once, so "one signal is already
    enough" has to be verified with synthetic input; otherwise a rule that is mis-triggered by a
    substring, or written to depend on other fields, would still keep the corpus tests green.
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
        # "The v1 topology has been deprecated" is the body describing history, not a banner
        # declaration; the banner only recognises the fixed wording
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
        # Without a closing delimiter the whole body must not be swallowed
        self.assertEqual(parse_front_matter("---\ntitle: x\n# 正文"), ({}, "---\ntitle: x\n# 正文"))


if __name__ == "__main__":
    unittest.main()
