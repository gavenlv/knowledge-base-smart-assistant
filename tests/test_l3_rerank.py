"""L3 结构化先验加权的测试。

分两层：

- ``L3SignalTest`` / ``L3RankerTest``：纯单元测试，用手工构造的候选中验证每个信号的语义
  与排序契约（可解释、确定、并列有明确规则）。
- ``L3CorpusTest``：拿 testdata 语料做集成测试，验证 golden/expectations.yaml 里两条
  与 L3 直接相关的断言（标识符召回、废弃降权）。

运行：
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import re
import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.rerank.l3 import (  # noqa: E402
    Candidate,
    L3Config,
    L3Reranker,
    Weights,
    extract_identifiers,
    freshness_score,
    identifier_score,
    rrf_norm,
    title_match_score,
)

TODAY = date(2026, 12, 12)


def make_candidate(
    chunk_id: str,
    rank: int = 1,
    *,
    title: str = "发布策略与就绪探针",
    text: str = "",
    path: str | None = None,
    updated: date | None = TODAY,
    fidelity: float = 1.0,
    deprecated: bool = False,
    version_label: str | None = None,
) -> Candidate:
    return Candidate(
        chunk_id=chunk_id,
        path=path or f"corpus/docs/{chunk_id}.mdx",
        title=title,
        text=text,
        rrf_rank=rank,
        updated=updated,
        fidelity=fidelity,
        deprecated=deprecated,
        version_label=version_label,
    )


class L3SignalTest(unittest.TestCase):
    def test_rrf_norm_bounded_and_monotonic(self) -> None:
        self.assertAlmostEqual(rrf_norm(1), 1.0)
        self.assertLess(rrf_norm(2), rrf_norm(1))
        self.assertLess(rrf_norm(40), rrf_norm(2))
        # 归一化后仍在 (0,1]，与候选集大小无关，便于跨查询比较
        self.assertGreater(rrf_norm(1000), 0.0)
        with self.assertRaises(ValueError):
            rrf_norm(0)

    def test_extract_identifiers(self) -> None:
        tokens = extract_identifiers("ERR_DEPLOY_3308 和 resources.requests.cpu 都要改，v2.3 无关")
        self.assertIn("ERR_DEPLOY_3308", tokens)
        self.assertIn("resources.requests.cpu", tokens)
        # 版本号不是配置字段，必须排除，否则会带来噪声权重
        self.assertNotIn("v2.3", tokens)

    def test_identifier_score_boundary_not_substring(self) -> None:
        self.assertEqual(identifier_score(["resources.requests.cpu"], "配置 resources.requests.cpu 的写法"), 1.0)
        # 子串匹配会让该信号退化成噪声，必须用边界
        self.assertEqual(identifier_score(["resources.requests.cpu"], "配置 resources.requests.cpus 的写法"), 0.0)

    def test_identifier_score_fraction(self) -> None:
        haystack = "见 ERR_IKS_6120 与 Insufficient cpu"
        self.assertEqual(identifier_score(["ERR_IKS_6120", "network.egress.allow"], haystack), 0.5)
        self.assertEqual(identifier_score([], haystack), 0.0)

    def test_identifier_score_is_case_insensitive(self) -> None:
        self.assertEqual(identifier_score(["err_iks_6120"], "报错 ERR_IKS_6120"), 1.0)

    def test_title_match_cjk(self) -> None:
        score = title_match_score(frozenset({"就绪", "绪探", "探针", "针超", "超时"}), "发布策略与就绪探针")
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)
        self.assertEqual(title_match_score(frozenset({"就绪"}), "PG Maker 规格"), 0.0)
        self.assertEqual(title_match_score(frozenset(), "任意标题"), 0.0)

    def test_freshness_buckets(self) -> None:
        self.assertEqual(freshness_score(date(2026, 12, 1), TODAY), 1.0)  # 11 天
        self.assertEqual(freshness_score(date(2026, 8, 1), TODAY), 0.7)  # 133 天
        self.assertEqual(freshness_score(date(2026, 1, 15), TODAY), 0.4)  # 331 天
        self.assertEqual(freshness_score(date(2025, 12, 1), TODAY), 0.15)  # 376 天，超出最后一档
        self.assertEqual(freshness_score(None, TODAY), 0.3)

    def test_freshness_future_date_treated_as_fresh(self) -> None:
        # 未来日期通常是字段写错，按最新处理，不做惩罚
        self.assertEqual(freshness_score(date(2027, 1, 1), TODAY), 1.0)


class L3RankerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.reranker = L3Reranker(as_of=TODAY)

    def test_as_of_is_required(self) -> None:
        # 不读系统时钟：快照日必须显式传入，否则评测与线上会各算一套分数
        with self.assertRaises(TypeError):
            L3Reranker()  # type: ignore[call-arg]

    def test_as_of_pins_result_across_instances(self) -> None:
        pool = [make_candidate("x", rank=1, updated=date(2026, 1, 15))]
        first = L3Reranker(as_of=TODAY).rank("就绪探针", pool)[0].score
        second = L3Reranker(as_of=TODAY).rank("就绪探针", pool)[0].score
        self.assertAlmostEqual(first, second, places=12)
        # 换快照日才会改变新鲜度，这是唯一允许影响结果的时间来源
        newer = L3Reranker(as_of=date(2026, 2, 1)).rank("就绪探针", pool)[0].score
        self.assertGreater(newer, first)

    def test_identifier_dominates_rrf(self) -> None:
        # 名次差的文档只要命中错误码，就应当反超名次好但不命中的文档
        hit = make_candidate("hit", rank=8, text="报错 ERR_DEPLOY_3308：就绪探针未通过")
        near = make_candidate("near", rank=1, text="就绪探针的配置说明")
        results = self.reranker.rank("ERR_DEPLOY_3308 是什么", [near, hit])
        self.assertEqual(results[0].candidate.chunk_id, "hit")

    def test_deprecated_loses_to_current_with_equal_other_signals(self) -> None:
        current = make_candidate("current", rank=1)
        stale = make_candidate("stale", rank=1, deprecated=True, version_label="v1")
        results = self.reranker.rank("就绪探针", [stale, current])
        self.assertEqual([r.candidate.chunk_id for r in results], ["current", "stale"])

    def test_deprecated_keeps_visibility(self) -> None:
        # 降权不等于删除：旧版本用户仍需能查到
        stale = make_candidate("stale", rank=3, deprecated=True)
        results = self.reranker.rank("就绪探针", [make_candidate("a", rank=1), make_candidate("b", rank=2), stale])
        self.assertIn("stale", [r.candidate.chunk_id for r in results])

    def test_deprecated_identifier_hit_does_not_beat_current(self) -> None:
        # 安全不变式：废弃文档即使精确命中标识符、名次也更好，仍不得压过当前版本
        stale = make_candidate("stale", rank=1, text="旧写法 resources.cpu", deprecated=True)
        current = make_candidate("current", rank=3, title="应用清单与 values 参考", text="新写法 resources.requests.cpu")
        results = self.reranker.rank("resources.cpu 还能用吗", [stale, current])
        self.assertEqual(results[0].candidate.chunk_id, "current")
        self.assertGreater(results[1].breakdown.identifier_exact, 0.0)

    def test_breakdown_sums_to_score(self) -> None:
        results = self.reranker.rank(
            "ERR_SCAN_2207 scan.blockOn",
            [make_candidate("x", rank=2, text="scan.blockOn 默认 critical，报错 ERR_SCAN_2207")],
        )
        item = results[0]
        self.assertAlmostEqual(item.breakdown.total(item.weights), item.score, places=9)
        self.assertGreater(item.breakdown.identifier_exact, 0.0)

    def test_score_has_six_explainable_parts(self) -> None:
        results = self.reranker.rank("就绪探针超时", [make_candidate("x", rank=1)])
        parts = results[0].to_dict()["breakdown"]
        self.assertEqual(
            set(parts),
            {"rrf", "identifier", "title", "freshness", "fidelity", "deprecated"},
        )

    def test_deterministic_regardless_of_input_order(self) -> None:
        candidates = [
            make_candidate("c1", rank=2, text="探针"),
            make_candidate("c2", rank=1, text="探针"),
            make_candidate("c3", rank=3, text="探针"),
        ]
        forward = [r.candidate.chunk_id for r in self.reranker.rank("探针", candidates)]
        backward = [r.candidate.chunk_id for r in self.reranker.rank("探针", list(reversed(candidates)))]
        self.assertEqual(forward, backward)
        self.assertEqual(forward, ["c2", "c1", "c3"])

    def test_tie_break_by_chunk_id(self) -> None:
        a = make_candidate("aaa", rank=1, text="同一段文本", title="同一标题", updated=TODAY)
        b = make_candidate("bbb", rank=1, text="同一段文本", title="同一标题", updated=TODAY)
        results = self.reranker.rank("同一标题", [b, a])
        self.assertEqual([r.candidate.chunk_id for r in results], ["aaa", "bbb"])

    def test_candidate_pool_is_capped(self) -> None:
        # 名次 45 的文档即使命中标识符也不参与：L3 不得绕过检索层的候选预算
        pool = [make_candidate(f"c{i}", rank=i, text="普通内容") for i in range(1, 46)]
        pool.append(make_candidate("deep", rank=45, text="ERR_NET_4150 出站被拒"))
        results = self.reranker.rank("ERR_NET_4150", pool)
        self.assertNotIn("deep", [r.candidate.chunk_id for r in results])

    def test_return_k_default_and_override(self) -> None:
        pool = [make_candidate(f"c{i}", rank=i) for i in range(1, 21)]
        self.assertEqual(len(self.reranker.rank("就绪探针", pool)), 12)
        self.assertEqual(len(self.reranker.rank("就绪探针", pool, top_k=3)), 3)

    def test_low_fidelity_ranks_below(self) -> None:
        good = make_candidate("good", rank=1, fidelity=1.0)
        broken = make_candidate("broken", rank=1, fidelity=0.2)
        results = self.reranker.rank("就绪探针", [broken, good])
        self.assertEqual(results[0].candidate.chunk_id, "good")

    def test_empty_and_single_input(self) -> None:
        self.assertEqual(self.reranker.rank("任意", []), [])
        self.assertEqual(len(self.reranker.rank("任意", [make_candidate("only")])), 1)

    def test_query_without_identifiers_is_fine(self) -> None:
        results = self.reranker.rank("怎么配置出站白名单", [make_candidate("x", rank=1)])
        self.assertEqual(results[0].breakdown.identifier_exact, 0.0)

    def test_weights_validation(self) -> None:
        with self.assertRaises(ValueError):
            Weights(rrf=0)
        with self.assertRaises(ValueError):
            Weights(deprecated=0.5)
        with self.assertRaises(ValueError):
            Weights(fidelity=-0.1)
        # 不变式：deprecated ≤ -(identifier + title)，否则废弃文档能压过当前版本
        with self.assertRaises(ValueError):
            Weights(deprecated=-0.5)
        # 放宽 identifier 时下限随之变化，-0.5 在 identifier=0.2、title=0.1 下合法
        Weights(identifier=0.2, title=0.1, deprecated=-0.5)

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            L3Config(candidate_k=10, return_k=20)
        with self.assertRaises(ValueError):
            L3Config(return_k=0)

    def test_candidate_validation(self) -> None:
        with self.assertRaises(ValueError):
            make_candidate("bad", rank=0)
        with self.assertRaises(ValueError):
            make_candidate("bad", rank=1, fidelity=1.5)


# --------------------------------------------------------------------- 语料集成


def split_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    meta: dict[str, str] = {}
    for line in text[3:end].splitlines():
        match = re.match(r"^([a-z_]+):\s*(.*)$", line)
        if match:
            meta[match.group(1)] = match.group(2).strip().strip("'\"")
    return meta, text[end + 4 :]


def first_heading(body: str) -> str | None:
    for line in body.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None


def load_corpus_candidates() -> list[Candidate]:
    """把语料文档转成候选，名次按路径字典序给出。

    刻意让 ``rrf_rank`` 与「哪篇更相关」无关：这样断言通过就只可能来自 L3 的信号，
    而不是上游名次顺手把答案排到了前面。
    """
    docs_root = ROOT / "testdata" / "corpus" / "docs"
    candidates: list[Candidate] = []
    for index, path in enumerate(sorted(docs_root.rglob("*")), start=1):
        if path.suffix not in {".md", ".mdx"}:
            continue
        text = path.read_text(encoding="utf-8")
        meta, body = split_front_matter(text)
        relpath = path.relative_to(ROOT / "testdata").as_posix()

        updated = None
        if meta.get("updated"):
            try:
                updated = date.fromisoformat(meta["updated"])
            except ValueError:
                updated = None

        deprecated = (
            meta.get("deprecated", "").lower() == "true"
            or "本文已停止维护" in body
            or "/archive/" in f"/{relpath}"
        )

        candidates.append(
            make_candidate(
                path.relative_to(docs_root).as_posix(),
                rank=len(candidates) + 1,
                title=meta.get("title") or first_heading(body) or path.stem,
                text=body,
                path=relpath,
                updated=updated,
                deprecated=deprecated,
                version_label=meta.get("platform_version"),
            )
        )
    return candidates


class L3CorpusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.candidates = load_corpus_candidates()
        cls.reranker = L3Reranker(as_of=TODAY)

    def test_corpus_loaded(self) -> None:
        self.assertEqual(len(self.candidates), 20)
        deprecated = {c.chunk_id for c in self.candidates if c.deprecated}
        # 三种信号各覆盖一篇：front-matter / 横幅 / 路径
        self.assertIn("v1/deploy-legacy.mdx", deprecated)
        self.assertIn("v1/values-reference.mdx", deprecated)
        self.assertIn("archive/ingress-v0.md", deprecated)

    def test_identifier_recall_matches_expectations(self) -> None:
        # expectations.yaml: identifierRecall[ERR_IKS_6120].must_hit / topK=5
        results = self.reranker.rank("ERR_IKS_6120 这个错误怎么处理", self.candidates, top_k=5)
        paths = {r.candidate.chunk_id for r in results}
        self.assertIn("ops/troubleshooting-index.mdx", paths)
        self.assertIn("compute/runtime-iks.mdx", paths)

    def test_deprecation_ranking_matches_expectations(self) -> None:
        # expectations.yaml: deprecationRanking（当前版本文档应排在 v1 之前）
        results = self.reranker.rank("resources.cpu 字段含义", self.candidates, top_k=20)
        order = [r.candidate.chunk_id for r in results]
        self.assertLess(order.index("deploy/app-spec-and-values.mdx"), order.index("v1/values-reference.mdx"))

    def test_deprecated_results_carry_flag_for_badge(self) -> None:
        results = self.reranker.rank("旧版部署方式 deploy.yaml", self.candidates, top_k=20)
        legacy = [r for r in results if r.candidate.chunk_id == "v1/deploy-legacy.mdx"]
        self.assertTrue(legacy, "废弃文档必须仍可被检索到")
        self.assertTrue(legacy[0].candidate.deprecated)
        self.assertEqual(legacy[0].to_dict()["version_label"], "v1.8")


if __name__ == "__main__":
    unittest.main()
