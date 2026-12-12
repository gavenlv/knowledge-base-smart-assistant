"""L3 重排：模型不可用时的结构化先验加权。

对应 docs/10 §4.3。三条硬约束：

1. **纯计算**：不做任何 I/O、不调模型、不读时间以外的外部状态。因此它可以被单元测试
   完整覆盖，也可以在请求路径上以微秒级成本执行。
2. **可解释**：每一项分数都能单独取出来（``ScoredCandidate.breakdown``）。线上出现
   「为什么这篇排第一」时必须能当场回答，否则无法修复。
3. **确定性**：同一输入必得同一输出。并列时按 ``(rrf_rank, chunk_id)`` 显式打破，
   不依赖 dict 顺序或排序算法的隐式稳定性。

分数构成（w6 为负值）：

    score = w1·rrf_norm + w2·identifier_exact + w3·title_match
          + w4·freshness + w5·fidelity + w6·deprecated_penalty

各项取值范围均为 [0, 1]，因此 score 的理论区间为 [-1.1, 2.5]；默认权重下实际观测区间约 [-0.2, 2.5]。
分数只用于**同一查询内部**排序与打点，不跨查询比较绝对值。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Iterable, Sequence

from .types import Candidate, RankedCandidate

__all__ = [
    "Candidate",
    "L3Config",
    "L3Reranker",
    "ScoredCandidate",
    "Weights",
    "Breakdown",
    "extract_identifiers",
    "has_legacy_intent",
    "tokenize",
    "rrf_norm",
    "freshness_score",
    "identifier_score",
    "title_match_score",
]


# --------------------------------------------------------------------------- 抽取

# 错误码：ERR_<DOMAIN>_<4 位数字>，与 testdata 语料中的 10 个错误码同构
_ERROR_CODE_RE = re.compile(r"ERR_[A-Z]+_\d{4}")

# 点分字段：resources.requests.cpu、network.egress.allow 一类
_DOTTED_RE = re.compile(r"(?<![\w.])[a-z][A-Za-z0-9]*(?:\.[A-Za-z0-9]+)+(?![\w.])")

# v2.3 / v1 这类版本号不是配置字段，需要排除，否则会引入噪声权重
_VERSION_LIKE_RE = re.compile(r"^v\d+(?:\.\d+)*$")

_ASCII_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_+.-]*")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def extract_identifiers(text: str) -> tuple[str, ...]:
    """从查询里抽出「确定性证据」：错误码与点分配置字段。

    这两类 token 命中与否几乎等价于事实正确与否，因此单独给权重；
    向量检索对它们不敏感（错误码在语义空间里几乎是随机的），这也是 L3 必须存在的理由之一。
    """
    found: list[str] = list(_ERROR_CODE_RE.findall(text))
    for token in _DOTTED_RE.findall(text):
        if _VERSION_LIKE_RE.match(token):
            continue
        found.append(token)

    unique: list[str] = []
    for token in found:
        if token not in unique:
            unique.append(token)
    return tuple(unique)


def _terms(text: str) -> frozenset[str]:
    """轻量分词：ASCII 词 + 中文二元组。

    刻意不引入分词依赖：L3 是降级路径，降级路径引入新依赖等于多一个可能失效的环节。
    中文二元组对「就绪探针」「出站白名单」这类复合名词的召回已经够用。
    """
    lowered = text.lower()
    terms: set[str] = {t for t in _ASCII_WORD_RE.findall(lowered) if len(t) >= 2}
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            terms.add(run)
        else:
            terms.update(run[i : i + 2] for i in range(len(run) - 1))
    return frozenset(terms)


def tokenize(text: str) -> frozenset[str]:
    """对外暴露的分词入口（检索侧与标题匹配共用同一套切分，避免两处口径不一致）。"""
    return _terms(text)


# 「问的是旧版本」的中文标记。只认明确指向旧版本的说法，不认「版本」这类泛词，
# 否则「v2 和 v1 的区别」之外的大量问题都会被误判成旧版意图。
_LEGACY_MARKERS: tuple[str, ...] = ("旧版", "老版本", "旧写法", "历史版本", "已废弃", "停止维护", "迁移前")
_LEGACY_VERSION_RE = re.compile(r"^v1(?:\.\d+)*$")


def has_legacy_intent(query: str) -> bool:
    """查询是否在显式询问旧版本。

    存在的理由：废弃惩罚（``w6 = -1.1``）保护的是「没说要旧版」的默认查询——用户按过期字段
    配置就是 R11 的故障入口。但反过来，用户明确问「v1 的 deploy.yaml 怎么写」时，旧文档
    正是他需要的答案；此时若仍按 -1.1 扣分，旧文档会被一堆只偶然提到该字段的当前文档压住，
    等于把知识删掉。docs/10 §4.3.2 记录了这个取舍。

    判定刻意保守（宁可漏判，不可误判）：漏判只是回到默认的废弃降权，误判则会让废弃文档
    出现在「现在该怎么配」这类问题的前排。
    """
    if any(marker in query for marker in _LEGACY_MARKERS):
        return True
    return any(_LEGACY_VERSION_RE.match(term) for term in _terms(query))


# --------------------------------------------------------------------------- 各项信号


def rrf_norm(rank: int, k: int = 60) -> float:
    """把融合名次归一化到 (0, 1]。

    标准 RRF 为 1/(k+rank)，除以 rank=1 时的最大值 1/(k+1)，得到与候选集大小无关的
    相对分数。这样 L3 的分数在不同查询之间可比，便于打点与阈值告警。
    """
    if rank < 1:
        raise ValueError(f"rank 必须从 1 开始，收到 {rank}")
    if k < 1:
        raise ValueError(f"rrf_k 必须为正，收到 {k}")
    return (k + 1) / (k + rank)


def identifier_score(query_identifiers: Sequence[str], haystack: str) -> float:
    """查询标识符在候选文本中的精确命中比例。

    使用边界匹配而非子串匹配：``resources.cpu`` 不应匹配 ``resources.cpus``，
    否则该信号会退化成噪声。
    """
    if not query_identifiers:
        return 0.0

    hits = 0
    for token in query_identifiers:
        pattern = r"(?<![\w.])" + re.escape(token) + r"(?![\w.])"
        if re.search(pattern, haystack, re.IGNORECASE):
            hits += 1
    return hits / len(query_identifiers)


def title_match_score(query_terms: frozenset[str], title: str) -> float:
    """标题对查询关键词的覆盖率。

    只看标题不看正文：正文的语义相关性由向量路负责，L3 补的是「标题即结论」这一强先验
    （章节标题是作者对内容最高密度的压缩）。
    """
    if not query_terms:
        return 0.0
    title_terms = _terms(title)
    if not title_terms:
        return 0.0
    return len(query_terms & title_terms) / len(query_terms)


# (天数上限, 分值)，自上而下匹配；超出最后一档按 STALE 计
_FRESHNESS_BUCKETS: tuple[tuple[int, float], ...] = ((90, 1.0), (180, 0.7), (365, 0.4))
_FRESHNESS_UNKNOWN = 0.3
_FRESHNESS_STALE = 0.15


def freshness_score(updated: date | None, as_of: date) -> float:
    """按文档 updated 距今的天数分段衰减。

    ``as_of`` 是**索引快照日**，不是查询日。这是刻意的：以查询日为基准会让同一份语料在
    不同日期跑出不同排序，评测不可复现、也无法解释「指标为什么昨天还好今天掉了」。
    以快照日为基准后，新鲜度变成一个静态先验——同一份索引的任何查询、任何时刻结果都一致。

    分段而非连续衰减：连续衰减会让天数跨档变成渐变，而跨档本身才是有意义的信号
    （例如文档从半年未更新变成一年多未更新）。
    """
    if updated is None:
        return _FRESHNESS_UNKNOWN

    age = (as_of - updated).days
    if age < 0:
        # 未来日期通常意味着文档时间字段写错，按最新处理而不做惩罚
        age = 0
    for limit, value in _FRESHNESS_BUCKETS:
        if age <= limit:
            return value
    return _FRESHNESS_STALE


# --------------------------------------------------------------------------- 数据结构


@dataclass(frozen=True)
class Weights:
    """六项权重。

    初值来自 docs/10 §4.3，并且有一条**由语义推导出来**的不变式（不是调参调出来的）：

        deprecated ≤ -(identifier + title)

    含义：废弃文档即使精确命中了错误码或字段名、并且标题完全匹配，也不得压过当前版本文档。
    否则「旧文档 + 命中标识符」会稳定排在新文档之前——这正是 R11（用户按过期配置上线导致故障）
    的入口。``__post_init__`` 会强制这条不变式，避免校准实验把安全边界悄悄改掉。
    """

    rrf: float = 1.0
    identifier: float = 0.8
    title: float = 0.3
    freshness: float = 0.2
    fidelity: float = 0.2
    deprecated: float = -1.1

    def __post_init__(self) -> None:
        if self.rrf <= 0:
            raise ValueError("rrf 权重必须为正：它是排序基线，去掉后其余信号失去参照")
        for name in ("identifier", "title", "freshness", "fidelity"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} 权重不得为负")

        floor = -(self.identifier + self.title)
        if self.deprecated > floor:
            raise ValueError(
                f"deprecated 权重必须 ≤ {floor}（= -(identifier + title)），收到 {self.deprecated}；"
                "否则废弃文档命中标识符后可压过当前版本文档"
            )


@dataclass(frozen=True)
class Breakdown:
    """六项原始分值（未加权），用于解释与打点。"""

    rrf_norm: float
    identifier_exact: float
    title_match: float
    freshness: float
    fidelity: float
    deprecated_penalty: float

    def weighted(self, weights: Weights) -> dict[str, float]:
        return {
            "rrf": weights.rrf * self.rrf_norm,
            "identifier": weights.identifier * self.identifier_exact,
            "title": weights.title * self.title_match,
            "freshness": weights.freshness * self.freshness,
            "fidelity": weights.fidelity * self.fidelity,
            "deprecated": weights.deprecated * self.deprecated_penalty,
        }

    def total(self, weights: Weights) -> float:
        return sum(self.weighted(weights).values())


@dataclass(frozen=True)
class ScoredCandidate:
    candidate: Candidate
    score: float
    breakdown: Breakdown
    weights: Weights = field(default_factory=Weights)

    def to_dict(self) -> dict[str, object]:
        """给日志与调试接口用：必须能完整还原这次排序的依据。"""
        return {
            "chunk_id": self.candidate.chunk_id,
            "path": self.candidate.path,
            "title": self.candidate.title,
            "score": round(self.score, 6),
            "rrf_rank": self.candidate.rrf_rank,
            "deprecated": self.candidate.deprecated,
            "version_label": self.candidate.version_label,
            "breakdown": {k: round(v, 6) for k, v in self.breakdown.weighted(self.weights).items()},
        }

    def to_ranked(self) -> RankedCandidate:
        """转成三档统一的输出结构，供 pipeline 混合返回。"""
        return RankedCandidate(
            candidate=self.candidate,
            score=self.score,
            tier="L3",
            breakdown=self.breakdown.weighted(self.weights),
        )


@dataclass(frozen=True)
class L3Config:
    """L3 的运行参数。

    候选 40 / 返回 12 是 docs/10 §4.3 的配套调整：没有模型判断精度时用更大的召回面换命中率，
    代价由上下文预算承担（4.5k token）。这两个数字与权重必须一起改，单独改会破坏取舍。
    """

    weights: Weights = field(default_factory=Weights)
    candidate_k: int = 40
    return_k: int = 12
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if self.candidate_k < 1:
            raise ValueError("candidate_k 必须 ≥ 1")
        if self.return_k < 1:
            raise ValueError("return_k 必须 ≥ 1")
        if self.return_k > self.candidate_k:
            # 允许，但只在显式配置错误时出现；不静默修正，避免掩盖配置问题
            raise ValueError("return_k 不得大于 candidate_k")


# --------------------------------------------------------------------------- 重排器


class L3Reranker:
    """结构化先验加权重排。

    用法::

        reranker = L3Reranker(as_of=index_snapshot_date)
        results = reranker.rank("ERR_DEPLOY_3308 怎么排查", candidates)
        results[0].to_dict()   # 事件日志里能直接看出每一项贡献

    ``as_of`` 是索引快照日，**必须显式传入**，不读系统时钟。新鲜度因此是索引的静态属性：
    同一份索引在任何时刻、任何机器上重排，结果完全相同。若放开成 ``date.today()``，
    评测与线上会各算一套分数，「昨天指标好今天崩」将无法定位。
    """

    def __init__(self, as_of: date, config: L3Config | None = None) -> None:
        self._config = config or L3Config()
        self._as_of = as_of

    @property
    def config(self) -> L3Config:
        return self._config

    @property
    def as_of(self) -> date:
        return self._as_of

    def rank(
        self,
        query: str,
        candidates: Iterable[Candidate],
        top_k: int | None = None,
    ) -> list[ScoredCandidate]:
        """对候选池重排并返回前 ``top_k``（默认 ``config.return_k``）条。

        先按 ``rrf_rank`` 截到 ``candidate_k`` 再计分：超出候选池的文档即使标识符命中
        也不参与排序，这是刻意的——否则 L3 会绕过检索层的候选预算，把上下文撑爆。
        """
        limit = self._config.return_k if top_k is None else top_k
        if limit < 1:
            raise ValueError("top_k 必须 ≥ 1")

        query_identifiers = extract_identifiers(query)
        query_terms = _terms(query)
        # 问的是旧版本时关掉废弃惩罚：此时「旧文档」正是用户要的答案
        penalise_deprecated = not has_legacy_intent(query)

        pool = sorted(candidates, key=lambda c: (c.rrf_rank, c.chunk_id))[: self._config.candidate_k]

        scored: list[ScoredCandidate] = []
        for candidate in pool:
            breakdown = Breakdown(
                rrf_norm=rrf_norm(candidate.rrf_rank, self._config.rrf_k),
                identifier_exact=identifier_score(query_identifiers, candidate.haystack),
                title_match=title_match_score(query_terms, candidate.title),
                freshness=freshness_score(candidate.updated, self._as_of),
                fidelity=candidate.fidelity,
                deprecated_penalty=1.0 if candidate.deprecated and penalise_deprecated else 0.0,
            )
            scored.append(
                ScoredCandidate(
                    candidate=candidate,
                    score=breakdown.total(self._config.weights),
                    breakdown=breakdown,
                    weights=self._config.weights,
                )
            )

        # 并列时优先上游名次，其次 chunk_id：与候选集顺序无关，保证同一输入同一输出
        scored.sort(key=lambda s: (-round(s.score, 9), s.candidate.rrf_rank, s.candidate.chunk_id))
        return scored[:limit]

    def explain(self, query: str, candidates: Iterable[Candidate], top_k: int | None = None) -> list[dict]:
        """``rank`` 的日志友好版本。"""
        return [item.to_dict() for item in self.rank(query, candidates, top_k=top_k)]
