"""检索（docs/06 §3 的离线版本）。

四路召回 + RRF 融合：``identifier`` / ``keyword`` / ``trigram`` / ``vector``。
前三路不需要任何外部服务就能跑，是平台支持场景的基本盘（错误码、配置字段）；
第四路（向量）只在嵌入端点可用且索引已建时加入，缺失时行为与三路完全一致。

把向量路做成「可选的第 4 条排名」而不是「替换前三路」，理由在 docs/10 §3：
没有向量不是灾难，没有标识符召回才是。RRF 只吃名次，所以多一路不需要改融合公式。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .llm.client import LLMError
from .rerank.l3 import extract_identifiers, tokenize
from .rerank.pipeline import RerankOutcome, RerankPipeline
from .rerank.types import Candidate
from .settings import RetrievalSettings
from .vector_index import VectorDimMismatch, VectorIndex


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _trigrams(text: str) -> frozenset[str]:
    compact = "".join(text.split())
    if len(compact) < 3:
        return frozenset([compact]) if compact else frozenset()
    return frozenset(compact[i : i + 3] for i in range(len(compact) - 2))


# 三元组召回在半数查询上贡献的是噪声：短查询的每个三元组都太泛，长文档总有匹配片段。
# 减半而不是关掉，是因为它对「同义词写错一个字符」这类模糊场景仍然有效。
_TRIGRAM_WEIGHT = 0.5

# 查询含错误码/配置字段时，标识符路的名次几乎等于事实正确性（docs/06 §3 规则 1）；
# 加倍后它能压过「顺带提到该字段」的文档，而不会压过真正命中的文档。
_IDENTIFIER_WEIGHT = 2.0

# 向量路负责「词面不重合但语义相同」的问题（如「出站白名单」vs 文档里的「允许清单」）。
# 与关键词路同权：它比三元组可靠，但绝不能压过标识符——错误码在语义空间里几乎是随机的，
# 抬高向量权重会直接侵蚀「贴错误码就命中」这条最重要的保证。
_VECTOR_WEIGHT = 1.0


def _identifier_weight(query: str) -> float:
    return _IDENTIFIER_WEIGHT if extract_identifiers(query) else 1.0


@dataclass(frozen=True)
class RecallHit:
    index: int
    score: float


class SearchIndex:
    """内存索引。

    结构刻意简单：155 个 chunk 的量级下，线性扫描比任何倒排结构都快且没有状态。
    真实规模（数十万 chunk）应换成 pgvector + GIN，接口不变。
    """

    def __init__(
        self,
        chunks: Sequence[Mapping[str, Any]],
        as_of: date,
        vectors: VectorIndex | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self.as_of = as_of
        self._vectors = vectors
        self._ids = [str(chunk.get("id") or "") for chunk in self._chunks]
        self._positions = {chunk_id: index for index, chunk_id in enumerate(self._ids) if chunk_id}
        self._terms = [tokenize(f"{c.get('doc_title', '')} {c.get('heading', '')} {c.get('text', '')}") for c in self._chunks]
        self._trigrams = [_trigrams(f"{c.get('heading', '')}{c.get('text', '')}") for c in self._chunks]
        self._df: dict[str, int] = {}
        for terms in self._terms:
            for term in terms:
                self._df[term] = self._df.get(term, 0) + 1
        self._n = max(len(self._chunks), 1)

        # 每篇文档有多少个 chunk：标识符路用它把「提及次数」换算成「这篇文档有多围绕这个字段」
        self._doc_chunks: dict[str, int] = {}
        for chunk in self._chunks:
            doc = str(chunk.get("doc_path", ""))
            self._doc_chunks[doc] = self._doc_chunks.get(doc, 0) + 1

    # ------------------------------------------------------------------ 加载

    @classmethod
    def load(cls, path: Path, *, vectors: VectorIndex | None = None) -> "SearchIndex":
        import json

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload.get("chunks", []), date.fromisoformat(payload["as_of"]), vectors=vectors)

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Mapping[str, Any]]:
        return self._chunks

    @property
    def vectors(self) -> VectorIndex | None:
        return self._vectors

    @property
    def has_vectors(self) -> bool:
        return self._vectors is not None and len(self._vectors) > 0

    def attach_vectors(self, vectors: VectorIndex | None) -> None:
        """替换向量（例如索引重建后热加载）。

        只做整体替换，不做增量合并：向量与 chunk 的对应关系一旦掺入两个批次，
        维度或模型就可能不一致，而那种错误在检索期是静默的（docs/10 §2.3）。
        """
        self._vectors = vectors

    # ------------------------------------------------------------------ 三路召回

    def _identifier_ranking(self, query: str) -> list[RecallHit]:
        """标识符精确命中。

        多篇文档都会「顺带提到」同一个字段名（运行平台页各提一次、错误码总表里出现一次），
        而真正讲这个字段的专页可能只提到同样多次。只按命中比例排序时，这些文档会并列，
        名次由索引顺序（≈ 路径字典序）决定——专页被排到第 8 位，前面全是顺带提及。

        因此并列时用「这篇文档平均每个 chunk 提到该标识符几次」打破：
        专页会把字段反复出现在定义、示例、排障里，顺带提及不会。
        能耗比：不改变分数语义（仍是命中比例），只让并列有业务含义。
        """
        wanted = extract_identifiers(query)
        if not wanted:
            return []

        lowered = [token.lower() for token in wanted]
        matched: list[tuple[int, float, str]] = []
        mentions: dict[str, int] = {}
        for index, chunk in enumerate(self._chunks):
            haystack = f"{chunk.get('doc_title', '')} {chunk.get('heading', '')} {chunk.get('text', '')}".lower()
            hits = sum(1 for token in lowered if token in haystack)
            if not hits:
                continue
            doc = str(chunk.get("doc_path", ""))
            mentions[doc] = mentions.get(doc, 0) + sum(haystack.count(token) for token in lowered)
            matched.append((index, hits / len(lowered), doc))

        centrality = {doc: count / max(self._doc_chunks.get(doc, 1), 1) for doc, count in mentions.items()}
        matched.sort(key=lambda item: (-item[1], -centrality[item[2]], item[0]))
        return [RecallHit(index, score) for index, score, _ in matched]

    def _keyword_ranking(self, query: str) -> list[RecallHit]:
        query_terms = tokenize(query)
        if not query_terms:
            return []
        hits: list[RecallHit] = []
        for index, terms in enumerate(self._terms):
            score = 0.0
            for term in query_terms & terms:
                idf = math.log(1 + self._n / (1 + self._df.get(term, 0)))
                score += idf
            if score > 0:
                hits.append(RecallHit(index, score))
        return sorted(hits, key=lambda h: (-h.score, h.index))

    def _trigram_ranking(self, query: str) -> list[RecallHit]:
        query_grams = _trigrams(query)
        if not query_grams:
            return []
        hits: list[RecallHit] = []
        for index, grams in enumerate(self._trigrams):
            if not grams:
                continue
            overlap = len(query_grams & grams)
            if overlap >= max(2, len(query_grams) // 3):
                hits.append(RecallHit(index, overlap / len(query_grams)))
        return sorted(hits, key=lambda h: (-h.score, h.index))

    def _vector_ranking(self, query_vector: Sequence[float], limit: int) -> list[RecallHit]:
        """语义召回。

        只对「索引里真有向量」的 chunk 给分：新增但尚未嵌入的 chunk 在这里缺席，
        仍然可以被前三路召回——这比因为缺向量就拒绝服务合理得多。
        """
        if self._vectors is None:
            return []
        try:
            scored = self._vectors.search(query_vector, self._ids, limit=limit)
        except VectorDimMismatch:
            # 直接调用 recall 的路径不做静默降级：维度错了就必须让调用方知道。
            # SearchService 会在调用前校验并转成带事件的降级。
            raise
        hits: list[RecallHit] = []
        for chunk_id, score in scored:
            position = self._positions.get(chunk_id)
            if position is not None:
                hits.append(RecallHit(position, score))
        return hits

    # ------------------------------------------------------------------ 融合

    def recall(
        self,
        query: str,
        *,
        limit: int = 40,
        rrf_k: int = 60,
        use_identifier: bool = True,
        use_keyword: bool = True,
        use_trigram: bool = True,
        use_vector: bool = False,
        query_vector: Sequence[float] | None = None,
    ) -> list[Candidate]:
        """四路召回 + 加权 RRF。

        权重不是调参调出来的，对应 docs/06 §3 规则 1「先确定性后语义」：
        查询里出现错误码/配置字段时，标识符路的名次比另外几路可靠得多，因此加倍；
        字符三元组在任何语料上都会产生大量弱相关噪声（短查询尤其明显），因此减半；
        向量与关键词等权。
        其余情况等权，保持「融合而非挑路」的本意。
        """
        weighted: list[tuple[float, list[RecallHit]]] = []
        if use_identifier:
            weighted.append((_identifier_weight(query), self._identifier_ranking(query)))
        if use_keyword:
            weighted.append((1.0, self._keyword_ranking(query)))
        if use_trigram:
            weighted.append((_TRIGRAM_WEIGHT, self._trigram_ranking(query)))
        if use_vector and query_vector is not None:
            weighted.append((_VECTOR_WEIGHT, self._vector_ranking(query_vector, limit)))

        fused: dict[int, float] = {}
        for weight, ranking in weighted:
            for position, hit in enumerate(ranking, start=1):
                fused[hit.index] = fused.get(hit.index, 0.0) + weight / (rrf_k + position)

        # 并列时按文档路径与 chunk id 打破，保证同一查询同一输出
        ordered = sorted(
            fused.items(),
            key=lambda item: (-item[1], self._chunks[item[0]].get("doc_path", ""), self._chunks[item[0]].get("id", "")),
        )[:limit]

        candidates: list[Candidate] = []
        for rank, (index, _) in enumerate(ordered, start=1):
            chunk = self._chunks[index]
            title = chunk.get("doc_title") or ""
            if chunk.get("heading"):
                title = f"{title} · {chunk['heading']}"
            candidates.append(
                Candidate(
                    chunk_id=str(chunk.get("id")),
                    path=str(chunk.get("doc_path")),
                    title=title,
                    text=str(chunk.get("text", "")),
                    rrf_rank=rank,
                    updated=_parse_date(chunk.get("updated")),
                    fidelity=float(chunk.get("fidelity", 1.0)),
                    deprecated=bool(chunk.get("deprecated")),
                    version_label=chunk.get("version_label"),
                    url=str(chunk.get("url") or ""),
                )
            )
        return candidates

    def stats(self) -> dict[str, Any]:
        vector: dict[str, Any] = {"indexed": False, "chunks": 0, "model": "", "dim": 0}
        if self._vectors is not None:
            vector = {
                "indexed": len(self._vectors) > 0,
                "chunks": len(self._vectors),
                "model": self._vectors.model,
                "dim": self._vectors.dim,
            }
        return {
            "chunks": len(self._chunks),
            "documents": len({c.get("doc_path") for c in self._chunks}),
            "as_of": self.as_of.isoformat(),
            "vocabulary": len(self._df),
            "vector": vector,
        }


class SearchService:
    """检索 + 重排的组合入口。上层（API/CLI）只需要这一个类。

    向量路线在这里而不是在 ``SearchIndex`` 里做，因为「查询 → 向量」是一次网络调用，
    属于服务层职责；``SearchIndex`` 保持纯内存、可重复、无 I/O，评测才可复现。

    ``on_event`` 是降级可见性的唯一出口：向量不可用时用户看到的仍是正常结果，
    但运维必须能从事件里看出「今天所有查询都没有语义召回」。
    """

    def __init__(
        self,
        index: SearchIndex,
        pipeline: RerankPipeline,
        settings: RetrievalSettings | None = None,
        *,
        embedder: Any | None = None,
        on_event: Callable[[str, Mapping[str, Any]], None] | None = None,
    ) -> None:
        self._index = index
        self._pipeline = pipeline
        self._settings = settings or RetrievalSettings()
        self._embedder = embedder
        self._on_event = on_event or (lambda name, fields: None)

    @property
    def index(self) -> SearchIndex:
        return self._index

    def search(self, query: str, top_k: int | None = None) -> RerankOutcome:
        outcome, _ = self.search_with_meta(query, top_k=top_k)
        return outcome

    def search_with_meta(self, query: str, top_k: int | None = None) -> tuple[RerankOutcome, dict[str, Any]]:
        """返回 ``(重排结果, 向量路状态)``。

        API 需要把向量路状态放进响应 stats（前端据此提示「语义检索不可用」），
        而这不能靠事后猜——只有真正发过请求才知道是「没配」还是「调失败」。
        """
        settings = self._settings
        use_vector, query_vector, vector_info = self._prepare_vector(query)
        candidates = self._index.recall(
            query,
            limit=settings.candidate_k,
            rrf_k=settings.rrf_k,
            use_identifier=settings.identifier,
            use_keyword=settings.keyword,
            use_trigram=settings.trigram,
            use_vector=use_vector,
            query_vector=query_vector,
        )
        trimmed = [c for c in candidates if c is not None]
        outcome = self._pipeline.rerank(query, trimmed, top_k=top_k or settings.top_k)
        return outcome, vector_info

    # ------------------------------------------------------------------ 向量路

    def _prepare_vector(self, query: str) -> tuple[bool, Sequence[float] | None, dict[str, Any]]:
        """决定这次检索要不要走向量路。

        五个提前返回对应用户能感知到的五种状态，全部要打点：
        - ``disabled``：配置关闭（没有嵌入端点时的默认值）
        - ``no_index``：还没跑 ``scripts/build_vectors.py``
        - ``no_client``：索引有向量但进程没装客户端（配置被改动）
        - ``index_mismatch``：维度或模型不一致，宁可不用也不能算噪声（docs/10 §2.3）
        - ``embed_error``：本次调用失败（超时/鉴权/网关 5xx），下一次仍会重试
        """
        info: dict[str, Any] = {"state": "disabled", "model": "", "dim": 0, "detail": ""}

        def skip(state: str, detail: str, reason: str) -> tuple[bool, None, dict[str, Any]]:
            info.update(state=state, detail=detail)
            self._emit("retrieval.vector_skipped", {"reason": reason, "detail": detail[:200]})
            return False, None, info

        if not self._settings.vector:
            return skip("disabled", "配置关闭", "disabled")

        vectors = self._index.vectors
        if vectors is None or not self._index.has_vectors:
            return skip("no_index", "未构建向量索引", "no_index")

        info.update(model=vectors.model, dim=vectors.dim)

        if self._embedder is None:
            return skip("no_client", "未配置嵌入端点", "no_client")

        embedder_model = str(getattr(self._embedder, "model", "") or "")
        if vectors.model and embedder_model and vectors.model != embedder_model:
            return skip(
                "index_mismatch",
                f"索引模型 {vectors.model} != 当前模型 {embedder_model}",
                "index_mismatch",
            )

        try:
            embedded = self._embedder.embed([query])
        except LLMError as exc:
            return skip("embed_error", f"{type(exc).__name__}: {exc}", "embed_error")

        if not embedded:
            return skip("embed_error", "嵌入端点返回空结果", "embed_error")
        vector = embedded[0]
        if len(vector) != vectors.dim:
            return skip(
                "index_mismatch",
                f"查询维度 {len(vector)} != 索引维度 {vectors.dim}",
                "index_mismatch",
            )

        info["state"] = "used"
        self._emit("retrieval.vector", {"model": vectors.model, "dim": vectors.dim})
        return True, vector, info

    def _emit(self, name: str, fields: Mapping[str, Any]) -> None:
        self._on_event(name, fields)


def format_hits(outcome: RerankOutcome, limit: int = 5) -> Iterable[str]:
    for rank, item in enumerate(outcome.results[:limit], start=1):
        flag = " [废弃]" if item.candidate.deprecated else ""
        yield f"{rank}. [{item.tier}] {item.candidate.path} · {item.candidate.title}{flag}  score={item.score:.3f}"
