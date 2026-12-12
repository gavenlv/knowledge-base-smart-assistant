#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建向量索引：chunk 索引 → ``/embeddings`` → ``data/index/vectors.json``。

这一步是「向量召回」的开关：不跑它，检索就是三路词法版本（行为与以前完全一致）；
跑完并保留 ``embed.enabled=true``，第四次召回（语义）才会加入 RRF。

用法：
    python scripts/build_vectors.py                 # 全量重建
    python scripts/build_vectors.py --limit 5       # 先小样本验证端点与维度
    python scripts/build_vectors.py --check         # 只校验现有向量是否与 chunk 对齐

需要嵌入端点的 API Key（``EMBED_API_KEY``，未设置时复用 ``LLM_API_KEY``）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.embeddings import EmbeddingClient  # noqa: E402
from support_assistant.settings import Settings  # noqa: E402
from support_assistant.vector_index import VectorDimMismatch, VectorIndex  # noqa: E402


def _load_chunks(index_path: Path) -> list[dict]:
    if not index_path.exists():
        raise FileNotFoundError(f"索引不存在：{index_path}（先运行 python scripts/build_index.py）")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    return list(payload.get("chunks") or [])


def _check(settings: Settings, chunks: list[dict]) -> int:
    path = settings.embed.index_path
    if not path.exists():
        print(f"未找到向量索引：{path}\n先运行：python scripts/build_vectors.py")
        return 1

    vectors = VectorIndex.load(path)
    chunk_ids = {str(chunk.get("id")) for chunk in chunks}
    missing = chunk_ids - set(vectors.vectors)
    extra = set(vectors.vectors) - chunk_ids
    print(f"向量索引：{path}")
    print(f"  模型：{vectors.model}   维度：{vectors.dim}   条数：{len(vectors)}")
    print(f"  配置模型：{settings.embed.model}   配置维度：{settings.embed.dim or '自动'}")
    print(f"  未嵌入的 chunk：{len(missing)}   多余的向量：{len(extra)}")

    healthy = True
    if vectors.model != settings.embed.model:
        print("  [不一致] 索引模型与当前配置不同：查询向量与库内向量不可比（docs/10 §2.3）")
        healthy = False
    if settings.embed.dim and vectors.dim != settings.embed.dim:
        print("  [不一致] 索引维度与配置维度不同")
        healthy = False
    if missing:
        print("  [提示] 有 chunk 尚未嵌入：这些 chunk 只能靠词法三路召回")
    if extra:
        print("  [提示] 有向量找不到对应 chunk：索引已过期，建议重建")
    return 0 if healthy else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="生成向量索引（需要 embeddings 端点）")
    parser.add_argument("--index", help="chunk 索引路径，默认取配置 ingest.index_path")
    parser.add_argument("--out", help="向量输出路径，默认取配置 embed.index_path")
    parser.add_argument("--limit", type=int, help="只嵌入前 N 个 chunk（用于连通性验证）")
    parser.add_argument("--check", action="store_true", help="只校验现有向量，不调用端点")
    args = parser.parse_args()

    settings = Settings.load()
    index_path = Path(args.index) if args.index else settings.ingest.index_path
    chunks = _load_chunks(index_path)

    if args.check:
        return _check(settings, chunks)

    if not settings.embed.active:
        print("未启用向量嵌入（embed.enabled=false 或 base_url / model 为空）。")
        print("在 config/settings.local.yaml 的 embed 段填好端点后重试；")
        print("不启用也可以正常使用三路词法召回，系统行为不变。")
        return 2

    if args.limit:
        chunks = chunks[: max(args.limit, 1)]

    client = EmbeddingClient(settings.embed.to_embed_config())
    batches = math.ceil(len(chunks) / settings.embed.batch_size)
    print(f"端点：{settings.embed.base_url.rstrip('/')}/embeddings")
    print(f"模型：{settings.embed.model}   鉴权：{'已配置' if client.config.api_key else '未配置'}")
    print(f"待嵌入：{len(chunks)} 个 chunk，分 {batches} 批（batch_size={settings.embed.batch_size}）")

    try:
        vector_index = VectorIndex.build(client, chunks)
    except VectorDimMismatch as exc:
        print(f"向量维度校验失败：{exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - 端点错误类型由 HTTP 层收敛
        print(f"嵌入调用失败：{type(exc).__name__}: {exc}")
        return 1

    target = Path(args.out) if args.out else settings.embed.index_path
    vector_index.save(target)

    print(f"向量索引已写入：{target}")
    print(f"  模型：{vector_index.model}   维度：{vector_index.dim}   条数：{len(vector_index)}")
    print("下一步：重启 API（或重新运行 scripts/ask.py）即可启用第四路语义召回；")
    print("        可用 python scripts/build_vectors.py --check 校验向量与 chunk 是否对齐。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
