#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用真实模型验证重排链路（默认 DeepSeek，可指向任意 OpenAI 兼容端点）。

离线测试（tests/）用假网关覆盖协议与降级逻辑；这个脚本回答另一个问题：
**换成真模型后，排序质量与延迟到底是什么样**。

用法（PowerShell）：

    # 首选：只在 config/secrets.yaml 的 llm.api_key 填 Key（启动时自动加载）
    python scripts/smoke_deepseek.py

    # 或者用环境变量临时覆盖（优先级高于密钥文件）：
    $env:LLM_API_KEY = "sk-..."                     # 或 DEEPSEEK_API_KEY
    $env:LLM_MODEL   = "deepseek-chat"              # 可换任意 OpenAI 兼容模型
    $env:L2_TIMEOUT_S = "20"                        # 公网模型往返慢，本地验证先放宽
    python scripts/smoke_deepseek.py

    # 指向其他网关只改地址：
    #   $env:LLM_BASE_URL = "https://gateway.internal.example/v1"
    #   $env:LLM_MODEL    = "gpt-4o-mini" / "claude-3-5-sonnet" / "gemini-1.5-pro"

退出码：0 全部通过；1 有断言失败；2 缺少配置。
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.llm.client import LLMError  # noqa: E402
from support_assistant.rerank.factory import build_pipeline  # noqa: E402
from support_assistant.rerank.types import Candidate  # noqa: E402
from support_assistant.settings import Settings  # noqa: E402

AS_OF = date(2026, 12, 12)  # 索引快照日，固定以保证可复现

# (问题, 期望出现的文档, 期望的相对顺序)
CASES: list[tuple[str, list[str], tuple[str, str] | None]] = [
    ("ERR_DEPLOY_3308 报错怎么排查", ["deploy/release-strategy.mdx", "ops/troubleshooting-index.mdx"], None),
    ("resources.requests.cpu 应该怎么配", ["deploy/app-spec-and-values.mdx"], None),
    (
        "resources.cpu 还能用吗",
        ["deploy/app-spec-and-values.mdx", "v1/values-reference.mdx"],
        ("deploy/app-spec-and-values.mdx", "v1/values-reference.mdx"),
    ),
    ("出站白名单加了还是连不通", ["network/egress-allowlist.mdx"], None),
]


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


def load_candidates() -> list[Candidate]:
    """把 testdata 语料读成候选。名次按路径字典序，与相关性无关——这样通过只可能来自重排。"""
    docs_root = ROOT / "testdata" / "corpus" / "docs"
    candidates: list[Candidate] = []
    for path in sorted(docs_root.rglob("*")):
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
            Candidate(
                chunk_id=path.relative_to(docs_root).as_posix(),
                path=relpath,
                title=meta.get("title") or path.stem,
                text=body,
                rrf_rank=len(candidates) + 1,
                updated=updated,
                deprecated=deprecated,
                version_label=meta.get("platform_version"),
            )
        )
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description="用真实模型验证 L1/L2/L3 重排链路")
    parser.add_argument("--top", type=int, default=5, help="每个问题展示前 N 条")
    parser.add_argument("--query", help="只跑一条自定义问题")
    args = parser.parse_args()

    settings = Settings.load()
    config = settings.llm.to_model_config()
    if not config.api_key:
        print(
            "[SKIP] 缺少 API Key。请在 config/secrets.yaml 的 llm.api_key 填写，"
            "或设置环境变量 LLM_API_KEY / DEEPSEEK_API_KEY。"
        )
        return 2

    print(f"模型：{config.model}  端点：{config.base_url}  密钥：{settings.masked_api_key()}")
    pipeline = build_pipeline(as_of=AS_OF)
    candidates = load_candidates()
    print(f"语料：{len(candidates)} 篇文档，名次按路径字典序（与相关性无关）\n")

    cases = [(args.query, [], None)] if args.query else CASES
    failures = 0

    for question, expected, order in cases:
        start = time.perf_counter()
        try:
            outcome = pipeline.rerank(question, candidates, top_k=args.top)
        except LLMError as exc:
            print(f"[FAIL] {question} → 调用失败：{exc}")
            failures += 1
            continue
        elapsed_ms = (time.perf_counter() - start) * 1000

        tier_note = f"{outcome.tier}"
        if outcome.degraded_from:
            tier_note += f"（由 {outcome.degraded_from} 降级）"

        print(f"问题：{question}")
        print(f"  档位：{tier_note}   耗时：{elapsed_ms:.0f} ms")
        paths = []
        for rank, item in enumerate(outcome.results, start=1):
            paths.append(item.candidate.chunk_id)
            flag = " ⚠废弃" if item.candidate.deprecated else ""
            print(f"    {rank}. {item.candidate.chunk_id}{flag}  score={item.score:.3f}")

        if not expected:
            print()
            continue

        missing = [doc for doc in expected if doc not in paths[: args.top]]
        if missing:
            print(f"  [FAIL] 期望文档未进前 {args.top}：{missing}")
            failures += 1
        if order:
            first, second = order
            if first in paths and second in paths and paths.index(first) > paths.index(second):
                print(f"  [FAIL] 当前版本 {first} 排在了废弃文档 {second} 之后")
                failures += 1
            elif first not in paths or second not in paths:
                print("  [WARN] 用于比较顺序的文档未全部命中，跳过顺序断言")
        if not missing:
            print("  [ OK ] 期望文档命中")
        print()

    print("=" * 60)
    if failures:
        print(f"结果：{failures} 条断言失败")
        return 1
    print("结果：全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
