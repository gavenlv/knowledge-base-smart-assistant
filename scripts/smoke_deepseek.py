#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate the rerank pipeline against a real model (DeepSeek by default, any OpenAI-compatible endpoint).

The offline tests (tests/) use a fake gateway to cover the protocol and the degradation logic; this
script answers a different question:
**once a real model is behind it, what do ranking quality and latency actually look like**.

Usage (PowerShell):

    # Preferred: only put the key in llm.api_key in config/secrets.yaml (loaded at startup)
    python scripts/smoke_deepseek.py

    # Or override temporarily with environment variables (higher priority than the secrets file):
    $env:LLM_API_KEY = "sk-..."                     # or DEEPSEEK_API_KEY
    $env:LLM_MODEL   = "deepseek-chat"              # any OpenAI-compatible model works
    $env:L2_TIMEOUT_S = "20"                        # public model round trips are slow, relax this locally first
    python scripts/smoke_deepseek.py

    # To point at another gateway, only change the URL:
    #   $env:LLM_BASE_URL = "https://gateway.internal.example/v1"
    #   $env:LLM_MODEL    = "gpt-4o-mini" / "claude-3-5-sonnet" / "gemini-1.5-pro"

Exit codes: 0 everything passed; 1 an assertion failed; 2 missing configuration.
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

AS_OF = date(2026, 12, 12)  # index snapshot date, fixed to keep runs reproducible

# (question, expected documents, expected relative order)
CASES: list[tuple[str, list[str], tuple[str, str] | None]] = [
    ("how do I troubleshoot the ERR_DEPLOY_3308 error", ["deploy/release-strategy.mdx", "ops/troubleshooting-index.mdx"], None),
    ("how should resources.requests.cpu be configured", ["deploy/app-spec-and-values.mdx"], None),
    (
        "is resources.cpu still usable",
        ["deploy/app-spec-and-values.mdx", "v1/values-reference.mdx"],
        ("deploy/app-spec-and-values.mdx", "v1/values-reference.mdx"),
    ),
    ("added the egress allowlist but it still cannot connect", ["network/egress-allowlist.mdx"], None),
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
    """Read the testdata corpus into candidates. Ranks follow path order and have nothing to do with
    relevance - so a pass can only come from reranking."""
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
            # The sample corpus is written in Chinese, so the banner marker stays Chinese: it is
            # detection data, not UI copy (same source as ingest._BANNER_MARKERS).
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
    parser = argparse.ArgumentParser(description="validate the L1/L2/L3 rerank pipeline against a real model")
    parser.add_argument("--top", type=int, default=5, help="show the top N hits for every question")
    parser.add_argument("--query", help="run a single custom question")
    args = parser.parse_args()

    settings = Settings.load()
    config = settings.llm.to_model_config()
    if not config.api_key:
        print(
            "[SKIP] API key missing. Fill in llm.api_key in config/secrets.yaml, "
            "or set the LLM_API_KEY / DEEPSEEK_API_KEY environment variable."
        )
        return 2

    print(f"model: {config.model}  endpoint: {config.base_url}  key: {settings.masked_api_key()}")
    pipeline = build_pipeline(as_of=AS_OF)
    candidates = load_candidates()
    print(f"corpus: {len(candidates)} documents, ranks follow path order (unrelated to relevance)\n")

    cases = [(args.query, [], None)] if args.query else CASES
    failures = 0

    for question, expected, order in cases:
        start = time.perf_counter()
        try:
            outcome = pipeline.rerank(question, candidates, top_k=args.top)
        except LLMError as exc:
            print(f"[FAIL] {question} -> call failed: {exc}")
            failures += 1
            continue
        elapsed_ms = (time.perf_counter() - start) * 1000

        tier_note = f"{outcome.tier}"
        if outcome.degraded_from:
            tier_note += f" (degraded from {outcome.degraded_from})"

        print(f"question: {question}")
        print(f"  tier: {tier_note}   elapsed: {elapsed_ms:.0f} ms")
        paths = []
        for rank, item in enumerate(outcome.results, start=1):
            paths.append(item.candidate.chunk_id)
            flag = " ⚠deprecated" if item.candidate.deprecated else ""
            print(f"    {rank}. {item.candidate.chunk_id}{flag}  score={item.score:.3f}")

        if not expected:
            print()
            continue

        missing = [doc for doc in expected if doc not in paths[: args.top]]
        if missing:
            print(f"  [FAIL] expected documents missing from the top {args.top}: {missing}")
            failures += 1
        if order:
            first, second = order
            if first in paths and second in paths and paths.index(first) > paths.index(second):
                print(f"  [FAIL] current version {first} ranks below deprecated document {second}")
                failures += 1
            elif first not in paths or second not in paths:
                print("  [WARN] not all documents used for the order check were hit, skipping the order assertion")
        if not missing:
            print("  [ OK ] expected documents hit")
        print()

    print("=" * 60)
    if failures:
        print(f"result: {failures} assertions failed")
        return 1
    print("result: all passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
