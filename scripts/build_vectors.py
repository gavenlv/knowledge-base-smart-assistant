#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the vector index: chunk index -> ``/embeddings`` -> ``data/index/vectors.json``.

This step is the switch for "vector recall": without it, retrieval is the three-path lexical version
(behaviour is exactly as before); once it has run and ``embed.enabled=true`` stays set, the fourth
recall path (semantic) joins the RRF.

Usage:
    python scripts/build_vectors.py                 # full rebuild
    python scripts/build_vectors.py --limit 5       # small sample first, to verify endpoint and dimension
    python scripts/build_vectors.py --check         # only verify that existing vectors line up with chunks

Requires an API key for the embedding endpoint (``EMBED_API_KEY``, falling back to ``LLM_API_KEY``).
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
        raise FileNotFoundError(f"index not found: {index_path} (run python scripts/build_index.py first)")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    return list(payload.get("chunks") or [])


def _check(settings: Settings, chunks: list[dict]) -> int:
    path = settings.embed.index_path
    if not path.exists():
        print(f"vector index not found: {path}\nrun this first: python scripts/build_vectors.py")
        return 1

    vectors = VectorIndex.load(path)
    chunk_ids = {str(chunk.get("id")) for chunk in chunks}
    missing = chunk_ids - set(vectors.vectors)
    extra = set(vectors.vectors) - chunk_ids
    print(f"vector index: {path}")
    print(f"  model: {vectors.model}   dimension: {vectors.dim}   entries: {len(vectors)}")
    print(f"  configured model: {settings.embed.model}   configured dimension: {settings.embed.dim or 'auto'}")
    print(f"  chunks without embeddings: {len(missing)}   orphaned vectors: {len(extra)}")

    healthy = True
    if vectors.model != settings.embed.model:
        print("  [mismatch] index model differs from the current configuration: query vectors are not comparable with stored vectors (docs/10 §2.3)")
        healthy = False
    if settings.embed.dim and vectors.dim != settings.embed.dim:
        print("  [mismatch] index dimension differs from the configured dimension")
        healthy = False
    if missing:
        print("  [hint] some chunks are not embedded yet: those chunks can only be recalled through the three lexical paths")
    if extra:
        print("  [hint] some vectors have no matching chunk: the index is stale, consider rebuilding")
    return 0 if healthy else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="generate the vector index (requires an embeddings endpoint)")
    parser.add_argument("--index", help="chunk index path, defaults to ingest.index_path")
    parser.add_argument("--out", help="vector output path, defaults to embed.index_path")
    parser.add_argument("--limit", type=int, help="only embed the first N chunks (for connectivity checks)")
    parser.add_argument("--check", action="store_true", help="only verify existing vectors, do not call the endpoint")
    args = parser.parse_args()

    settings = Settings.load()
    index_path = Path(args.index) if args.index else settings.ingest.index_path
    chunks = _load_chunks(index_path)

    if args.check:
        return _check(settings, chunks)

    if not settings.embed.active:
        print("vector embeddings are not enabled (embed.enabled=false, or base_url / model is empty).")
        print("fill in the endpoint under the embed section of config/settings.local.yaml and retry;")
        print("the three-path lexical recall keeps working without it, so system behaviour does not change.")
        return 2

    if args.limit:
        chunks = chunks[: max(args.limit, 1)]

    client = EmbeddingClient(settings.embed.to_embed_config())
    batches = math.ceil(len(chunks) / settings.embed.batch_size)
    print(f"endpoint: {settings.embed.base_url.rstrip('/')}/embeddings")
    print(f"model: {settings.embed.model}   auth: {'configured' if client.config.api_key else 'not configured'}")
    print(f"to embed: {len(chunks)} chunks in {batches} batches (batch_size={settings.embed.batch_size})")

    try:
        vector_index = VectorIndex.build(client, chunks)
    except VectorDimMismatch as exc:
        print(f"vector dimension check failed: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - endpoint error types are normalized by the HTTP layer
        print(f"embedding call failed: {type(exc).__name__}: {exc}")
        return 1

    target = Path(args.out) if args.out else settings.embed.index_path
    vector_index.save(target)

    print(f"vector index written to: {target}")
    print(f"  model: {vector_index.model}   dimension: {vector_index.dim}   entries: {len(vector_index)}")
    print("next: restart the API (or re-run scripts/ask.py) to enable the fourth semantic recall path;")
    print("        python scripts/build_vectors.py --check verifies that vectors and chunks line up.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
