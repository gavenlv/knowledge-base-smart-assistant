#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the local index: ingest -> sanitize -> chunk -> persist.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --index data/index/index.json --verbose

No API key needed. The index is produced by us and is independent of any model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.ingest import ingest_all, summarise, write_index  # noqa: E402
from support_assistant.settings import Settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="ingest the corpus and build the index")
    parser.add_argument("--index", help="index output path, defaults to ingest.index_path")
    parser.add_argument("--verbose", action="store_true", help="print the status of every file")
    args = parser.parse_args()

    settings = Settings.load()
    print(f"configuration: {settings.source_path or '(no config file found, using defaults)'}")

    result = ingest_all(settings.ingest)
    target = Path(args.index) if args.index else settings.ingest.index_path
    write_index(result, target)

    counts = summarise(result)
    print(f"documents: {len(result.documents)}   chunks: {counts.pop('chunks')}   snapshot date: {result.as_of}")
    for state, count in sorted(counts.items()):
        print(f"  {state:<16} {count}")

    if args.verbose:
        print("\nfiles not in indexed state:")
        for doc in result.documents:
            if doc.state != "indexed":
                print(f"  [{doc.state}] {doc.path}")
                print(f"      signals={list(doc.signals)} flags={list(doc.flags)} fidelity={doc.fidelity:.2f}")
                if doc.reason:
                    print(f"      {doc.reason}")
        print("\nfiles containing quarantined content:")
        for doc in result.documents:
            if doc.quarantined_blocks:
                print(f"  {doc.path}: {doc.quarantined_blocks} blocks")

    print(f"\nindex written to: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
