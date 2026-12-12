#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建本地索引：摄取 → 净化 → 分块 → 落盘。

用法：
    python scripts/build_index.py
    python scripts/build_index.py --index data/index/index.json --verbose

不需要 API Key。索引是我们自己产出的，与模型无关。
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
    parser = argparse.ArgumentParser(description="摄取语料并生成索引")
    parser.add_argument("--index", help="索引输出路径，默认取配置 ingest.index_path")
    parser.add_argument("--verbose", action="store_true", help="打印每个文件的状态")
    args = parser.parse_args()

    settings = Settings.load()
    print(f"配置：{settings.source_path or '（未找到配置文件，使用默认值）'}")

    result = ingest_all(settings.ingest)
    target = Path(args.index) if args.index else settings.ingest.index_path
    write_index(result, target)

    counts = summarise(result)
    print(f"文档：{len(result.documents)} 篇   分块：{counts.pop('chunks')} 个   快照日：{result.as_of}")
    for state, count in sorted(counts.items()):
        print(f"  {state:<16} {count}")

    if args.verbose:
        print("\n非 indexed 的文件：")
        for doc in result.documents:
            if doc.state != "indexed":
                print(f"  [{doc.state}] {doc.path}")
                print(f"      signals={list(doc.signals)} flags={list(doc.flags)} fidelity={doc.fidelity:.2f}")
                if doc.reason:
                    print(f"      {doc.reason}")
        print("\n已隔离内容所在文件：")
        for doc in result.documents:
            if doc.quarantined_blocks:
                print(f"  {doc.path}: {doc.quarantined_blocks} 块")

    print(f"\n索引已写入：{target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
