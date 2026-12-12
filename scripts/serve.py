#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""启动 HTTP API 与单文件界面。

用法：
    python scripts/serve.py                        # 127.0.0.1:8080
    python scripts/serve.py --port 9000
    python scripts/serve.py --host 0.0.0.0         # 容器/局域网
    python scripts/serve.py --search-only          # 不装配回答器（无 Key 的纯检索模式）

启动前需要：
    python scripts/build_index.py                  # 必需（不需要 Key）
    python scripts/build_vectors.py                # 可选（启用向量召回时才需要）

注意：``store.kind=pg`` 时启动会建表并把索引写入数据库；缺 DSN 或 psycopg 会直接报错退出，
不会静默退回 JSON（否则「以为写了库，其实写本地文件」）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.api import build_application, serve  # noqa: E402
from support_assistant.settings import Settings  # noqa: E402
from support_assistant.store import StoreUnavailable, build_store  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="启动知识库 API 与界面")
    parser.add_argument("--host", help="监听地址，默认取 api.host")
    parser.add_argument("--port", type=int, help="监听端口，默认取 api.port")
    parser.add_argument("--search-only", action="store_true", help="不生成回答，只提供检索")
    args = parser.parse_args()

    settings = Settings.load()
    print(f"配置：{settings.source_path or '（未找到配置文件，使用默认值）'}")
    if settings.secrets.loaded:
        present = settings.secrets.present()
        marks = " ".join(f"{name}={'有' if ok else '空'}" for name, ok in present.items())
        print(f"密钥文件：{settings.secrets.source_path}（{marks}）")
    else:
        print("密钥文件：未找到 config/secrets.yaml（可只用环境变量）")
    print(f"LLM：{settings.llm.model} @ {settings.llm.base_url}   Key：{settings.masked_api_key()}")
    print(
        f"嵌入：{'启用' if settings.embed.active else '未启用'}"
        + (f"（{settings.embed.model}）" if settings.embed.active else "（检索走三路词法召回）")
    )
    print(f"存储：{settings.store.kind}")
    if settings.jira.configured:
        projects = ", ".join(settings.jira.projects) or "未配置白名单"
        print(f"工单：{settings.jira.base_url}  项目：{projects}  配置默认：{'开启' if settings.jira.enabled else '关闭'}")
    else:
        print("工单：未配置（需要 jira.base_url 与 config/secrets.yaml 的 jira.api_token）")

    try:
        store = build_store(settings)
    except StoreUnavailable as exc:
        print(f"\n存储初始化失败：{exc}")
        return 2

    try:
        application = build_application(settings, store=store)
    except FileNotFoundError as exc:
        print(f"\n{exc}")
        store.close()
        return 2

    if args.search_only:
        application.answerer = None

    stats = application.index.stats()
    print(
        f"索引：{stats['chunks']} chunk / {stats['documents']} 文档   快照日：{stats['as_of']}"
        f"   向量：{'已加载 ' + str(stats['vector']['dim']) + ' 维' if stats['vector']['indexed'] else '未加载'}"
    )
    if application.answerer is None:
        print("回答生成：关闭（/v1/ask 将返回 503，仅 /v1/search 可用）")
    if application.jira is not None:
        mode = "自动回复已开启" if settings.jira.auto_send else "仅生成草稿（人工确认后回复）"
        state = "已开启" if application.jira.is_enabled else "已关闭"
        print(f"工单运行状态：{state} · {mode}（界面或 scripts/jira.py on|off 可随时切换）")

    serve(application, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
