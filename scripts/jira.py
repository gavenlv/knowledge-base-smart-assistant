#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jira 工单处理：拉取工单 → 检索并生成回复草稿 → 人工确认后回复。

用法：
    python scripts/build_index.py                       # 先建索引（不需要 Key）
    python scripts/jira.py on                           # 打开工单系统（运行期开关，重启后保持）
    python scripts/jira.py off                          # 关闭工单系统（接口立即返回 503）
    python scripts/jira.py list                         # 看待确认草稿
    python scripts/jira.py sync                         # 按配置的 JQL/项目拉取并生成草稿
    python scripts/jira.py sync --jql 'project = SUP' --limit 5
    python scripts/jira.py show <draft_id>              # 看某条草稿全文
    python scripts/jira.py confirm <draft_id>           # 确认并写入 Jira 评论（不可撤销）
    python scripts/jira.py reject <draft_id> --reason 已手工处理

安全约定（与 API/界面完全一致）：
- 默认只生成草稿，**不会**自动回复到 Jira；``sync --auto-send`` 也只是「允许尝试」，
  仍需 ``jira.auto_send=true``、项目白名单与草稿质量门禁同时成立；
- ``confirm`` 是唯一会对外发言的命令，且只对 ``status=draft`` 的草稿生效；
- 发送失败时草稿保持 ``draft`` 状态，可直接重试（评论不幂等，可能重复一次）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support_assistant.answer import Answerer  # noqa: E402
from support_assistant.embeddings import EmbeddingClient  # noqa: E402
from support_assistant.jira import (  # noqa: E402
    Draft,
    JiraDisabled,
    JiraError,
    JiraUnavailable,
    build_jira_service,
)
from support_assistant.llm.client import ChatClient  # noqa: E402
from support_assistant.rerank.factory import build_from_settings  # noqa: E402
from support_assistant.retrieval import SearchIndex, SearchService  # noqa: E402
from support_assistant.settings import Settings  # noqa: E402
from support_assistant.vector_index import VectorIndex  # noqa: E402


def _build_service(settings: Settings):
    index_path = settings.ingest.index_path
    if not index_path.exists():
        print(f"索引不存在：{index_path}\n请先运行：python scripts/build_index.py")
        return None

    vectors = None
    if settings.embed.index_path.exists():
        vectors = VectorIndex.load(settings.embed.index_path)
    index = SearchIndex.load(index_path, vectors=vectors)
    pipeline = build_from_settings(settings, index.as_of)
    embedder = EmbeddingClient.from_settings(settings) if settings.embed.active else None
    answerer = (
        Answerer(ChatClient(settings.llm.to_model_config()), settings.answer)
        if settings.has_api_key
        else None
    )
    searcher = SearchService(index, pipeline, settings.retrieval, embedder=embedder)

    try:
        service = build_jira_service(settings, searcher, answerer)
    except ValueError as exc:
        print(f"工单配置无效：{exc}")
        return None
    if service is None:
        print("工单对接未配置：在 config/settings.local.yaml 填好 jira.base_url，")
        print("再在 config/secrets.yaml 的 jira.api_token 填写凭据（Cloud 用 API Token，Server/DC 用 PAT）。")
        print("配好后即可用 on/off 或界面开关切换是否启用，无需改配置文件。")
        return None
    if answerer is None:
        print("[提示] 未配置 LLM Key：草稿只有检索到的候选资料，没有生成的结论段。")
    return service


def _print_draft(draft: Draft, body: bool = False) -> None:
    flag = "自动" if draft.mode == "auto" else "人工"
    print(f"{draft.id}  {draft.issue_key}  [{draft.status}/{flag}]  {draft.summary}")
    if draft.issue_url:
        print(f"    工单：{draft.issue_url}")
    print(f"    项目：{draft.project or '-'}   引用：{len(draft.citations)}   创建：{draft.created_at}")
    if draft.auto_send:
        print("    满足自动发送条件：是")
    if draft.blockers:
        print(f"    需人工判断：{'、'.join(draft.blockers)}")
    if draft.error:
        print(f"    备注：{draft.error}")
    if body:
        print("    " + "-" * 56)
        for line in (draft.body or "").splitlines():
            print(f"    {line}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jira 工单：生成草稿与人工确认回复")
    sub = parser.add_subparsers(dest="command", required=True)

    list_cmd = sub.add_parser("list", help="列出草稿")
    list_cmd.add_argument("--status", choices=["draft", "sent", "rejected", "failed"], help="只看某个状态")
    list_cmd.add_argument("--limit", type=int, default=30, help="最多显示多少条（默认 30）")
    list_cmd.add_argument("--json", action="store_true", help="输出 JSON，便于脚本处理")

    sync_cmd = sub.add_parser("sync", help="拉取工单并生成草稿")
    sync_cmd.add_argument("--jql", help="覆盖配置里的 JQL；留空则用 jira.jql 或按 projects 生成")
    sync_cmd.add_argument("--limit", type=int, help="本次最多处理多少张工单，默认取 jira.max_results")
    sync_cmd.add_argument("--auto-send", action="store_true", help="允许自动发送（仍需配置总开关与项目白名单）")

    show_cmd = sub.add_parser("show", help="查看草稿全文")
    show_cmd.add_argument("draft_id")

    sub.add_parser("on", help="打开工单系统（运行期开关，重启后保持）")
    sub.add_parser("off", help="关闭工单系统（所有工单接口立即返回 503）")

    confirm_cmd = sub.add_parser("confirm", help="确认草稿并写入 Jira 评论（对外发言，不可撤销）")
    confirm_cmd.add_argument("draft_id")

    reject_cmd = sub.add_parser("reject", help="忽略草稿，不回复")
    reject_cmd.add_argument("draft_id")
    reject_cmd.add_argument("--reason", default="", help="忽略原因（写进草稿备注，便于后续改进）")

    args = parser.parse_args(argv)

    settings = Settings.load()
    service = _build_service(settings)
    if service is None:
        return 2

    try:
        if args.command in {"on", "off"}:
            enabled = service.set_enabled(args.command == "on")
            print(("工单系统已打开" if enabled else "工单系统已关闭") + "（立即生效，重启后保持该状态）")
            return 0

        if args.command == "list":
            drafts = service.list(status=args.status, limit=max(1, args.limit))
            if args.json:
                print(json.dumps([draft.to_dict() for draft in drafts], ensure_ascii=False, indent=2))
            elif not drafts:
                print("没有草稿。先运行：python scripts/jira.py sync")
            else:
                pending = sum(1 for draft in drafts if draft.status == "draft")
                print(f"共 {len(drafts)} 条，其中待确认 {pending} 条\n")
                for draft in drafts:
                    _print_draft(draft)
            return 0

        if args.command == "sync":
            summary = service.sync(jql=args.jql, limit=args.limit, auto_send=args.auto_send)
            print(f"JQL：{summary['jql']}")
            print(
                f"扫描 {summary['scanned']} 张 → 新建草稿 {summary['created']} 条"
                f"（跳过 {len(summary['skipped'])}，自动发送 {summary['sent']}，失败 {len(summary['failed'])}）"
            )
            for item in summary["skipped"]:
                print(f"  跳过 {item['issue']}：{item['reason']}")
            for item in summary["failed"]:
                print(f"  失败 {item['issue']}：{item['reason']}")
            if summary["created"]:
                print("\n下一步：python scripts/jira.py list  查看草稿；confirm <id> 才会回复到 Jira。")
            return 0

        if args.command == "show":
            draft = service.queue.get(args.draft_id)
            if draft is None:
                print(f"草稿不存在：{args.draft_id}")
                return 1
            _print_draft(draft, body=True)
            return 0

        if args.command == "confirm":
            draft = service.send(args.draft_id, mode="manual")
            print(f"已回复到 Jira：{draft.issue_key}（草稿 {draft.id}）")
            return 0

        draft = service.reject(args.draft_id, reason=args.reason)
        print(f"已忽略草稿 {draft.id}（{draft.issue_key}），不会回复到 Jira。")
        return 0
    except KeyError as exc:
        print(f"草稿不存在：{exc}")
        return 1
    except ValueError as exc:
        print(f"状态冲突：{exc}")
        return 1
    except JiraDisabled as exc:
        print(f"工单系统已关闭：{exc}\n打开：python scripts/jira.py on")
        return 2
    except JiraUnavailable as exc:
        print(f"工单功能不可用：{exc}")
        return 2
    except JiraError as exc:
        print(f"Jira 调用失败：{exc}")
        print("草稿仍保持待确认状态，修复后可重新执行 confirm。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
