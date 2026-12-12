#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jira ticket handling: pull tickets -> retrieve and generate reply drafts -> reply after manual confirmation.

Usage:
    python scripts/build_index.py                       # build the index first (no key needed)
    python scripts/jira.py on                           # turn the ticket system on (runtime switch, kept across restarts)
    python scripts/jira.py off                          # turn the ticket system off (endpoints return 503 immediately)
    python scripts/jira.py list                         # view drafts awaiting confirmation
    python scripts/jira.py sync                         # pull by the configured JQL/projects and generate drafts
    python scripts/jira.py sync --jql 'project = SUP' --limit 5
    python scripts/jira.py show <draft_id>              # view the full text of a draft
    python scripts/jira.py confirm <draft_id>           # confirm and post the Jira comment (cannot be undone)
    python scripts/jira.py reject <draft_id> --reason "handled manually"

Safety conventions (identical to the API/UI):
- By default only drafts are generated; it **never** auto-replies to Jira. ``sync --auto-send`` only
  means "allowed to try": ``jira.auto_send=true``, the project allowlist and the draft quality gates
  must all hold as well;
- ``confirm`` is the only command that speaks externally, and it only applies to drafts with
  ``status=draft``;
- when sending fails the draft stays in ``draft`` and can be retried directly (comments are not
  idempotent and may be duplicated once).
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
        print(f"index not found: {index_path}\nrun this first: python scripts/build_index.py")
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
        print(f"invalid ticket configuration: {exc}")
        return None
    if service is None:
        print("ticket integration is not configured: fill in jira.base_url in config/settings.local.yaml,")
        print("then put credentials in jira.api_token in config/secrets.yaml (API Token for Cloud, PAT for Server/DC).")
        print("once configured, use on/off or the UI switch to toggle it, with no config file changes.")
        return None
    if answerer is None:
        print("[hint] no LLM key configured: drafts will only contain candidate material from retrieval, with no generated conclusion.")
    return service


def _print_draft(draft: Draft, body: bool = False) -> None:
    flag = "auto" if draft.mode == "auto" else "manual"
    print(f"{draft.id}  {draft.issue_key}  [{draft.status}/{flag}]  {draft.summary}")
    if draft.issue_url:
        print(f"    ticket: {draft.issue_url}")
    print(f"    project: {draft.project or '-'}   citations: {len(draft.citations)}   created: {draft.created_at}")
    if draft.confidence_level:
        factors = ", ".join(f"{name}={value:.2f}" for name, value in (draft.confidence_factors or {}).items())
        print(f"    confidence: {draft.confidence:.2f} ({draft.confidence_level})   {factors}")
        for note in draft.confidence_notes or ():
            print(f"      - {note}")
    if draft.auto_send:
        print("    meets auto-send conditions: yes")
    if draft.blockers:
        print(f"    needs human judgment: {', '.join(draft.blockers)}")
    if draft.error:
        print(f"    note: {draft.error}")
    if body:
        print("    " + "-" * 56)
        for line in (draft.body or "").splitlines():
            print(f"    {line}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jira tickets: generate drafts and confirm replies manually")
    sub = parser.add_subparsers(dest="command", required=True)

    list_cmd = sub.add_parser("list", help="list drafts")
    list_cmd.add_argument("--status", choices=["draft", "sent", "rejected", "failed"], help="only show one status")
    list_cmd.add_argument("--limit", type=int, default=30, help="maximum number of entries to show (default 30)")
    list_cmd.add_argument("--json", action="store_true", help="output JSON for scripting")

    sync_cmd = sub.add_parser("sync", help="pull tickets and generate drafts")
    sync_cmd.add_argument("--jql", help="override the configured JQL; leave empty to use jira.jql or build one from projects")
    sync_cmd.add_argument("--limit", type=int, help="maximum number of tickets to handle this run, defaults to jira.max_results")
    sync_cmd.add_argument("--auto-send", action="store_true", help="allow automatic sending (the global switch and project allowlist still apply)")

    show_cmd = sub.add_parser("show", help="show the full text of a draft")
    show_cmd.add_argument("draft_id")

    sub.add_parser("on", help="turn the ticket system on (runtime switch, kept across restarts)")
    sub.add_parser("off", help="turn the ticket system off (all ticket endpoints return 503 immediately)")

    confirm_cmd = sub.add_parser("confirm", help="confirm the draft and post the Jira comment (speaks externally, cannot be undone)")
    confirm_cmd.add_argument("draft_id")

    reject_cmd = sub.add_parser("reject", help="ignore the draft without replying")
    reject_cmd.add_argument("draft_id")
    reject_cmd.add_argument("--reason", default="", help="reason for ignoring (stored in the draft note, useful for later improvements)")

    args = parser.parse_args(argv)

    settings = Settings.load()
    service = _build_service(settings)
    if service is None:
        return 2

    try:
        if args.command in {"on", "off"}:
            enabled = service.set_enabled(args.command == "on")
            print(("ticket system is now on" if enabled else "ticket system is now off") + " (effective immediately, kept across restarts)")
            return 0

        if args.command == "list":
            drafts = service.list(status=args.status, limit=max(1, args.limit))
            if args.json:
                print(json.dumps([draft.to_dict() for draft in drafts], ensure_ascii=False, indent=2))
            elif not drafts:
                print("no drafts. run this first: python scripts/jira.py sync")
            else:
                pending = sum(1 for draft in drafts if draft.status == "draft")
                print(f"{len(drafts)} total, {pending} awaiting confirmation\n")
                for draft in drafts:
                    _print_draft(draft)
            return 0

        if args.command == "sync":
            summary = service.sync(jql=args.jql, limit=args.limit, auto_send=args.auto_send)
            print(f"JQL: {summary['jql']}")
            print(
                f"scanned {summary['scanned']} tickets -> created {summary['created']} drafts"
                f" (skipped {len(summary['skipped'])}, auto-sent {summary['sent']}, failed {len(summary['failed'])})"
            )
            for item in summary["skipped"]:
                print(f"  skipped {item['issue']}: {item['reason']}")
            for item in summary["failed"]:
                print(f"  failed {item['issue']}: {item['reason']}")
            if summary["created"]:
                print("\nnext: python scripts/jira.py list  to view drafts; only confirm <id> replies to Jira.")
            return 0

        if args.command == "show":
            draft = service.queue.get(args.draft_id)
            if draft is None:
                print(f"draft not found: {args.draft_id}")
                return 1
            _print_draft(draft, body=True)
            return 0

        if args.command == "confirm":
            draft = service.send(args.draft_id, mode="manual")
            print(f"replied to Jira: {draft.issue_key} (draft {draft.id})")
            return 0

        draft = service.reject(args.draft_id, reason=args.reason)
        print(f"draft {draft.id} ({draft.issue_key}) ignored, Jira will not be replied to.")
        return 0
    except KeyError as exc:
        print(f"draft not found: {exc}")
        return 1
    except ValueError as exc:
        print(f"state conflict: {exc}")
        return 1
    except JiraDisabled as exc:
        print(f"ticket system is off: {exc}\nturn it on: python scripts/jira.py on")
        return 2
    except JiraUnavailable as exc:
        print(f"ticket feature unavailable: {exc}")
        return 2
    except JiraError as exc:
        print(f"Jira call failed: {exc}")
        print("the draft is still awaiting confirmation; re-run confirm after the problem is fixed.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
