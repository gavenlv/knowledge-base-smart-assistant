#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Start the HTTP API and the single-file UI.

Usage:
    python scripts/serve.py                        # 127.0.0.1:8080
    python scripts/serve.py --port 9000
    python scripts/serve.py --host 0.0.0.0         # container/LAN
    python scripts/serve.py --search-only          # do not assemble the answerer (retrieval-only mode without a key)

Before starting you need:
    python scripts/build_index.py                  # required (no key needed)
    python scripts/build_vectors.py                # optional (only needed when vector recall is enabled)

Note: with ``store.kind=pg`` startup creates the tables and writes the index into the database; a
missing DSN or psycopg exits with a clear error instead of silently falling back to JSON (otherwise
you would think the database was written while it really went to a local file).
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
    parser = argparse.ArgumentParser(description="start the knowledge base API and UI")
    parser.add_argument("--host", help="listen address, defaults to api.host")
    parser.add_argument("--port", type=int, help="listen port, defaults to api.port")
    parser.add_argument("--search-only", action="store_true", help="do not generate answers, only serve retrieval")
    args = parser.parse_args()

    settings = Settings.load()
    print(f"configuration: {settings.source_path or '(no config file found, using defaults)'}")
    if settings.secrets.loaded:
        present = settings.secrets.present()
        marks = " ".join(f"{name}={'set' if ok else 'empty'}" for name, ok in present.items())
        print(f"secrets file: {settings.secrets.source_path} ({marks})")
    else:
        print("secrets file: config/secrets.yaml not found (environment variables alone are fine)")
    print(f"LLM: {settings.llm.model} @ {settings.llm.base_url}   Key: {settings.masked_api_key()}")
    print(
        f"embeddings: {'enabled' if settings.embed.active else 'disabled'}"
        + (f" ({settings.embed.model})" if settings.embed.active else " (retrieval uses the three lexical recall paths)")
    )
    print(f"store: {settings.store.kind}")
    if settings.jira.configured:
        projects = ", ".join(settings.jira.projects) or "no allowlist configured"
        print(f"tickets: {settings.jira.base_url}  projects: {projects}  config default: {'on' if settings.jira.enabled else 'off'}")
    else:
        print("tickets: not configured (jira.base_url and jira.api_token in config/secrets.yaml are required)")

    try:
        store = build_store(settings)
    except StoreUnavailable as exc:
        print(f"\nstore initialization failed: {exc}")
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
        f"index: {stats['chunks']} chunks / {stats['documents']} documents   snapshot date: {stats['as_of']}"
        f"   vectors: {'loaded, ' + str(stats['vector']['dim']) + ' dims' if stats['vector']['indexed'] else 'not loaded'}"
    )
    if application.answerer is None:
        print("answer generation: off (/v1/ask will return 503, only /v1/search is available)")
    if application.jira is not None:
        mode = "auto reply enabled" if settings.jira.auto_send else "drafts only (reply after manual confirmation)"
        state = "on" if application.jira.is_enabled else "off"
        print(f"ticket runtime state: {state} / {mode} (toggle anytime in the UI or with scripts/jira.py on|off)")

    serve(application, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
