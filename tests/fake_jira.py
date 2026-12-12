"""Fake Jira service for tests (threaded HTTP, no external dependencies).

Only the 5 endpoints this repository uses are implemented, but the shapes stay as close to real
Jira as possible:
- an issue ``description`` may be plain text (API v2) or ADF (API v3);
- search supports both ``/search`` and the Cloud endpoint ``/search/jql``, to verify the fallback;
- the Authorization header and request paths are recorded, making auth and fallback assertions easy.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit


def issue_payload(
    key: str,
    summary: str,
    description: Any,
    *,
    project: str = "SUP",
    status: str = "Open",
    status_category: str = "new",
    labels: tuple[str, ...] = (),
    reporter: str = "tester",
) -> dict[str, Any]:
    return {
        "key": key,
        "fields": {
            "summary": summary,
            "description": description,
            "status": {"name": status, "statusCategory": {"key": status_category}},
            "project": {"key": project, "name": project},
            "labels": list(labels),
            "reporter": {"displayName": reporter},
            "updated": "2026-12-01T00:00:00.000+0000",
        },
    }


class FakeJira:
    def __init__(self) -> None:
        self.issues: dict[str, dict[str, Any]] = {}
        self.comments: dict[str, list[dict[str, Any]]] = {}
        self.labels: dict[str, list[str]] = {}
        self.search_paths: list[str] = []
        self.auth_headers: list[str | None] = []
        # Behaviour switches
        self.expected_auth: str | None = None
        self.search_legacy_status = 200
        self.search_status = 200
        self.issue_status = 200
        self.comment_status = 201
        self.label_status = 204
        self.delay_s = 0.0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> "FakeJira":
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:  # noqa: N802
                fake._handle(self, "GET")

            def do_POST(self) -> None:  # noqa: N802
                fake._handle(self, "POST")

            def do_PUT(self) -> None:  # noqa: N802
                fake._handle(self, "PUT")

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def __enter__(self) -> "FakeJira":
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    # ------------------------------------------------------------------ data

    def add_issue(self, key: str, summary: str, description: Any, **kwargs: Any) -> None:
        self.issues[key] = issue_payload(key, summary, description, **kwargs)
        self.labels.setdefault(key, list(self.issues[key]["fields"]["labels"]))

    def comment_bodies(self, key: str) -> list[str]:
        bodies = []
        for comment in self.comments.get(key, []):
            body = comment["body"]
            bodies.append(body if isinstance(body, str) else json.dumps(body, ensure_ascii=False))
        return bodies

    # ------------------------------------------------------------------ routing

    def _handle(self, handler: BaseHTTPRequestHandler, method: str) -> None:
        route = urlsplit(handler.path)
        path = route.path
        self.auth_headers.append(handler.headers.get("Authorization"))

        if self.delay_s:
            time.sleep(self.delay_s)
        if self.expected_auth is not None and handler.headers.get("Authorization") != self.expected_auth:
            self._send(handler, 401, {"errorMessages": ["Unauthorized"]})
            return

        if method == "GET" and path.endswith("/search"):
            self.search_paths.append(path)
            if self.search_legacy_status != 200:
                self._send(handler, self.search_legacy_status, {"errorMessages": ["gone"]})
                return
            self._send(handler, self.search_status, {"issues": list(self.issues.values()), "total": len(self.issues)})
            return

        if method == "GET" and path.endswith("/search/jql"):
            self.search_paths.append(path)
            self._send(handler, self.search_status, {"issues": list(self.issues.values()), "total": len(self.issues)})
            return

        if method == "GET" and "/issue/" in path:
            key = path.rsplit("/issue/", 1)[1].split("/")[0]
            if path.endswith("/comment"):
                self._send(handler, 200, {"comments": self.comments.get(key, [])})
                return
            payload = self.issues.get(key)
            if payload is None or self.issue_status != 200:
                self._send(handler, self.issue_status if self.issue_status != 200 else 404,
                           {"errorMessages": ["Issue does not exist"]})
                return
            response = json.loads(json.dumps(payload))
            response["fields"]["labels"] = self.labels.get(key, [])
            self._send(handler, 200, response)
            return

        if method == "POST" and path.endswith("/comment"):
            key = path.rsplit("/issue/", 1)[1].split("/")[0]
            payload = self._read_json(handler)
            self.comments.setdefault(key, []).append({"id": str(10000 + len(self.comments)), "body": payload.get("body")})
            self._send(handler, self.comment_status, {"id": str(10000 + len(self.comments))})
            return

        if method == "PUT" and "/issue/" in path:
            key = path.rsplit("/issue/", 1)[1].split("/")[0]
            payload = self._read_json(handler)
            fields = payload.get("fields") or {}
            if "labels" in fields:
                self.labels[key] = [str(item) for item in fields["labels"]]
            self._send(handler, self.label_status, {})
            return

        self._send(handler, 404, {"errorMessages": [f"no route: {method} {path}"]})
        _ = parse_qs(route.query)  # keep parsing for future JQL filtering

    # ------------------------------------------------------------------ helpers

    def _read_json(self, handler: BaseHTTPRequestHandler) -> dict[str, Any]:
        length = int(handler.headers.get("Content-Length") or 0)
        raw = handler.rfile.read(length) if length else b""
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
        except json.JSONDecodeError:
            parsed = {}
        return parsed if isinstance(parsed, dict) else {}

    def _send(self, handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        if body:
            handler.wfile.write(body)
