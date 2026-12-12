"""OpenAI 兼容的假网关（仅测试用）。

为什么要真的起一个 HTTP 服务，而不是 mock 掉客户端：
mock 只能验证「我以为的协议」，起服务才能覆盖 URL 拼接、请求头、超时、非 2xx、
JSON 边界这些真正会出问题的地方。这些地方出错时，生产环境的表现是「永远降级」而不是报错。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_COUNT_RE = re.compile(r"共 (\d+) 条")


class FakeGateway:
    """可编排行为的假网关。

    ``chat_behaviors`` / ``rerank_behaviors`` 支持字符串或列表：列表按调用次数依次消费，
    用来测「第一次输出不合法、重试成功」这类场景。
    """

    def __init__(self) -> None:
        self.chat_behaviors: list[str] | str = "ok"
        self.rerank_behaviors: list[str] | str = "ok"
        # embeddings 行为：ok / error / bad / partial / dim（返回双倍维度）
        self.embeddings_behaviors: list[str] | str = "ok"
        self.embedding_dim = 64
        # 直接指定 chat 返回的文本（回答生成类测试用），None 表示按 behavior 生成排序 JSON
        self.chat_content: str | None = None
        self.delay_s = 0.0
        self.chat_calls = 0
        self.rerank_calls = 0
        self.embeddings_calls = 0
        self.last_chat_payload: dict[str, Any] | None = None
        self.last_rerank_payload: dict[str, Any] | None = None
        self.last_embeddings_payload: dict[str, Any] | None = None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.gateway = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)

    # -------------------------------------------------------------- 生命周期

    def start(self) -> "FakeGateway":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self) -> "FakeGateway":
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    # -------------------------------------------------------------- 行为编排

    @staticmethod
    def _next(behaviors: list[str] | str, index: int) -> str:
        if isinstance(behaviors, list):
            if not behaviors:
                return "ok"
            return behaviors[min(index, len(behaviors) - 1)]
        return behaviors

    def _chat(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        self.chat_calls += 1
        self.last_chat_payload = payload
        behavior = self._next(self.chat_behaviors, self.chat_calls - 1)
        if self.delay_s:
            time.sleep(self.delay_s)

        if behavior == "error":
            return 503, {"error": {"message": "upstream unavailable"}}
        if behavior == "no_json_mode" and "response_format" in payload:
            return 400, {"error": {"message": "response_format is not supported"}}

        user_text = ""
        for message in payload.get("messages", []):
            if message.get("role") == "user":
                user_text = message.get("content", "")
                break
        match = _COUNT_RE.search(user_text)
        total = int(match.group(1)) if match else 1
        order = list(range(total, 0, -1))

        if behavior == "malformed":
            content = "抱歉，我无法完成这个排序任务。"
        elif self.chat_content is not None:
            content = self.chat_content
        elif behavior == "truncated":
            return 200, {
                "choices": [{"message": {"content": '{"order": [1'}, "finish_reason": "length"}]
            }
        elif behavior == "partial":
            content = json.dumps({"order": order[: max(1, total // 2)]})
        elif behavior == "wrapped":
            content = "```json\n" + json.dumps({"order": order}) + "\n```"
        elif behavior == "alt_key":
            content = json.dumps({"ranking": [{"index": n} for n in order]})
        else:
            content = json.dumps({"order": order})

        return 200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}

    def _rerank(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        self.rerank_calls += 1
        self.last_rerank_payload = payload
        behavior = self._next(self.rerank_behaviors, self.rerank_calls - 1)
        if self.delay_s:
            time.sleep(self.delay_s)

        if behavior == "error":
            return 404, {"error": {"message": "no such endpoint"}}
        if behavior == "broken":
            return 200, {"results": []}

        documents = payload.get("documents") or []
        top_n = min(int(payload.get("top_n") or len(documents)), len(documents))

        if behavior == "lower":
            # 距离型分数：越小越相关
            results = [{"index": i, "relevance_score": float(i) + 1.0} for i in range(len(documents))]
        elif behavior == "score_key":
            results = [{"index": i, "score": 1.0 / (i + 1)} for i in range(len(documents))]
        elif behavior == "sparse":
            # 只返回一部分候选，验证缺失项被保留并置底
            results = [{"index": i, "relevance_score": float(len(documents) - i)} for i in range(max(1, len(documents) // 2))]
        else:
            results = [
                {"index": i, "relevance_score": float(len(documents) - i)} for i in range(len(documents))
            ]

        results.sort(key=lambda item: item.get("relevance_score", item.get("score", 0)), reverse=behavior != "lower")
        return 200, {"results": results[:top_n]}

    def _embeddings(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """确定性的字符三元组哈希向量。

        测试需要「同一文本同一向量、不同文本向量不同」，但不关心语义质量：
        哈希向量恰好满足这两点，还能验证客户端是否按 index 还原顺序。
        """
        self.embeddings_calls += 1
        self.last_embeddings_payload = payload
        behavior = self._next(self.embeddings_behaviors, self.embeddings_calls - 1)
        if self.delay_s:
            time.sleep(self.delay_s)

        if behavior == "error":
            return 500, {"error": {"message": "embedding backend down"}}

        texts = payload.get("input") or []
        if isinstance(texts, str):
            texts = [texts]
        dim = self.embedding_dim * 2 if behavior == "dim" else self.embedding_dim

        data = [
            {"object": "embedding", "index": index, "embedding": self._hash_vector(text, dim)}
            for index, text in enumerate(texts)
        ]
        if behavior == "partial" and data:
            data = data[:-1]

        return 200, {"object": "list", "model": payload.get("model"), "data": data, "usage": {"total_tokens": 0}}

    def _hash_vector(self, text: str, dim: int) -> list[float]:
        vector = [0.0] * dim
        compact = "".join(str(text).split()).lower() or " "
        grams = [compact[i : i + 3] for i in range(max(1, len(compact) - 2))]
        for gram in grams:
            digest = hashlib.sha1(gram.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            payload = {}

        gateway: FakeGateway = self.server.gateway  # type: ignore[attr-defined]
        if self.path.endswith("/chat/completions"):
            status, body = gateway._chat(payload)
        elif self.path.endswith("/rerank"):
            status, body = gateway._rerank(payload)
        elif self.path.endswith("/embeddings"):
            status, body = gateway._embeddings(payload)
        else:
            status, body = 404, {"error": {"message": f"no route for {self.path}"}}

        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # 客户端超时后主动断开是预期行为（超时测试依赖它），不打印堆栈
            pass

    def log_message(self, *args: object) -> None:
        """静默：测试输出里不需要访问日志。"""
