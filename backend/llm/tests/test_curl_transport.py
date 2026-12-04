from __future__ import annotations

import gzip
import json
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from llm import curl_transport
from llm.curl_transport import CurlTransport

pytestmark = pytest.mark.skipif(shutil.which("curl") is None, reason="needs the curl binary")

COMPLETION = {
    "id": "c1", "object": "chat.completion", "created": 0, "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen: list[dict] = []

    def log_message(self, *args):
        pass

    def _send(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        for key, value in {"Content-Type": "application/json", **(headers or {})}.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
        payload = json.loads(body or b"{}")
        if self.path.endswith("/slow"):
            time.sleep(3)
            return self._send(200, b"{}")
        if self.path.endswith("/gzip"):
            return self._send(200, gzip.compress(b'{"ok": true}'), {"Content-Encoding": "gzip"})
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for word in ("he", "llo"):
                delta = {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
                         "choices": [{"index": 0, "delta": {"content": word}, "finish_reason": None}]}
                self._chunk(f"data: {json.dumps(delta)}\n\n".encode())
                time.sleep(0.5)
            self._chunk(b"data: [DONE]\n\n")
            self._chunk(b"")
            return None
        return self._send(429 if self.path.endswith("/limited") else 200, json.dumps(COMPLETION).encode())


@pytest.fixture()
def server():
    _Handler.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)


def _client(timeout: float = 10) -> httpx.Client:
    return httpx.Client(transport=CurlTransport(), timeout=timeout)


def test_round_trip_keeps_status_headers_and_body(server):
    with _client() as client:
        response = client.post(f"{server}/limited", json={"q": 1}, headers={"Authorization": "Bearer secret"})
    assert response.status_code == 429
    assert response.json() == COMPLETION
    assert response.headers["content-type"] == "application/json"
    sent = _Handler.seen[0]
    assert sent["headers"]["authorization"] == "Bearer secret"
    assert "expect" not in sent["headers"]
    assert json.loads(sent["body"]) == {"q": 1}


def test_compressed_response_is_decoded_once(server):
    with _client() as client:
        assert client.post(f"{server}/gzip", json={}).json() == {"ok": True}


def test_stream_arrives_before_the_response_ends(server):
    with _client() as client, client.stream("POST", f"{server}/v1/chat/completions", json={"stream": True}) as response:
        chunks = response.iter_bytes()
        started = time.monotonic()
        first = next(chunks)
        assert b'"he"' in first
        assert time.monotonic() - started < 0.4  # the second chunk is sent 0.5 s later
        rest = b"".join(chunks)
    assert b'"llo"' in rest and b"[DONE]" in rest


def test_read_timeout_maps_to_httpx_error(server):
    with _client(timeout=1) as client, pytest.raises(httpx.ReadTimeout):
        client.post(f"{server}/slow", json={})


def test_refused_connection_maps_to_connect_error():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with _client() as client, pytest.raises(httpx.ConnectError):
        client.post(f"http://127.0.0.1:{port}/x", json={})


def test_credentials_stay_off_the_command_line(server, monkeypatch):
    commands: list[list[str]] = []
    real_popen = subprocess.Popen

    def spy(command, *args, **kwargs):
        commands.append(command)
        return real_popen(command, *args, **kwargs)

    monkeypatch.setattr(curl_transport.subprocess, "Popen", spy)
    with _client() as client:
        client.post(f"{server}/x", json={}, headers={"Authorization": "Bearer secret"})
    assert commands and not any("secret" in part for part in commands[0])


def test_openai_client_uses_curl_when_enabled(server, monkeypatch):
    from llm.client import _openai_client

    monkeypatch.setenv("MODEL_HTTP_TRANSPORT", "curl")
    client = _openai_client(api_key="k", base_url=f"{server}/v1", timeout=10, max_retries=0)

    assert isinstance(client._client._transport, CurlTransport)
    reply = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
    assert reply.choices[0].message.content == "hi"
    words = [chunk.choices[0].delta.content
             for chunk in client.chat.completions.create(model="m", messages=[], stream=True)]
    assert words == ["he", "llo"]


def test_default_transport_is_unchanged(monkeypatch):
    from llm.client import _openai_client

    monkeypatch.delenv("MODEL_HTTP_TRANSPORT", raising=False)
    client = _openai_client(api_key="k", base_url="http://127.0.0.1:9/v1", timeout=10, max_retries=0)
    assert not isinstance(client._client._transport, CurlTransport)
