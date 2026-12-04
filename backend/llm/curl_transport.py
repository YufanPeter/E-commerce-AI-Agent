"""Send model API requests through the system curl instead of Python's HTTP stack.

Some networks stall Python TLS connections to the model providers while curl on the same
machine works. Set ``MODEL_HTTP_TRANSPORT=curl`` to route chat, embedding and rerank calls
through curl; everything above the transport (SDK retries, timeouts, provider fallback,
streaming) behaves as before.

Each request starts one curl process. Credentials go to curl through a private header file,
never on the command line, and the file is removed once curl has sent the request.
"""

from __future__ import annotations

import os
import select
import shutil
import subprocess
import tempfile
from typing import Iterator

import httpx

ENV_VAR = "MODEL_HTTP_TRANSPORT"

# Headers curl manages itself; passing them through would conflict with what it sends.
_SKIP_REQUEST_HEADERS = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding"}
# curl decodes and de-chunks the body, so these no longer describe what we hand back.
_SKIP_RESPONSE_HEADERS = {"content-encoding", "content-length", "transfer-encoding"}

_CONNECT_ERRORS = {5, 6, 7, 35, 60}  # proxy/DNS lookup, connect, TLS handshake, certificate
_TIMEOUT = 28


def enabled() -> bool:
    return os.getenv(ENV_VAR, "").strip().lower() == "curl"


def transport_or_none() -> httpx.BaseTransport | None:
    """The curl transport when ``MODEL_HTTP_TRANSPORT=curl``, otherwise httpx's default."""
    return CurlTransport() if enabled() else None


def _error(returncode: int, stderr: bytes, request: httpx.Request, connected: bool) -> httpx.TransportError:
    message = f"curl exit {returncode}: {stderr.decode(errors='replace').strip()[:300]}"
    if returncode == _TIMEOUT:
        return (httpx.ReadTimeout if connected else httpx.ConnectTimeout)(message, request=request)
    if returncode in _CONNECT_ERRORS and not connected:
        return httpx.ConnectError(message, request=request)
    return httpx.RemoteProtocolError(message, request=request)


class _Output:
    """curl's stdout, read with httpx's read timeout: the longest wait for the next bytes."""

    def __init__(self, proc: subprocess.Popen, request: httpx.Request, read_timeout: float | None) -> None:
        self.proc = proc
        self._request = request
        self._timeout = read_timeout
        self._fd = proc.stdout.fileno()  # type: ignore[union-attr]
        self._buffer = b""

    def chunk(self) -> bytes:
        """The next bytes curl wrote; empty once it is done."""
        if self._buffer:
            data, self._buffer = self._buffer, b""
            return data
        if self._timeout is not None and not select.select([self._fd], [], [], self._timeout)[0]:
            self.close()
            raise httpx.ReadTimeout(f"no data from the server for {self._timeout:g} s", request=self._request)
        return os.read(self._fd, 65536)

    def readline(self) -> bytes:
        while b"\n" not in self._buffer:
            data = self.chunk()
            if not data:
                line, self._buffer = self._buffer, b""
                return line
            self._buffer += data
        line, _, self._buffer = self._buffer.partition(b"\n")
        return line + b"\n"

    def failure(self, connected: bool) -> httpx.TransportError | None:
        """The transport error curl exited with, if any."""
        returncode = self.proc.wait()
        if not returncode:
            return None
        return _error(returncode, self.proc.stderr.read() if self.proc.stderr else b"", self._request, connected)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        for pipe in (self.proc.stdout, self.proc.stderr):
            if pipe:
                pipe.close()


class _CurlStream(httpx.SyncByteStream):
    """The response body as curl writes it, so streamed replies arrive chunk by chunk."""

    def __init__(self, output: _Output) -> None:
        self._output = output

    def __iter__(self) -> Iterator[bytes]:
        while data := self._output.chunk():
            yield data
        if error := self._output.failure(connected=True):
            raise error

    def close(self) -> None:
        self._output.close()


class CurlTransport(httpx.BaseTransport):
    def __init__(self, curl: str | None = None) -> None:
        self._curl = curl or shutil.which("curl") or "/usr/bin/curl"

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        timeout = request.extensions.get("timeout") or {}
        fd, header_path = tempfile.mkstemp(prefix="model-http-", suffix=".hdr")  # mode 0600
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as header_file:
                for key, value in request.headers.multi_items():
                    if key.lower() not in _SKIP_REQUEST_HEADERS:
                        header_file.write(f"{key}: {value}\n")
                header_file.write("Expect:\n")  # no 100-continue round trip on large bodies
            proc = subprocess.Popen(
                self._command(request, header_path, timeout, bool(body)),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            assert proc.stdin is not None
            try:
                proc.stdin.write(body)
            except BrokenPipeError:
                pass  # curl failed before reading the body; its exit code says why
            proc.stdin.close()
            output = _Output(proc, request, timeout.get("read"))
            try:
                status, headers = self._read_head(output, request)
            except BaseException:
                output.close()
                raise
        finally:
            os.unlink(header_path)
        return httpx.Response(status, headers=headers, stream=_CurlStream(output), request=request)

    def _command(self, request: httpx.Request, header_path: str, timeout: dict, has_body: bool) -> list[str]:
        command = [
            self._curl, "--silent", "--show-error", "--include", "--no-buffer", "--http1.1", "--compressed",
            "--request", request.method, "--header", f"@{header_path}",
        ]
        if timeout.get("connect"):
            command += ["--connect-timeout", f"{timeout['connect']:g}"]
        if has_body:
            command += ["--data-binary", "@-"]
        return [*command, str(request.url)]

    @staticmethod
    def _read_head(output: _Output, request: httpx.Request) -> tuple[int, list[tuple[str, str]]]:
        """Status and headers of the final response, skipping 1xx and proxy CONNECT replies."""
        while True:
            status_line = output.readline()
            if not status_line:
                raise output.failure(connected=False) or httpx.RemoteProtocolError(
                    "curl exited without a response", request=request)
            parts = status_line.decode("latin-1").split(None, 2)
            if len(parts) < 2 or not parts[0].startswith("HTTP/"):
                raise httpx.RemoteProtocolError(f"unexpected status line {status_line[:80]!r}", request=request)
            status = int(parts[1])
            reason = parts[2].strip().lower() if len(parts) > 2 else ""
            headers: list[tuple[str, str]] = []
            while (line := output.readline().rstrip(b"\r\n")):
                name, _, value = line.decode("latin-1").partition(":")
                if name.strip().lower() not in _SKIP_RESPONSE_HEADERS:
                    headers.append((name.strip(), value.strip()))
            if status < 200 or (status == 200 and reason == "connection established"):
                continue
            return status, headers
