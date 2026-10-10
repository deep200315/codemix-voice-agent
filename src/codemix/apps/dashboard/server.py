"""Serves the live ASR eval dashboard and its /api/summary JSON."""

import socketserver
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from codemix.domain.asr_eval import AsrRunMeta, AsrUtterance
from codemix.evals.live.asr_summary import summarize
from codemix.evals.stage.progress import ProgressLog

PAGE = Path(__file__).parent / "static" / "index.html"


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self) -> None:
        # HTTPServer.server_bind does a reverse-DNS getfqdn(), which can take ~20 s.
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name, self.server_port = str(host), int(port)


class _SummaryCache:
    """Recomputes only when the progress log changes."""

    def __init__(self, log: ProgressLog) -> None:
        self.log = log
        self._key: tuple[float, int] | None = None
        self._utts: list[AsrUtterance] = []
        self._meta: AsrRunMeta | None = None

    def json(self) -> bytes | None:
        stat = self.log.path.stat() if self.log.path.exists() else None
        key = (stat.st_mtime, stat.st_size) if stat else (0.0, 0)
        if key != self._key:
            self._meta, self._utts = self.log.read()
            self._key = key
        if self._meta is None:
            return None
        summary = summarize(self._meta, self._utts, now=datetime.now(UTC))
        return summary.model_dump_json().encode()


def make_server(
    log: ProgressLog, *, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    cache = _SummaryCache(log)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: HTTPStatus, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/summary":
                body = cache.json()
                if body is None:
                    self._send(HTTPStatus.NOT_FOUND, b'{"error":"no run yet"}', "application/json")
                else:
                    self._send(HTTPStatus.OK, body, "application/json")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def log_message(self, format: str, *args: object) -> None:
            pass

    return _Server((host, port), Handler)
