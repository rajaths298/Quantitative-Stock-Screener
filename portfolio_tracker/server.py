"""A tiny stdlib HTTP server: serves the UI page and three JSON endpoints.

No web framework — ``http.server`` from the standard library is entirely sufficient
for a single-user local app, and it keeps the dependency list at exactly what the
quant projects already use.

Routes:
    GET  /               -> the single-page UI (app.html)
    GET  /api/portfolio  -> holdings enriched with cached quotes (no network)
    POST /api/holdings   -> replace the holdings list (add/edit/delete all flow here)
    POST /api/refresh    -> fetch live quotes, stamp the time, return the new payload

The client always sends the *entire* holdings list on change. For a personal list of
tens of rows, last-write-wins whole-document sync is simpler and more robust than a
partial-update protocol, and it pairs naturally with the atomic file write.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from . import logic, quotes, store

APP_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.html")

# A process-wide lock serialises read-modify-write cycles on the data file so the
# threaded server cannot interleave two saves.
_LOCK = threading.Lock()


def _now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


class Handler(BaseHTTPRequestHandler):
    """Request handler; the data-file path comes from the server instance."""

    server_version = "portfolio_tracker/0.1"

    # -- plumbing -----------------------------------------------------------
    @property
    def data_path(self) -> str:
        return getattr(self.server, "data_path", store.DEFAULT_PATH)

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet by default
        pass

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: Any, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def _read_body(self) -> Optional[Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, json.JSONDecodeError):
            return None

    # -- routes -------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        if self.path == "/" or self.path.startswith("/index"):
            try:
                with open(APP_HTML, "rb") as fh:
                    self._send(200, fh.read(), "text/html; charset=utf-8")
            except OSError:
                self._send(500, b"app.html missing", "text/plain")
        elif self.path == "/api/portfolio":
            with _LOCK:
                data = store.load(self.data_path)
            self._send_json(logic.payload(data))
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/api/holdings":
            body = self._read_body()
            if not isinstance(body, list):
                self._send_json({"error": "expected a JSON list of holdings"}, 400)
                return
            cleaned = []
            for item in body:
                if not isinstance(item, dict):
                    self._send_json({"error": "holdings must be objects"}, 400)
                    return
                err = store.validate_holding(item)
                if err:
                    self._send_json({"error": err}, 400)
                    return
                cleaned.append(store.clean_holding(item))
            with _LOCK:
                data = store.load(self.data_path)
                data["holdings"] = cleaned
                store.save(data, self.data_path)
            self._send_json(logic.payload(data))
        elif self.path == "/api/refresh":
            with _LOCK:
                data = store.load(self.data_path)
                tickers = [h["ticker"] for h in data["holdings"]]
            fetched = quotes.fetch_quotes(tickers)  # network outside the lock
            with _LOCK:
                data = store.load(self.data_path)
                # Keep the previous quote when a fetch fails: a stale-but-dated price
                # beats a blank, and last_refreshed tells the user how stale.
                merged = dict(data.get("quotes", {}))
                for t, stats in fetched.items():
                    if stats.get("price") is not None:
                        merged[t] = stats
                data["quotes"] = merged
                if any(s.get("price") is not None for s in fetched.values()):
                    data["last_refreshed"] = _now_iso()
                store.save(data, self.data_path)
            out = logic.payload(data)
            out["fetch_failures"] = sorted(
                t for t, s in fetched.items() if s.get("price") is None)
            self._send_json(out)
        else:
            self._send(404, b"not found", "text/plain")


def make_server(port: int, data_path: str = store.DEFAULT_PATH) -> ThreadingHTTPServer:
    """Build the server, walking up from ``port`` if it is already taken."""
    last_err: Optional[OSError] = None
    for candidate in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", candidate), Handler)
            httpd.data_path = data_path  # type: ignore[attr-defined]
            return httpd
        except OSError as exc:
            last_err = exc
    raise last_err or OSError("no free port found")
