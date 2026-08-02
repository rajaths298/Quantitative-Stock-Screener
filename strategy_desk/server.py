"""Local HTTP server for the strategy desk (stdlib only, same pattern as the tracker).

Routes:
    GET  /              -> the single-page UI (desk.html)
    GET  /api/state     -> cached picks + watchlist with the last ratings (no network)
    POST /api/generate  -> run the strategy pipeline (slow: tens of seconds live)
    POST /api/watch     -> add a pick to the watchlist (snapshots the entry)
    POST /api/refresh   -> re-rate the watchlist with fresh prices + the exit engine
    POST /api/remove    -> remove a watchlist entry {id}
    POST /api/settings  -> update settings (equity, profile)
    POST /api/scan      -> run the 1-7 day opportunity scanner (alerts card)

Scan results live in the workspace-shared ``opportunity_alerts.json`` (same store the
``scan`` CLI writes), so the desk card and the terminal always agree.

Generation results are cached in the data file, so opening the app is instant and the
pipeline only runs when asked.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from swing_harness import config as scfg
from swing_harness.data import prices as sprices
from swing_harness.opportunity import alerts as opp_alerts

from . import logic, pipeline, store

DESK_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "desk.html")
_LOCK = threading.Lock()


def _now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def apply_rotation_diff(picks: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    """Mark rotation between two generates: NEW rows and dropped tickers.

    Only across different as-of dates — re-generating the same day is a refresh, not
    rotation. Mutates and returns ``picks``.
    """
    prev_rows = {r["ticker"] for r in (prev or {}).get("rows", [])}
    same_day = (prev or {}).get("as_of") == picks.get("as_of")
    for row in picks["rows"]:
        row["new_today"] = (not same_day) and bool(prev_rows) \
            and row["ticker"] not in prev_rows
    now_rows = {r["ticker"] for r in picks["rows"]}
    picks["dropped"] = (sorted(prev_rows - now_rows)
                        if prev_rows and not same_day else [])
    picks["prev_as_of"] = (prev or {}).get("as_of")
    return picks


def _state(data: dict[str, Any], alerts_path: Optional[str] = None) -> dict[str, Any]:
    """Assemble the UI document from the stored data (no network)."""
    ratings = data.get("ratings") or {}
    rated_by_id = {r["id"]: r for r in ratings.get("rows", [])}
    merged = []
    for entry in data["watchlist"]:
        merged.append(rated_by_id.get(entry["id"], dict(entry)))
    return {
        "picks": data.get("picks"),
        "watchlist": merged,
        "ratings_at": ratings.get("at"),
        "totals": logic.desk_totals(merged),
        "settings": data["settings"],
        "profiles": sorted(scfg.PROFILES),
        "default_profile": pipeline.DESK_DEFAULT_PROFILE,
        "scan": opp_alerts.load_store(alerts_path).get("scan"),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "strategy_desk/0.1"

    @property
    def data_path(self) -> str:
        return getattr(self.server, "data_path", store.DEFAULT_PATH)

    @property
    def offline(self) -> bool:
        return bool(getattr(self.server, "offline", False))

    @property
    def alerts_path(self) -> Optional[str]:
        return getattr(self.server, "alerts_path", None)  # None -> shared default

    def log_message(self, fmt: str, *args: Any) -> None:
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
            return json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        except (ValueError, json.JSONDecodeError):
            return None

    # -- GET ------------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path.startswith("/index"):
            try:
                with open(DESK_HTML, "rb") as fh:
                    self._send(200, fh.read(), "text/html; charset=utf-8")
            except OSError:
                self._send(500, b"desk.html missing", "text/plain")
        elif self.path == "/api/state":
            with _LOCK:
                data = store.load(self.data_path)
            self._send_json(_state(data, self.alerts_path))
        else:
            self._send(404, b"not found", "text/plain")

    # -- POST -----------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        body = self._read_body()
        if body is None:
            self._send_json({"error": "bad JSON"}, 400)
            return

        if self.path == "/api/generate":
            with _LOCK:
                data = store.load(self.data_path)
                equity = float(data["settings"].get("equity") or 100_000.0)
                profile = data["settings"].get("profile") or pipeline.DESK_DEFAULT_PROFILE
            try:
                picks = pipeline.generate(profile, equity, offline=self.offline)
            except Exception as exc:
                self._send_json({"error": f"generate failed: {exc}"}, 502)
                return
            with _LOCK:
                data = store.load(self.data_path)
                data["picks"] = apply_rotation_diff(picks, data.get("picks"))
                store.save(data, self.data_path)
            self._send_json(_state(data, self.alerts_path))

        elif self.path == "/api/watch":
            ticker = str(body.get("ticker", "")).strip().upper()
            with _LOCK:
                data = store.load(self.data_path)
                picks = data.get("picks") or {}
                row = next((r for r in picks.get("rows", []) if r["ticker"] == ticker), None)
                if row is None:
                    self._send_json({"error": f"{ticker or '?'} is not in today's picks"}, 400)
                    return
                if any(e["ticker"] == ticker for e in data["watchlist"]):
                    self._send_json({"error": f"{ticker} is already on the watchlist"}, 400)
                    return
                shares = body.get("shares")
                try:
                    shares = float(shares) if shares is not None else float(row["suggested_shares"])
                except (TypeError, ValueError):
                    self._send_json({"error": "shares must be a number"}, 400)
                    return
                if shares < 0:
                    self._send_json({"error": "shares cannot be negative"}, 400)
                    return
                entry = store.new_entry(
                    ticker=ticker, entry_price=row["last"], shares=shares,
                    entry_atr=row.get("atr") or 0.0, entry_date=picks.get("as_of"),
                    strategies=row.get("strategies", ""),
                )
                data["watchlist"].append(entry)
                store.save(data, self.data_path)
            self._send_json(_state(data, self.alerts_path))

        elif self.path == "/api/refresh":
            with _LOCK:
                data = store.load(self.data_path)
                watchlist = list(data["watchlist"])
                picks = data.get("picks") or {}
                profile_name = data["settings"].get("profile") or pipeline.DESK_DEFAULT_PROFILE
            profile = scfg.PROFILES[profile_name]
            tickers = [e["ticker"] for e in watchlist]
            histories = sprices.get_prices(tickers, "1y", offline=self.offline,
                                           cache=self.offline) if tickers else {}
            book = {r["ticker"] for r in picks.get("rows", [])} if picks else None
            rated = logic.rate_watchlist(watchlist, histories, profile, book)
            with _LOCK:
                data = store.load(self.data_path)
                data["ratings"] = {"at": _now_iso(), "rows": rated}
                store.save(data, self.data_path)
            self._send_json(_state(data, self.alerts_path))

        elif self.path == "/api/remove":
            entry_id = str(body.get("id", ""))
            with _LOCK:
                data = store.load(self.data_path)
                data["watchlist"] = [e for e in data["watchlist"] if e["id"] != entry_id]
                ratings = data.get("ratings") or {}
                if ratings:
                    ratings["rows"] = [r for r in ratings.get("rows", []) if r["id"] != entry_id]
                    data["ratings"] = ratings
                store.save(data, self.data_path)
            self._send_json(_state(data, self.alerts_path))

        elif self.path == "/api/scan":
            with _LOCK:
                data = store.load(self.data_path)
                equity = float(data["settings"].get("equity") or 100_000.0)
                profile_name = data["settings"].get("profile") or pipeline.DESK_DEFAULT_PROFILE
            try:
                # run_scan persists to the shared alerts store itself.
                opp_alerts.run_scan(
                    offline=self.offline, equity=equity,
                    profile=scfg.PROFILES[profile_name],
                    store_path=self.alerts_path,
                )
            except Exception as exc:
                self._send_json({"error": f"scan failed: {exc}"}, 502)
                return
            with _LOCK:
                data = store.load(self.data_path)
            self._send_json(_state(data, self.alerts_path))

        elif self.path == "/api/settings":
            with _LOCK:
                data = store.load(self.data_path)
                if "equity" in body:
                    try:
                        data["settings"]["equity"] = max(float(body["equity"]), 0.0)
                    except (TypeError, ValueError):
                        self._send_json({"error": "equity must be a number"}, 400)
                        return
                if "profile" in body and body["profile"] in scfg.PROFILES:
                    data["settings"]["profile"] = body["profile"]
                store.save(data, self.data_path)
            self._send_json(_state(data, self.alerts_path))

        else:
            self._send(404, b"not found", "text/plain")


def make_server(port: int, data_path: str = store.DEFAULT_PATH,
                offline: bool = False,
                alerts_path: Optional[str] = None) -> ThreadingHTTPServer:
    """Build the server, walking up from ``port`` if it is taken."""
    last_err: Optional[OSError] = None
    for candidate in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", candidate), Handler)
            httpd.data_path = data_path      # type: ignore[attr-defined]
            httpd.offline = offline          # type: ignore[attr-defined]
            httpd.alerts_path = alerts_path  # type: ignore[attr-defined]
            return httpd
        except OSError as exc:
            last_err = exc
    raise last_err or OSError("no free port found")
