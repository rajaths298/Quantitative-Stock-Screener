"""On-disk persistence for the portfolio.

One JSON document holds everything: the holdings list, the last known quote per
ticker, and the last-refreshed timestamp. Quotes are persisted too, so reopening the
app offline still shows the most recent known prices (clearly timestamped) instead of
a blank table.

Writes are atomic (write to a temp file, then ``os.replace``) so a crash mid-write can
never corrupt the user's list — for a personal data file, that guarantee matters more
than write speed.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Optional

# The data file lives next to the package so it is found regardless of the working
# directory the app was launched from. Overridable for tests / custom setups.
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.json")

_EMPTY: dict[str, Any] = {"holdings": [], "quotes": {}, "last_refreshed": None}

HOLDING_FIELDS = ("id", "ticker", "name", "qty", "buy_price", "target_price", "stop_price")


def load(path: str = DEFAULT_PATH) -> dict[str, Any]:
    """Load the data document; a missing or corrupt file yields an empty portfolio.

    Corruption tolerance is deliberate: a half-written or hand-edited file should
    degrade to "start fresh", never to a crash that locks the user out of the app.
    """
    if not os.path.exists(path):
        return dict(_EMPTY, holdings=[], quotes={})
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return dict(_EMPTY, holdings=[], quotes={})
    if not isinstance(raw, dict):
        return dict(_EMPTY, holdings=[], quotes={})
    return {
        "holdings": raw.get("holdings", []) or [],
        "quotes": _migrate_quotes(raw.get("quotes", {}) or {}),
        "last_refreshed": raw.get("last_refreshed"),
    }


def _migrate_quotes(quotes: dict) -> dict:
    """Upgrade the v1 quote format (bare floats) to the stats-dict format in place.

    Old files stored ``{"AAPL": 314.86}``; the app now stores
    ``{"AAPL": {"price": ..., "vol_ann": ..., ...}}``. Migrating on load means an
    existing data file keeps working with prices intact (risk fields fill in on the
    next refresh).
    """
    out = {}
    for ticker, value in quotes.items():
        if isinstance(value, dict):
            out[ticker] = value
        elif isinstance(value, (int, float)):
            out[ticker] = {"price": float(value)}
    return out


def save(data: dict[str, Any], path: str = DEFAULT_PATH) -> None:
    """Atomically persist the data document."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):  # only on failure before replace
            try:
                os.remove(tmp)
            except OSError:
                pass


def validate_holding(item: dict) -> Optional[str]:
    """Return an error message if a holding dict is invalid, else ``None``.

    Kept intentionally light: the point is protecting the data file from garbage
    (missing ticker, non-numeric quantity), not second-guessing the user's numbers —
    a stop above the target is unusual but it is their call, not a validation error.

    ``qty`` (and ``buy_price``) may be 0/absent: that is a **watch-only** row — a name
    on the list with alert levels but no position yet.
    """
    ticker = str(item.get("ticker", "")).strip()
    if not ticker:
        return "ticker is required"
    if not str(item.get("name", "")).strip():
        return "name is required"
    rules = (("qty", False, True), ("buy_price", False, True),
             ("target_price", True, False), ("stop_price", False, False))
    for field, required, zero_ok in rules:
        value = item.get(field)
        if value is None:
            if required:
                return f"{field} is required"
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            return f"{field} must be a number"
        if number < 0 or (number == 0 and not zero_ok):
            return f"{field} must be positive"
    return None


def clean_holding(item: dict) -> dict:
    """Normalise a validated holding to the canonical stored shape."""
    stop = item.get("stop_price")
    buy = item.get("buy_price")
    return {
        "id": str(item.get("id") or os.urandom(8).hex()),
        "ticker": str(item["ticker"]).strip().upper(),
        "name": str(item["name"]).strip(),
        "qty": float(item.get("qty") or 0.0),
        "buy_price": float(buy) if buy else 0.0,   # 0 => watch-only, no cost basis
        "target_price": float(item["target_price"]),
        "stop_price": float(stop) if stop else None,
    }
