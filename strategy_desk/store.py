"""On-disk persistence for the strategy desk.

One JSON document: the latest generated picks payload (cached per day, so reopening
the app does not re-run the ~minute-long pipeline), the desk watchlist (entries the
user actually took, with their entry snapshots), and settings. Writes are atomic so a
crash can never corrupt the file.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.json")

_EMPTY: dict[str, Any] = {
    "picks": None,          # last generated picks payload (incl. backtest stats)
    "watchlist": [],        # entries: id/ticker/entry_date/entry_price/shares/entry_atr
    "settings": {"equity": 100_000.0, "profile": None},
}


def load(path: str = DEFAULT_PATH) -> dict[str, Any]:
    """Load the document; missing or corrupt files degrade to an empty desk."""
    if not os.path.exists(path):
        return json.loads(json.dumps(_EMPTY))
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return json.loads(json.dumps(_EMPTY))
    if not isinstance(raw, dict):
        return json.loads(json.dumps(_EMPTY))
    out = json.loads(json.dumps(_EMPTY))
    out["picks"] = raw.get("picks")
    out["watchlist"] = raw.get("watchlist", []) or []
    settings = raw.get("settings") or {}
    out["settings"].update({k: v for k, v in settings.items() if v is not None})
    return out


def save(data: dict[str, Any], path: str = DEFAULT_PATH) -> None:
    """Atomically persist the document."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def new_entry(ticker: str, entry_price: float, shares: float, entry_atr: float,
              entry_date: str, strategies: str = "") -> dict:
    """A canonical watchlist entry: the snapshot the exit engine rates against."""
    return {
        "id": os.urandom(8).hex(),
        "ticker": str(ticker).strip().upper(),
        "entry_date": entry_date,
        "entry_price": float(entry_price),
        "shares": float(shares),
        "entry_atr": float(entry_atr),
        "strategies": strategies,
    }
