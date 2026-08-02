"""portfolio_tracker — a small local web app for a personal holdings watchlist.

Holdings are saved to a JSON file on disk (they survive restarts), live prices come
from Yahoo Finance via yfinance (fetched server-side, so the browser needs no API key
and hits no CORS walls), and each holding gets a rule-based SELL/HOLD flag from the
target / stop-loss thresholds the user set.

The flags are threshold alerts, not financial advice, and the UI says so.
"""

from __future__ import annotations

__version__ = "0.1.0"
