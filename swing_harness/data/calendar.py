"""Optional event calendar: earnings dates (and a stub for econ events).

Trading into an earnings report turns a swing setup into a coin-flip on a gap, so the
harness wants to *flag or avoid* the days around earnings. Like the news layer this is
best-effort and graceful: when the dates cannot be obtained the blackout panel is simply
all-``False`` and nothing is filtered.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def earnings_dates(ticker: str, *, offline: bool = False) -> list[pd.Timestamp]:
    """Best-effort list of earnings dates for a ticker; ``[]`` if unavailable/offline."""
    if offline:
        return []
    try:  # pragma: no cover - network path
        import yfinance as yf

        df = yf.Ticker(ticker).get_earnings_dates(limit=40)
        if df is None or len(df) == 0:
            return []
        return [pd.Timestamp(ts).normalize().tz_localize(None) for ts in df.index]
    except Exception:
        return []


def earnings_blackout_panel(
    tickers: Iterable[str],
    index: pd.DatetimeIndex,
    *,
    window: int = 2,
    offline: bool = False,
) -> pd.DataFrame:
    """``date x ticker`` boolean panel: True within ``window`` trading days of earnings.

    All-``False`` (nothing flagged) when the calendar is unavailable — the graceful no-op
    that keeps the harness fully functional on price data alone.
    """
    tickers = list(dict.fromkeys(tickers))
    panel = pd.DataFrame(False, index=index, columns=tickers)
    if offline:
        return panel
    for ticker in tickers:  # pragma: no cover - network path
        dates = earnings_dates(ticker, offline=offline)
        for d in dates:
            if d < index[0] or d > index[-1]:
                continue
            pos = index.searchsorted(d)
            lo = max(0, pos - window)
            hi = min(len(index), pos + window + 1)
            panel.iloc[lo:hi, panel.columns.get_loc(ticker)] = True
    return panel
