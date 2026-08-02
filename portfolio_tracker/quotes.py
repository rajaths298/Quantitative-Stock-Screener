"""Live quote + risk-stat fetching via yfinance — server-side, concurrent, graceful.

Each refresh now pulls a short daily history per ticker (not just the last trade) so the
app can show *risk*, not only price: day change, 20-day annualised volatility, and the
14-day ATR that drives suggested stops. Everything is best-effort per ticker — a bad
symbol or a rate-limited vendor yields ``None`` fields for that name and never breaks
the refresh for the rest of the list.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Optional

VOL_WINDOW = 20
ATR_WINDOW = 14


def _fetch_one(ticker: str) -> dict:
    """Best-effort quote + risk stats for one ticker.

    Returns ``{price, prev_close, day_change_pct, vol_ann, atr}`` with ``None`` for
    anything unavailable. Uses ~3 months of daily bars: enough for a 20-day vol and a
    14-day ATR with margin, cheap enough to refresh on demand.
    """
    out: dict = {"price": None, "prev_close": None, "day_change_pct": None,
                 "vol_ann": None, "atr": None}
    try:
        import numpy as np
        import yfinance as yf

        t = yf.Ticker(ticker)
        hist = t.history(period="3mo", auto_adjust=True)
        closes = hist["Close"].dropna() if "Close" in hist else None

        # Latest price: prefer the near-real-time fast_info, fall back to last close.
        price: Optional[float] = None
        try:
            fast = t.fast_info["last_price"]
            if fast is not None and float(fast) > 0:
                price = float(fast)
        except Exception:
            pass
        if price is None and closes is not None and len(closes):
            price = float(closes.iloc[-1])
        if price is None or price <= 0:
            return out
        out["price"] = price

        if closes is None or len(closes) < 2:
            return out
        # Previous *completed* close: if fast_info matches the last bar (market closed),
        # compare against the bar before it; intraday, the last bar is yesterday.
        prev = float(closes.iloc[-2]) if math.isclose(price, float(closes.iloc[-1]),
                                                      rel_tol=1e-4) else float(closes.iloc[-1])
        out["prev_close"] = prev
        if prev > 0:
            out["day_change_pct"] = price / prev - 1.0

        if len(closes) >= VOL_WINDOW + 1:
            rets = np.diff(np.log(closes.to_numpy()[-(VOL_WINDOW + 1):]))
            out["vol_ann"] = float(np.std(rets, ddof=1) * math.sqrt(252.0))

        if {"High", "Low", "Close"}.issubset(hist.columns) and len(hist) >= ATR_WINDOW + 1:
            high = hist["High"].to_numpy(dtype=float)
            low = hist["Low"].to_numpy(dtype=float)
            close = hist["Close"].to_numpy(dtype=float)
            prev_c = np.roll(close, 1)
            tr = np.maximum(high - low,
                            np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))[1:]
            atr = float(np.mean(tr[:ATR_WINDOW]))
            for v in tr[ATR_WINDOW:]:
                atr = (atr * (ATR_WINDOW - 1) + float(v)) / ATR_WINDOW
            out["atr"] = atr
    except Exception:
        pass
    return out


def fetch_quotes(tickers: Iterable[str], max_workers: int = 8) -> dict[str, dict]:
    """Fetch quote + risk stats for a set of tickers concurrently.

    Returns ``{ticker: stats-dict}`` for every requested ticker (deduplicated,
    uppercased). A stats dict with ``price is None`` means "no quote" — rendered
    honestly by the UI rather than papered over.
    """
    unique = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
    if not unique:
        return {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(unique))) as pool:
        stats = list(pool.map(_fetch_one, unique))
    return dict(zip(unique, stats))
