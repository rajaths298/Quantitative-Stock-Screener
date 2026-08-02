"""Data-access layer: live fetch (cached, retried) plus a synthetic generator.

This module is a deliberate addition to the original module list. It exists so that
:mod:`quant_screener.screener` can stay focused on scoring while all of the messy
realities of market-data access live in one place:

* **Caching.** Fetched history is written to ``.cache/`` as CSV and reused, so repeated
  runs neither hammer the vendor nor depend on network availability.
* **Retry with backoff.** Yahoo Finance rate-limits anonymous access (HTTP 429).
  Fetches retry with exponential backoff and degrade gracefully — a single bad or
  missing ticker is dropped, never fatal.
* **Synthetic fallback.** ``synthetic_prices`` produces deterministic geometric
  Brownian-motion OHLC so the screener, backtester, and test suite run fully offline
  and reproducibly. This is what ``--offline`` uses. Synthetic data is clearly *not*
  real and must never be presented as a performance claim.
"""

from __future__ import annotations

import math
import os
import time
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from . import config

OHLC_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


# ---------------------------------------------------------------------------
# Caching helpers
# ---------------------------------------------------------------------------
def _cache_path(cache_dir: str, ticker: str, period: str) -> str:
    """Return the on-disk cache path for one ticker/period combination."""
    safe = ticker.replace("/", "_").replace("\\", "_")
    return os.path.join(cache_dir, f"{safe}__{period}.csv")


def _read_cache(path: str) -> pd.DataFrame | None:
    """Load a cached OHLC frame, or ``None`` if absent/corrupt."""
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    except Exception:
        return None
    if df.empty or not set(OHLC_COLUMNS).issubset(df.columns):
        return None
    return df[OHLC_COLUMNS]


def _write_cache(path: str, df: pd.DataFrame) -> None:
    """Persist an OHLC frame to the cache (best-effort; failures are non-fatal)."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Live fetch
# ---------------------------------------------------------------------------
def _normalise_ohlc(raw: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    """Coerce a yfinance frame into a clean single-ticker OHLC frame.

    yfinance returns either flat columns (single ticker) or a column MultiIndex
    (batch). This flattens both to ``OHLC_COLUMNS`` and drops all-NaN rows.
    """
    if raw is None or len(raw) == 0:
        return None
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # Column level containing the OHLC field names varies by yfinance version;
        # pick whichever level holds "Close".
        lvl = 0 if "Close" in df.columns.get_level_values(0) else 1
        other = 1 - lvl
        # Select this ticker's slice if present, else assume single-ticker batch.
        tickers = df.columns.get_level_values(other).unique()
        if ticker in tickers:
            df = df.xs(ticker, axis=1, level=other)
        else:
            df.columns = df.columns.get_level_values(lvl)
    missing = [c for c in OHLC_COLUMNS if c not in df.columns]
    if missing:
        return None
    df = df[OHLC_COLUMNS].dropna(how="all")
    df.index = pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if len(df) else None


def _fetch_one_live(ticker: str, period: str, cfg: config.DataCfg) -> pd.DataFrame | None:
    """Fetch one ticker from yfinance with retry + exponential backoff.

    Returns ``None`` on persistent failure so the caller can drop the name without
    crashing the run.
    """
    import yfinance as yf  # imported lazily so offline/tests need no network stack

    for attempt in range(cfg.max_retries):
        try:
            raw = yf.download(
                ticker,
                period=period,
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            df = _normalise_ohlc(raw, ticker)
            if df is not None and len(df):
                return df
        except Exception:
            pass
        # Backoff before the next attempt (skip the wait after the final try).
        if attempt < cfg.max_retries - 1:
            time.sleep(cfg.backoff_base_s ** (attempt + 1))
    return None


def get_prices(
    tickers: Iterable[str],
    period: str,
    *,
    offline: bool = False,
    cache: bool = True,
    cfg: config.DataCfg = config.DATA_CFG,
) -> dict[str, pd.DataFrame]:
    """Return ``{ticker: OHLC DataFrame}`` for the given tickers.

    Args:
        tickers: Symbols to fetch.
        period: yfinance period string (e.g. ``"10y"``). Also used as a cache key.
        offline: If true, skip the network entirely and return deterministic
            synthetic history. This is what powers ``--offline`` and the tests.
        cache: If true, read/write the on-disk CSV cache around live fetches.
        cfg: Data-access configuration.

    Graceful degradation: names that cannot be fetched (bad symbol, rate limit,
    empty response) are simply omitted from the result — a run never crashes because
    of one ticker.
    """
    tickers = list(dict.fromkeys(tickers))  # de-dupe, preserve order
    if offline:
        return synthetic_prices(tickers, cfg.synthetic_days, cfg.synthetic_seed)

    out: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        path = _cache_path(cfg.cache_dir, ticker, period)
        if cache:
            cached = _read_cache(path)
            if cached is not None:
                out[ticker] = cached
                continue
        df = _fetch_one_live(ticker, period, cfg)
        if df is None:
            continue
        if cache:
            _write_cache(path, df)
        out[ticker] = df
    return out


# ---------------------------------------------------------------------------
# Fundamentals
# ---------------------------------------------------------------------------
def get_info(
    tickers: Iterable[str],
    *,
    offline: bool = False,
    cfg: config.DataCfg = config.DATA_CFG,
) -> dict[str, dict]:
    """Return ``{ticker: info dict}`` of fundamental fields.

    Live mode pulls ``yfinance.Ticker(...).info`` (best effort; missing names yield an
    empty dict so downstream fundamental factors degrade to NaN). Offline mode
    synthesises plausible, deterministic fundamentals so the live-screen demo still
    exercises the fundamental factors.
    """
    tickers = list(dict.fromkeys(tickers))
    if offline:
        return {t: _synthetic_info(t, cfg.synthetic_seed) for t in tickers}

    import yfinance as yf

    out: dict[str, dict] = {}
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info
            out[ticker] = dict(info) if isinstance(info, Mapping) else {}
        except Exception:
            out[ticker] = {}
    return out


# ---------------------------------------------------------------------------
# Synthetic (deterministic) data
# ---------------------------------------------------------------------------
def _ticker_seed(ticker: str, base_seed: int) -> int:
    """Derive a stable per-ticker RNG seed (independent of Python hash salting)."""
    return base_seed + sum(ord(c) * (i + 1) for i, c in enumerate(ticker))


def _synthetic_info(ticker: str, base_seed: int) -> dict:
    """Deterministic, plausible fundamentals for offline mode."""
    rng = np.random.default_rng(_ticker_seed(ticker, base_seed) + 101)
    return {
        "trailingPE": float(rng.uniform(8.0, 40.0)),
        "returnOnEquity": float(rng.uniform(0.02, 0.45)),
        "profitMargins": float(rng.uniform(0.03, 0.35)),
        "debtToEquity": float(rng.uniform(10.0, 220.0)),  # yfinance reports as a percent
    }


def synthetic_prices(
    tickers: Iterable[str],
    n_days: int,
    seed: int,
    *,
    end: pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate deterministic geometric Brownian-motion OHLC for each ticker.

    Each name gets its own drift and volatility (derived from a stable per-ticker
    seed) so the cross-section has genuine dispersion for the screener and backtester
    to rank. The result is fully reproducible, which is exactly what the test suite
    and the ``--offline`` demo need.

    Args:
        tickers: Symbols to synthesise.
        n_days: Number of business days of history to generate.
        seed: Global base seed; combined with each ticker for per-name streams.
        end: Last date in the series (defaults to a fixed reference date so output is
            reproducible regardless of the calendar day the code runs).
    """
    tickers = list(dict.fromkeys(tickers))
    end = pd.Timestamp("2025-06-30") if end is None else pd.Timestamp(end)
    index = pd.bdate_range(end=end, periods=n_days, name="Date")

    out: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        rng = np.random.default_rng(_ticker_seed(ticker, seed))
        mu_annual = rng.uniform(-0.05, 0.30)
        vol_annual = rng.uniform(0.12, 0.45)
        mu_d = mu_annual / 252.0
        vol_d = vol_annual / math.sqrt(252.0)

        shocks = rng.normal(mu_d - 0.5 * vol_d**2, vol_d, size=n_days)
        base = float(rng.uniform(40.0, 400.0))
        close = base * np.exp(np.cumsum(shocks))

        # Build a coherent OHLC bar around each close.
        open_ = np.empty(n_days)
        open_[0] = close[0] / math.exp(shocks[0])
        open_[1:] = close[:-1]
        intraday = np.abs(rng.normal(0.0, vol_d, size=n_days))
        high = np.maximum(open_, close) * (1.0 + intraday)
        low = np.minimum(open_, close) * (1.0 - intraday)
        volume = rng.integers(1_000_000, 20_000_000, size=n_days).astype(float)

        out[ticker] = pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
            index=index,
        )
    return out


def to_close_panel(prices: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Assemble a wide ``date x ticker`` adjusted-close panel from per-ticker frames.

    Columns with no data are dropped. The panel is the point-in-time substrate the
    backtester slices with ``.loc[:as_of_date]`` — never reindexed with future dates.
    """
    closes = {t: df["Close"] for t, df in prices.items() if "Close" in df and len(df)}
    if not closes:
        return pd.DataFrame()
    panel = pd.DataFrame(closes).sort_index()
    return panel
