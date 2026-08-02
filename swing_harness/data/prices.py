"""OHLCV download with caching + retry, and a structured synthetic generator.

Live data comes from yfinance (corporate-action adjusted via ``auto_adjust``), wrapped in
an on-disk cache and exponential-backoff retry so a rate-limited or flaky vendor never
crashes a run and repeat runs need no network. A single bad ticker is dropped, not fatal.

The synthetic generator is deliberately *structured*, not pure noise: names load on a few
sector factors (so returns are correlated — giving the correlation-aware risk limits and
the ensemble's decorrelation filter something real to act on), and one pair is injected to
be genuinely cointegrated (so the pairs strategy has a spread to trade). This lets the
whole harness — including ``--offline`` demos and the test suite — run deterministically
with no network.
"""

from __future__ import annotations

import os
import time
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .. import config

OHLC_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
def _cache_path(cache_dir: str, ticker: str, period: str) -> str:
    safe = ticker.replace("/", "_").replace("\\", "_")
    return os.path.join(cache_dir, f"{safe}__{period}.csv")


def _read_cache(path: str) -> pd.DataFrame | None:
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
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Live fetch
# ---------------------------------------------------------------------------
def _normalise_ohlc(raw: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    if raw is None or len(raw) == 0:
        return None
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        lvl = 0 if "Close" in df.columns.get_level_values(0) else 1
        other = 1 - lvl
        tickers = df.columns.get_level_values(other).unique()
        if ticker in tickers:
            df = df.xs(ticker, axis=1, level=other)
        else:
            df.columns = df.columns.get_level_values(lvl)
    if not set(OHLC_COLUMNS).issubset(df.columns):
        return None
    df = df[OHLC_COLUMNS].dropna(how="all")
    df.index = pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df if len(df) else None


def _fetch_one_live(ticker: str, period: str, cfg: config.DataCfg) -> pd.DataFrame | None:
    import yfinance as yf  # lazy: offline/tests need no network stack

    for attempt in range(cfg.max_retries):
        try:
            raw = yf.download(ticker, period=period, auto_adjust=True,
                              progress=False, threads=False)
            df = _normalise_ohlc(raw, ticker)
            if df is not None and len(df):
                return df
        except Exception:
            pass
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
    """Return ``{ticker: OHLC DataFrame}``; missing/failed names are omitted, never fatal.

    ``offline=True`` returns deterministic synthetic history (no network) — the basis of
    ``--offline`` and every test.
    """
    tickers = list(dict.fromkeys(tickers))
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
# Synthetic (deterministic, structured) data
# ---------------------------------------------------------------------------
def _ticker_seed(ticker: str, base_seed: int) -> int:
    return base_seed + sum(ord(c) * (i + 1) for i, c in enumerate(ticker))


def _ohlc_from_close(close: np.ndarray, index: pd.DatetimeIndex, rng: np.random.Generator,
                     intraday: float) -> pd.DataFrame:
    """Wrap a close path in a coherent OHLC bar with overnight gaps.

    Opens gap away from the prior close: small noise every day plus occasional large
    (~2%) jumps on ~3% of days, half of them volume-confirmed. Real overnight gaps are
    what the gap strategy trades, so the synthetic data must contain them — a generator
    with ``open == prior close`` would silently make that strategy untestable offline.
    """
    n = len(close)
    gap_noise = rng.normal(0.0, intraday * 0.5, size=n)
    big_gap_day = rng.random(n) < 0.03
    big_gap = np.where(big_gap_day, rng.normal(0.0, 0.02, size=n), 0.0)
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1.0 + gap_noise[1:] + big_gap[1:])

    wig = np.abs(rng.normal(0.0, intraday, size=n))
    high = np.maximum(open_, close) * (1.0 + wig)
    low = np.minimum(open_, close) * (1.0 - wig)
    volume = rng.integers(1_000_000, 20_000_000, size=n).astype(float)
    # Volume-confirm roughly half of the large gaps so both the fade and the go legs
    # of the gap strategy see examples.
    confirmed = big_gap_day & (rng.random(n) < 0.5)
    volume = np.where(confirmed, volume * rng.uniform(2.5, 4.0, size=n), volume)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )


def synthetic_prices(
    tickers: Iterable[str],
    n_days: int,
    seed: int,
    *,
    end: pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    """Deterministic OHLC with sector-factor correlation and one cointegrated pair.

    Structure injected on purpose:

    * ``n_sectors`` common factors give same-sector names correlated returns.
    * The second ticker is rebuilt to be **cointegrated** with the first (its price tracks
      a hedge ratio times the first plus a mean-reverting spread), so the pairs strategy
      has a real spread to trade offline.
    """
    tickers = list(dict.fromkeys(tickers))
    end = pd.Timestamp("2025-06-30") if end is None else pd.Timestamp(end)
    index = pd.bdate_range(end=end, periods=n_days, name="Date")
    master = np.random.default_rng(seed)

    # Common sector factors (shared stochastic trends).
    n_sectors = 4
    factor_rets = master.normal(0.0002, 0.008, size=(n_days, n_sectors))

    closes: dict[str, np.ndarray] = {}
    for i, ticker in enumerate(tickers):
        rng = np.random.default_rng(_ticker_seed(ticker, seed))
        sector = i % n_sectors
        beta = rng.uniform(0.4, 1.1)
        idio_vol = rng.uniform(0.008, 0.018)
        drift = rng.uniform(-0.0001, 0.0004)
        rets = drift + beta * factor_rets[:, sector] + rng.normal(0.0, idio_vol, size=n_days)
        base = float(rng.uniform(40.0, 400.0))
        closes[ticker] = base * np.exp(np.cumsum(rets))

    # Inject a cointegrated relationship: ticker[1] = hedge * ticker[0] + OU spread.
    if len(tickers) >= 2:
        a = closes[tickers[0]]
        rng = np.random.default_rng(_ticker_seed(tickers[1], seed) + 999)
        hedge = rng.uniform(0.5, 1.5)
        spread = np.empty(n_days)
        spread[0] = 0.0
        kappa, sigma_s = 0.05, float(np.mean(a)) * 0.01  # OU mean-reversion of the spread
        for t in range(1, n_days):
            spread[t] = spread[t - 1] * (1 - kappa) + rng.normal(0.0, sigma_s)
        b = hedge * a + spread
        closes[tickers[1]] = np.maximum(b, 1.0)

    out: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        rng = np.random.default_rng(_ticker_seed(ticker, seed) + 7)
        out[ticker] = _ohlc_from_close(closes[ticker], index, rng, intraday=0.006)
    return out


# ---------------------------------------------------------------------------
# Panel helpers
# ---------------------------------------------------------------------------
def field_panel(prices: Mapping[str, pd.DataFrame], field: str) -> pd.DataFrame:
    """Wide ``date x ticker`` panel of one OHLC field, over the union calendar."""
    cols = {t: df[field] for t, df in prices.items() if field in df and len(df)}
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols).sort_index()


def close_panel(prices: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide ``date x ticker`` adjusted-close panel."""
    return field_panel(prices, "Close")
