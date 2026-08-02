"""Shared, network-free fixtures. Deterministic synthetic data only — tests must never
depend on a vendor being up or polite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing_harness.data import prices


@pytest.fixture(scope="session")
def panel():
    """A 10-name, ~6-year synthetic OHLCV panel (sector-correlated, one cointegrated pair)."""
    tickers = ["A1", "B2", "C3", "D4", "E5", "F6", "G7", "H8", "I9", "J10"]
    return prices.synthetic_prices(tickers, n_days=1512, seed=42)


@pytest.fixture
def make_ohlc():
    """Factory: OHLC frame from explicit per-field arrays (defaults derived from close)."""
    def _make(close, open_=None, high=None, low=None, volume=None, start="2019-01-01"):
        close = np.asarray(close, dtype=float)
        idx = pd.bdate_range(start=start, periods=len(close), name="Date")
        open_ = close if open_ is None else np.asarray(open_, dtype=float)
        return pd.DataFrame(
            {
                "Open": open_,
                "High": close * 1.005 if high is None else np.asarray(high, dtype=float),
                "Low": close * 0.995 if low is None else np.asarray(low, dtype=float),
                "Close": close,
                "Volume": np.full(len(close), 1e6) if volume is None else np.asarray(volume, dtype=float),
            },
            index=idx,
        )
    return _make


@pytest.fixture
def trend_series():
    """A long, clean uptrend with a dip in the middle (for entries needing pullbacks)."""
    n = 700
    base = 100.0 * (1.0 + 0.0015) ** np.arange(n)
    dip = np.ones(n)
    dip[400:410] = np.linspace(1.0, 0.94, 10)   # sharp 6% pullback
    dip[410:425] = np.linspace(0.94, 1.0, 15)   # recovery
    return base * dip
