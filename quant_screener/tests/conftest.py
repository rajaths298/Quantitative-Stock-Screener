"""Shared, network-free fixtures for the test suite.

Every fixture is deterministic and synthetic: the tests must never touch the network,
both so they are fast and reproducible in CI and so a rate-limited data vendor can never
turn a real bug into a flaky test (or vice versa).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_screener import data


@pytest.fixture
def make_ohlc():
    """Factory: build an OHLC frame from a list/array of closes (flat bars)."""
    def _make(close_values, start="2018-01-01", high=None, low=None):
        idx = pd.bdate_range(start=start, periods=len(close_values), name="Date")
        close = pd.Series(np.asarray(close_values, dtype=float), index=idx)
        frame = pd.DataFrame(
            {
                "Open": close.values,
                "High": close.values if high is None else np.asarray(high, dtype=float),
                "Low": close.values if low is None else np.asarray(low, dtype=float),
                "Close": close.values,
                "Volume": np.full(len(close), 1_000_000.0),
            },
            index=idx,
        )
        return frame
    return _make


@pytest.fixture
def geom_close():
    """A clean geometric series: close[i] = 100 * (1+g)**i with g = 0.001."""
    n, g = 300, 0.001
    idx = pd.bdate_range("2018-01-01", periods=n, name="Date")
    return pd.Series(100.0 * (1.0 + g) ** np.arange(n), index=idx), g, n


@pytest.fixture
def synth_prices():
    """A small deterministic synthetic universe of OHLC frames."""
    tickers = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]
    return data.synthetic_prices(tickers, n_days=1000, seed=42)


@pytest.fixture
def close_panel(synth_prices):
    """Wide date x ticker close panel from the synthetic universe."""
    return data.to_close_panel(synth_prices)
