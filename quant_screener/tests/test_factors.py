"""Factor correctness: known values on synthetic series, NaN on short/missing input."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant_screener import factors


# ---------------------------------------------------------------------------
# Price factors
# ---------------------------------------------------------------------------
def test_momentum_matches_closed_form(geom_close):
    close, g, _ = geom_close
    # 12-1 momentum on a geometric series is (1+g)**(lookback - skip) - 1.
    expected = (1.0 + g) ** (factors.MOMENTUM_LOOKBACK - factors.MOMENTUM_SKIP) - 1.0
    assert factors.momentum_12_1(close) == pytest.approx(expected, rel=1e-9)


def test_momentum_nan_on_short_input():
    short = pd.Series(np.linspace(100, 110, 100))  # < lookback + 1
    assert math.isnan(factors.momentum_12_1(short))


def test_trend_strength_hand_computed():
    # Closes 1..250: MA200 = mean(51..250) = 150.5, last = 250 -> (250/150.5 - 1)*100.
    close = pd.Series(np.arange(1, 251, dtype=float))
    expected = (250.0 / 150.5 - 1.0) * 100.0
    assert factors.trend_strength(close) == pytest.approx(expected, rel=1e-9)


def test_trend_strength_nan_on_short_input():
    assert math.isnan(factors.trend_strength(pd.Series(np.arange(50, dtype=float))))


def test_low_volatility_matches_numpy_and_is_negated():
    rng = np.random.default_rng(0)
    close = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))))
    # The factor uses at most the last VOL_WINDOW returns; mirror that in the expectation.
    log_ret = np.log(close).diff().dropna().iloc[-factors.VOL_WINDOW:]
    expected = -(log_ret.std(ddof=1) * math.sqrt(252))
    assert factors.low_volatility(close) == pytest.approx(expected, rel=1e-9)
    assert factors.low_volatility(close) < 0  # negated: lower vol -> higher (less negative)


def test_low_volatility_nan_on_short_input():
    assert math.isnan(factors.low_volatility(pd.Series([100.0, 101.0, 102.0])))


def test_rsi_bounds_and_midpoint():
    # Strictly rising -> no losses -> RSI 100; strictly falling -> RSI 0.
    rising = pd.Series(np.arange(1, 60, dtype=float))
    falling = pd.Series(np.arange(60, 1, -1, dtype=float))
    assert factors.rsi(rising) == pytest.approx(100.0)
    assert factors.rsi(falling) == pytest.approx(0.0)
    # Equal up/down moves -> gains and losses balance -> RSI hovers near the midpoint
    # (the exact value tilts slightly toward the last move's direction).
    alt = pd.Series([100 + (i % 2) for i in range(60)], dtype=float)
    assert factors.rsi(alt) == pytest.approx(50.0, abs=3.0)


def test_rsi_nan_on_short_input():
    assert math.isnan(factors.rsi(pd.Series([1.0, 2.0, 3.0])))


def test_atr_constant_true_range(make_ohlc):
    # Flat closes at 100 with High=101, Low=99 -> true range is exactly 2 every bar.
    n = 60
    df = make_ohlc([100.0] * n, high=[101.0] * n, low=[99.0] * n)
    assert factors.atr(df) == pytest.approx(2.0, rel=1e-9)


def test_atr_nan_on_short_or_missing_columns(make_ohlc):
    assert math.isnan(factors.atr(make_ohlc([100.0] * 5)))  # too few rows
    no_high = make_ohlc([100.0] * 60).drop(columns=["High"])
    assert math.isnan(factors.atr(no_high))


# ---------------------------------------------------------------------------
# Fundamental factors
# ---------------------------------------------------------------------------
def test_earnings_yield_inverts_pe_and_guards_sign():
    assert factors.earnings_yield({"trailingPE": 20.0}) == pytest.approx(0.05)
    assert math.isnan(factors.earnings_yield({"trailingPE": -12.0}))  # negative earnings
    assert math.isnan(factors.earnings_yield({"trailingPE": 0.0}))
    assert math.isnan(factors.earnings_yield({}))  # missing key


def test_quality_factors_missing_keys_return_nan():
    assert factors.quality_roe({"returnOnEquity": 0.2}) == pytest.approx(0.2)
    assert factors.quality_margin({"profitMargins": 0.11}) == pytest.approx(0.11)
    assert math.isnan(factors.quality_roe({}))
    assert math.isnan(factors.quality_margin({"profitMargins": None}))


def test_low_leverage_is_negated_debt_to_equity():
    assert factors.low_leverage({"debtToEquity": 150.0}) == pytest.approx(-150.0)
    assert math.isnan(factors.low_leverage({}))


def test_registries_expose_expected_factors():
    assert set(factors.PRICE_FACTORS) == {"momentum_12_1", "trend_strength", "low_volatility"}
    assert set(factors.FUNDAMENTAL_FACTORS) == {
        "earnings_yield", "quality_roe", "quality_margin", "low_leverage",
    }
    # RSI/ATR are utilities, not ranking factors.
    assert "rsi" not in factors.PRICE_FACTORS
    assert "atr" not in factors.PRICE_FACTORS
