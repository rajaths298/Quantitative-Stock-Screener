"""Indicator correctness on known inputs, and the swing-horizon constraint end-to-end."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing_harness.backtest import engine
from swing_harness.signals import technicals as ta
from swing_harness.strategies import REGISTRY


def test_rsi_limits_and_shortness():
    up = pd.Series(np.arange(1.0, 60.0))
    down = pd.Series(np.arange(60.0, 1.0, -1.0))
    assert float(ta.rsi(up, 14).iloc[-1]) == pytest.approx(100.0)
    assert float(ta.rsi(down, 14).iloc[-1]) == pytest.approx(0.0)
    assert ta.rsi(pd.Series([1.0, 2.0]), 14).isna().all()


def test_atr_constant_range(make_ohlc):
    n = 80
    df = make_ohlc(np.full(n, 100.0), high=np.full(n, 101.0), low=np.full(n, 99.0))
    assert float(ta.atr(df, 14).iloc[-1]) == pytest.approx(2.0, rel=1e-6)


def test_donchian_uses_prior_bars_only(make_ohlc):
    close = np.concatenate([np.full(30, 100.0), [150.0]])  # today spikes to a new high
    df = make_ohlc(close)
    ch = ta.donchian(df, 20)
    # Today's channel top must come from the PRIOR 20 bars (=100.5 high), not today's 150:
    assert float(ch["upper"].iloc[-1]) == pytest.approx(100.0 * 1.005)
    assert close[-1] > ch["upper"].iloc[-1]  # so today registers as a breakout


def test_bollinger_zscore_flags_n_sigma_break():
    rng = np.random.default_rng(5)
    base = 100.0 + rng.normal(0, 0.5, 100)
    base[-1] = base[:-1].mean() - 6.0        # violent break below
    z = ta.bollinger(pd.Series(base), 20, 2.0)["zscore"]
    assert float(z.iloc[-1]) < -2.0


def test_obv_signs_volume_by_direction():
    close = pd.Series([100.0, 101.0, 100.0, 102.0])
    vol = pd.Series([10.0, 10.0, 10.0, 10.0])
    assert float(ta.obv(close, vol).iloc[-1]) == pytest.approx(10.0)  # +10 -10 +10


def test_adx_higher_in_trend_than_chop(make_ohlc):
    n = 200
    trend = make_ohlc(100.0 * (1.004) ** np.arange(n))
    rng = np.random.default_rng(6)
    chop = make_ohlc(100.0 + np.cumsum(rng.normal(0, 0.2, n)) * 0.0 + rng.normal(0, 1.0, n))
    adx_trend = float(ta.adx(trend, 14).iloc[-1])
    adx_chop = float(ta.adx(chop, 14).iloc[-1])
    assert adx_trend > adx_chop


def test_average_holding_period_stays_in_swing_band(panel):
    """The harness targets ~2 days to ~4 weeks. Every strategy's average holding period
    must land inside [1, 21] trading days on the synthetic panel."""
    for key, cls in REGISTRY.items():
        res = engine.run_strategy(panel, cls())
        if res.n_trades == 0:
            continue
        assert 1.0 <= res.avg_holding_days <= 21.0, (
            f"{key}: avg hold {res.avg_holding_days:.1f}d outside the swing band"
        )
