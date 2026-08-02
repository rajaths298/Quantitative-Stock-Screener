"""v4 tests: ensemble eligibility bar, strategy-owned trend exits, and
volatility-scaled cross-sectional momentum."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing_harness import config
from swing_harness.backtest import engine, ensemble
from swing_harness.strategies import CrossSectionalMomentum, REGISTRY


# ---------------------------------------------------------------------------
# Eligibility bar
# ---------------------------------------------------------------------------
def test_eligibility_bar_excludes_weak_streams_even_when_decorrelated():
    rng = np.random.default_rng(41)
    idx = pd.bdate_range("2019-01-01", periods=700)
    df = pd.DataFrame({
        "strong": rng.normal(0.0012, 0.010, 700),   # comfortably above the bar
        "marginal": rng.normal(0.00005, 0.010, 700),  # near-zero edge, decorrelated
        "negative": rng.normal(-0.0006, 0.010, 700),
    }, index=idx)
    members = ensemble.select_members(df)          # default cfg: bar = 0.5 Sortino
    assert "strong" in members
    assert "marginal" not in members
    assert "negative" not in members


def test_eligibility_bar_default_raised():
    assert config.ENSEMBLE_CFG.min_oos_metric >= 0.5
    assert config.VALIDATION_CFG.n_trials >= 100


# ---------------------------------------------------------------------------
# Strategy-owned trend exits
# ---------------------------------------------------------------------------
def test_ts_momentum_owns_its_trend_exit():
    assert REGISTRY["ts_momentum"].trend_exit_ma == 0
    # Everyone else keeps the engine default.
    assert all(cls.trend_exit_ma is None
               for key, cls in REGISTRY.items() if key != "ts_momentum")


def test_engine_trend_break_disabled_only_for_opted_out_strategy(panel):
    ts = engine.run_strategy(panel, REGISTRY["ts_momentum"]())
    assert "trend_break" not in ts.exit_counts   # engine no longer double-exits
    donch = engine.run_strategy(panel, REGISTRY["donchian_breakout"]())
    assert donch.exit_counts.get("trend_break", 0) > 0   # control: still active


def test_ts_momentum_churn_reduced_by_the_fix(panel):
    """The measured pathology: 50d engine exit under a 100d strategy exit. Removing
    the double-exit must lengthen holds and cut turnover on the same data."""
    fixed = engine.run_strategy(panel, REGISTRY["ts_momentum"]())
    conflicted = engine.run_strategy(
        panel, REGISTRY["ts_momentum"](),
    )
    # Reconstruct the old behaviour by forcing the engine MA back on:
    class OldTS(REGISTRY["ts_momentum"]):
        trend_exit_ma = None
    old = engine.run_strategy(panel, OldTS())
    assert fixed.avg_holding_days > old.avg_holding_days
    assert fixed.turnover_annual < old.turnover_annual


# ---------------------------------------------------------------------------
# Volatility-scaled momentum
# ---------------------------------------------------------------------------
def _xs_panel(make_ohlc):
    """Steady low-vol climber vs wild name with the same total return, plus fillers."""
    n = 300
    rng = np.random.default_rng(42)
    steady = 100.0 * (1.0015) ** np.arange(n) * (1 + rng.normal(0, 0.002, n))
    total = (1.0015) ** n
    wild_ret = rng.normal(0, 0.05, n)
    wild = 100.0 * np.exp(np.cumsum(wild_ret))
    wild *= (100.0 * total) / wild[-1]             # force the same endpoint
    fillers = {f"F{i}": make_ohlc(100.0 * (1.0 + 0.0002 * (i + 1)) ** np.arange(n) *
                                  (1 + rng.normal(0, 0.004, n)))
               for i in range(4)}
    return {"STEADY": make_ohlc(steady), "WILD": make_ohlc(wild), **fillers}


def test_vol_adjusted_ranking_prefers_steady_strength(make_ohlc):
    panel = _xs_panel(make_ohlc)
    params = {"lookback": 63, "skip": 5, "top_decile": 0.2, "vol_adjust": True}
    strat = CrossSectionalMomentum(params=params)
    out = strat.explain(panel["STEADY"], panel=panel)
    assert "vol-adjusted score" in out
    assert out["relative-strength rank"].startswith("1 of")   # steady wins on ret/vol


def test_raw_ranking_option_restores_old_behaviour(make_ohlc):
    panel = _xs_panel(make_ohlc)
    strat = CrossSectionalMomentum(
        params={"lookback": 63, "skip": 5, "vol_adjust": False})
    score = strat._score_panel(
        pd.DataFrame({t: df["Close"] for t, df in panel.items()}))
    mom = None
    close = pd.DataFrame({t: df["Close"] for t, df in panel.items()})
    mom = close.shift(5) / close.shift(68) - 1.0
    pd.testing.assert_frame_equal(score, mom)      # raw mode = plain returns


def test_vol_adjust_is_causal(panel):
    """The score panel at date t must not change when future bars are corrupted."""
    strat = CrossSectionalMomentum()
    close = pd.DataFrame({t: df["Close"] for t, df in panel.items()})
    cut = close.index[int(len(close) * 0.7)]
    base = strat._score_panel(close).loc[:cut]
    corrupted = close.copy()
    corrupted.loc[corrupted.index > cut] *= 9.9
    after = strat._score_panel(corrupted).loc[:cut]
    pd.testing.assert_frame_equal(base, after)
