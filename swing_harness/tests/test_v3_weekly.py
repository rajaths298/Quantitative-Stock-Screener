"""v3 tests: the weekly profile (hard 5-day horizon, shortened lookbacks) and the
explain() evidence methods."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing_harness import config
from swing_harness.backtest import engine
from swing_harness.strategies import (
    DonchianBreakout,
    High52Breakout,
    MACrossover,
    RSI2Reversion,
    CrossSectionalMomentum,
    TimeSeriesMomentum,
    REGISTRY,
)

WEEKLY = config.PROFILES["weekly"]


# ---------------------------------------------------------------------------
# Weekly profile
# ---------------------------------------------------------------------------
def test_weekly_profile_has_hard_five_day_horizon():
    assert WEEKLY.exit.time_stop_days == 5
    assert WEEKLY.exit.chandelier_atr == 3.0
    assert WEEKLY.exit.profit_target_atr == 4.0          # quick-profit banking is ON
    assert WEEKLY.exit.hard_stop_atr == config.ExitCfg().hard_stop_atr
    assert WEEKLY.risk.portfolio_target_vol == config.PROFILES["aggressive"].risk.portfolio_target_vol


def test_weekly_overrides_reach_the_strategies():
    d = DonchianBreakout(params=WEEKLY.strategy_overrides["donchian_breakout"])
    assert d.params["channel"] == 10 and d.params["exit_channel"] == 5
    x = CrossSectionalMomentum(params=WEEKLY.strategy_overrides["xs_momentum"])
    assert x.params["lookback"] == 21 and x.params["top_decile"] == 0.10
    m = MACrossover(params=WEEKLY.strategy_overrides["ma_crossover"])
    assert m.params["fast"] == 10 and m.params["slow"] == 30


def test_weekly_engine_holds_within_the_horizon(panel):
    """Under the weekly profile every engine-exited strategy's average hold must sit
    within the 5-day horizon (small tolerance for the exit-evaluation lag)."""
    for key in ("donchian_breakout", "ma_crossover", "ts_momentum", "high52_breakout"):
        strategy = REGISTRY[key](params=WEEKLY.strategy_overrides.get(key))
        res = engine.run_strategy(panel, strategy,
                                  risk_cfg=WEEKLY.risk, exit_cfg=WEEKLY.exit)
        if res.n_trades == 0:
            continue
        assert res.avg_holding_days <= 6.0, (
            f"{key}: avg hold {res.avg_holding_days:.1f}d exceeds the weekly horizon")


def test_weekly_turnover_exceeds_aggressive(panel):
    """Short holds must show up as higher turnover — the cost-drag reality the README
    warns about. Verified so the caveat is a measurement, not a guess."""
    def turnover(profile):
        res = engine.run_strategy(
            panel, REGISTRY["donchian_breakout"](
                params=profile.strategy_overrides.get("donchian_breakout")),
            risk_cfg=profile.risk, exit_cfg=profile.exit)
        return res.turnover_annual
    assert turnover(WEEKLY) > turnover(config.PROFILES["aggressive"])


def test_n_trials_raised_for_v3():
    assert config.VALIDATION_CFG.n_trials >= 80


# ---------------------------------------------------------------------------
# explain() evidence
# ---------------------------------------------------------------------------
def test_donchian_explain_reports_fired_conditions(make_ohlc):
    n = 300
    close = np.full(n, 100.0) + np.sin(np.arange(n)) * 0.5
    close[250:] = np.linspace(101.0, 130.0, 50)
    # Spike volume only near the end: a long constant stretch would make the rolling
    # z-score's std zero (z undefined), which explain() correctly omits.
    volume = np.full(n, 1e6); volume[290:] = 5e6
    out = DonchianBreakout().explain(make_ohlc(close, volume=volume))
    assert "close vs prior 20d high" in out
    assert "ADX trend strength" in out and "volume z-score" in out
    assert "(min" in out["ADX trend strength"]


def test_ts_momentum_explain_shows_momentum_and_ma(make_ohlc):
    df = make_ohlc(100.0 * (1.0015) ** np.arange(400))
    out = TimeSeriesMomentum().explain(df)
    assert any("momentum" in k for k in out)
    assert any("MA" in k for k in out)
    mom_val = next(v for k, v in out.items() if "momentum" in k)
    assert "+" in mom_val                       # rising series -> positive momentum


def test_high52_explain_shows_proximity(make_ohlc):
    close = np.concatenate([np.linspace(100, 120, 260), np.linspace(119, 124, 60)])
    out = High52Breakout().explain(make_ohlc(close))
    assert "% of prior 52-week high" in out
    assert "entry >= 98%" in out["% of prior 52-week high"]


def test_rsi2_explain_reports_oversold_reading(make_ohlc, trend_series):
    out = RSI2Reversion().explain(make_ohlc(trend_series))
    assert any("RSI(2)" in k for k in out)
    assert any("200d MA" in k for k in out)


def test_xs_momentum_explain_ranks_within_panel(make_ohlc):
    drifts = np.linspace(-0.002, 0.003, 6)
    panel = {f"S{i}": make_ohlc(100.0 * (1.0 + d) ** np.arange(200)) for i, d in enumerate(drifts)}
    strat = CrossSectionalMomentum(params={"lookback": 21, "skip": 5})
    out = strat.explain(panel["S5"], panel=panel)
    assert out["relative-strength rank"].startswith("1 of 6")   # strongest drift ranks #1


def test_explain_is_safe_on_short_input(make_ohlc):
    tiny = make_ohlc(np.linspace(100, 101, 8))
    for key, cls in REGISTRY.items():
        out = cls().explain(tiny)              # must not raise; may be empty
        assert isinstance(out, dict)
