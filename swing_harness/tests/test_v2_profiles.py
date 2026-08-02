"""v2 tests: risk profiles, the regime gate, the ensemble weighting fix,
ensemble-level vol targeting, and the 52-week-high strategy."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from swing_harness import config
from swing_harness.backtest import engine, ensemble
from swing_harness.strategies import High52Breakout, REGISTRY
from swing_harness.strategies.momentum import TimeSeriesMomentum
from swing_harness.strategies.pairs import PairsTrading


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------
def test_profiles_exist_with_ordered_vol_targets():
    assert set(config.PROFILES) == {"moderate", "aggressive", "max", "weekly"}
    assert config.DEFAULT_PROFILE in config.PROFILES
    m, a, x = (config.PROFILES[k].risk.portfolio_target_vol
               for k in ("moderate", "aggressive", "max"))
    assert m < a < x


def test_moderate_profile_preserves_original_baseline():
    """The moderate profile must be the untouched original configuration, so all
    pre-v2 results remain reproducible."""
    p = config.PROFILES["moderate"]
    assert p.risk == config.RiskCfg()
    assert p.exit == config.ExitCfg()
    assert p.strategy_overrides == {}


def test_aggressive_profile_lets_winners_run_but_keeps_hard_stop():
    p = config.PROFILES["aggressive"]
    assert p.exit.profit_target_atr == 0.0                      # no profit cap
    assert p.exit.chandelier_atr > config.ExitCfg().chandelier_atr
    assert p.exit.hard_stop_atr == config.ExitCfg().hard_stop_atr  # unchanged


def test_higher_profile_produces_higher_realized_vol(panel):
    """End-to-end: the same strategy on the same data must realise more volatility
    under the aggressive profile than the moderate one."""
    def realized(profile_key: str) -> float:
        p = config.PROFILES[profile_key]
        res = engine.run_strategy(panel, REGISTRY["ma_crossover"](),
                                  risk_cfg=p.risk, exit_cfg=p.exit)
        return float(res.returns.std(ddof=1)) * math.sqrt(252.0)

    assert realized("aggressive") > realized("moderate") * 1.2


# ---------------------------------------------------------------------------
# Regime gate
# ---------------------------------------------------------------------------
def _bench_up_then_down(index: pd.DatetimeIndex) -> pd.Series:
    """A benchmark that trends up for the first ~70% of the sample, then collapses
    far below its 200d MA for the remainder."""
    n = len(index)
    split = int(n * 0.7)
    up = 100.0 * (1.0006) ** np.arange(split)
    down = up[-1] * (0.997) ** np.arange(1, n - split + 1)
    return pd.Series(np.concatenate([up, down]), index=index)


def test_regime_gate_scales_exposure_in_downtrend(panel):
    idx = next(iter(panel.values())).index
    bench = _bench_up_then_down(idx)
    down_exposure = config.RISK_CFG.regime_down_exposure

    gate = engine.regime_exposure(bench, idx, down_exposure)
    late = gate.iloc[-60:]                       # deep in the collapse
    assert (late == down_exposure).all()
    early = gate.iloc[220:int(len(idx) * 0.65)]  # established uptrend, past MA warm-up
    assert (early == 1.0).all()


def test_regime_gate_is_causal(panel):
    """Corrupting FUTURE benchmark bars must not change past gated returns."""
    idx = next(iter(panel.values())).index
    bench = _bench_up_then_down(idx)
    cut = idx[int(len(idx) * 0.6)]

    base = engine.run_strategy(panel, REGISTRY["ts_momentum"](),
                               benchmark_close=bench)
    corrupted = bench.copy()
    corrupted.loc[corrupted.index > cut] *= 0.01   # fake a catastrophic future crash
    pert = engine.run_strategy(panel, REGISTRY["ts_momentum"](),
                               benchmark_close=corrupted)
    pd.testing.assert_series_equal(base.returns.loc[:cut], pert.returns.loc[:cut],
                                   check_exact=True)


def test_regime_gate_changes_gated_but_not_ungated_strategies(panel):
    idx = next(iter(panel.values())).index
    bench = _bench_up_then_down(idx)

    gated_plain = engine.run_strategy(panel, REGISTRY["ma_crossover"]())
    gated_gated = engine.run_strategy(panel, REGISTRY["ma_crossover"](),
                                      benchmark_close=bench)
    assert not gated_gated.returns.equals(gated_plain.returns)

    pairs_plain = engine.run_strategy(panel, PairsTrading())
    pairs_gated = engine.run_strategy(panel, PairsTrading(), benchmark_close=bench)
    pd.testing.assert_series_equal(pairs_plain.returns, pairs_gated.returns,
                                   check_exact=True)


def test_strategy_gating_flags():
    gated = {k for k, cls in REGISTRY.items() if cls.regime_gated}
    assert gated == {"ts_momentum", "xs_momentum", "ma_crossover",
                     "donchian_breakout", "high52_breakout"}


# ---------------------------------------------------------------------------
# Ensemble weighting fix
# ---------------------------------------------------------------------------
def _streams() -> pd.DataFrame:
    """A quiet negative-edge stream plus two honest edges — the measured failure mode."""
    rng = np.random.default_rng(21)
    idx = pd.bdate_range("2018-01-01", periods=800)
    return pd.DataFrame({
        "quiet_loser": rng.normal(-0.0001, 0.0015, 800),   # tiny vol, negative edge
        "good_a": rng.normal(0.0009, 0.010, 800),
        "good_b": rng.normal(0.0007, 0.011, 800),
    }, index=idx)


def test_score_over_vol_does_not_reward_quiet_negative_edge():
    df = _streams()
    members = ["quiet_loser", "good_a", "good_b"]
    w = ensemble.member_weights(df, members)   # default: score_over_vol
    assert w["quiet_loser"] == pytest.approx(0.0, abs=1e-9)
    assert w.sum() == pytest.approx(1.0)
    # The old scheme is exactly the measured failure: inverse-vol crowns the loser.
    old = ensemble.member_weights(
        df, members, config.EnsembleCfg(weighting="inverse_vol", max_member_weight=1.0))
    assert old.idxmax() == "quiet_loser"


def test_member_cap_enforced_and_redistributed():
    # Feasible case: four positive streams, one dominant -> cap binds, the rest
    # absorb the excess, everything stays <= cap and sums to 1.
    rng = np.random.default_rng(31)
    idx = pd.bdate_range("2018-01-01", periods=800)
    df = pd.DataFrame({
        "dominant": rng.normal(0.0020, 0.004, 800),   # huge score/vol ratio
        "s2": rng.normal(0.0006, 0.010, 800),
        "s3": rng.normal(0.0005, 0.010, 800),
        "s4": rng.normal(0.0004, 0.010, 800),
    }, index=idx)
    w = ensemble.member_weights(df, list(df.columns),
                                config.EnsembleCfg(weighting="score_over_vol",
                                                   max_member_weight=0.40))
    assert w["dominant"] == pytest.approx(0.40, abs=1e-9)
    assert (w <= 0.40 + 1e-9).all()
    assert w.sum() == pytest.approx(1.0)


def test_member_cap_infeasible_falls_back_to_equal_weights():
    # Two live members with cap 0.40: sum-to-1 under the cap is impossible, so the
    # documented fallback is equal weights among the live members.
    df = _streams()
    w = ensemble.member_weights(df, ["quiet_loser", "good_a", "good_b"],
                                config.EnsembleCfg(weighting="score_over_vol",
                                                   max_member_weight=0.40))
    assert w["quiet_loser"] == pytest.approx(0.0)
    assert w["good_a"] == pytest.approx(0.5)
    assert w["good_b"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Ensemble-level vol targeting
# ---------------------------------------------------------------------------
def test_ensemble_vol_targeting_hits_target_within_tolerance():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2017-01-01", periods=1500)
    df = pd.DataFrame({
        "s1": rng.normal(0.0006, 0.006, 1500),
        "s2": rng.normal(0.0005, 0.007, 1500),
        "s3": rng.normal(0.0004, 0.005, 1500),
    }, index=idx)
    target = 0.20
    res = ensemble.walk_forward_ensemble(df, target_vol=target, scale_cap=5.0)
    realized = float(res.oos_returns.std(ddof=1)) * math.sqrt(252.0)
    assert abs(realized - target) / target < 0.25     # within 25% of budget
    unscaled = ensemble.walk_forward_ensemble(df)
    assert realized > float(unscaled.oos_returns.std(ddof=1)) * math.sqrt(252.0)


def test_vol_target_scale_respects_cap():
    rng = np.random.default_rng(6)
    idx = pd.bdate_range("2017-01-01", periods=1500)
    df = pd.DataFrame({"s1": rng.normal(0.0005, 0.002, 1500),
                       "s2": rng.normal(0.0004, 0.002, 1500)}, index=idx)
    res = ensemble.walk_forward_ensemble(df, target_vol=0.50, scale_cap=1.5)
    scales = [w["scale"] for w in res.windows if w["members"]]
    assert scales and all(s <= 1.5 + 1e-9 for s in scales)


# ---------------------------------------------------------------------------
# 52-week-high strategy
# ---------------------------------------------------------------------------
def test_high52_fires_on_confirmed_push_to_new_high(make_ohlc):
    n = 320
    close = np.concatenate([
        np.linspace(100.0, 120.0, 260),          # long climb to a high
        np.full(30, 112.0),                      # pull back / base
        np.linspace(113.0, 124.0, 30),           # confirmed push through the old high
    ])
    volume = np.full(n, 1e6)
    volume[290:] = 5e6
    sig = High52Breakout().generate_signals(make_ohlc(close, volume=volume))
    assert sig["target"].iloc[295:].max() == 1.0


def test_high52_silent_without_volume_confirmation(make_ohlc):
    n = 320
    close = np.concatenate([
        np.linspace(100.0, 120.0, 260),
        np.full(30, 112.0),
        np.linspace(113.0, 124.0, 30),
    ])
    sig = High52Breakout().generate_signals(make_ohlc(close))  # flat volume
    assert sig["target"].max() == 0.0


def test_high52_nan_safe_on_short_input(make_ohlc):
    sig = High52Breakout().generate_signals(make_ohlc(np.linspace(100, 110, 60)))
    assert sig["target"].max() == 0.0            # < lookback -> never fires, never raises
