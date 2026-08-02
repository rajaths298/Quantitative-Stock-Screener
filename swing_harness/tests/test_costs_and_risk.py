"""Cost monotonicity (higher friction can never help) and risk-layer behaviour."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from swing_harness import config
from swing_harness.backtest import costs as costmod
from swing_harness.backtest import engine
from swing_harness.risk import exits as rexits
from swing_harness.risk import portfolio as rport
from swing_harness.risk import sizing as rsizing
from swing_harness.strategies import REGISTRY


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------
def test_costs_monotonically_reduce_returns(panel):
    finals = []
    for bps in (0.0, 5.0, 15.0, 40.0):
        cfg = dataclasses.replace(config.COST_CFG, commission_bps=bps, slippage_bps=0.0)
        res = engine.run_strategy(panel, REGISTRY["ma_crossover"](), cost_cfg=cfg)
        finals.append(float(res.equity.iloc[-1]))
    for cheaper, dearer in zip(finals, finals[1:]):
        assert cheaper >= dearer - 1e-12
    assert finals[0] > finals[-1]  # zero cost strictly beats 40 bps


def test_borrow_cost_charged_only_on_shorts():
    idx = pd.bdate_range("2020-01-01", periods=5)
    long_only = pd.DataFrame({"X": [0.5] * 5}, index=idx)
    short_book = pd.DataFrame({"X": [-0.5] * 5}, index=idx)
    assert costmod.borrow_costs(long_only).sum() == 0.0
    assert costmod.borrow_costs(short_book).sum() > 0.0


def test_transaction_costs_charge_turnover_including_open():
    idx = pd.bdate_range("2020-01-01", periods=3)
    w = pd.DataFrame({"X": [0.5, 0.5, 0.0]}, index=idx)
    cfg = dataclasses.replace(config.COST_CFG, commission_bps=10.0, slippage_bps=0.0)
    c = costmod.transaction_costs(w, cfg)
    assert c.iloc[0] == pytest.approx(0.5 * 10e-4)   # opening the book
    assert c.iloc[1] == pytest.approx(0.0)           # unchanged position
    assert c.iloc[2] == pytest.approx(0.5 * 10e-4)   # closing it


# ---------------------------------------------------------------------------
# Sizing
# ---------------------------------------------------------------------------
def test_vol_targeting_gives_smaller_weight_to_higher_vol(panel):
    close = pd.DataFrame({
        "CALM": 100.0 * (1.001) ** np.arange(300),
        "WILD": 100.0 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.04, 300))),
    }, index=pd.bdate_range("2020-01-01", periods=300))
    signals = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    # Widen the per-name cap: with the default 0.20 cap BOTH names clip to the cap and
    # the ordering the test is about would be hidden.
    cfg = dataclasses.replace(config.RISK_CFG, max_name_weight=10.0)
    w = rsizing.vol_target_weights(signals, close, cfg)
    last = w.iloc[-1]
    assert last["CALM"] > last["WILD"] > 0.0
    # And with the default cap, no weight may ever exceed it.
    w_capped = rsizing.vol_target_weights(signals, close)
    assert (w_capped.abs() <= config.RISK_CFG.max_name_weight + 1e-12).all().all()


def test_capped_kelly_never_exceeds_cap_and_ignores_negative_edge():
    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(1)
    close = pd.DataFrame({
        "UP": 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.01, 400))),
        "DOWN": 100.0 * np.exp(np.cumsum(rng.normal(-0.002, 0.01, 400))),
    }, index=idx)
    signals = pd.DataFrame(1.0, index=idx, columns=close.columns)
    w = rsizing.capped_kelly_weights(signals, close)
    assert (w.abs() <= config.RISK_CFG.max_name_weight + 1e-12).all().all()
    assert w["DOWN"].iloc[-1] == pytest.approx(0.0)  # negative edge -> no position


# ---------------------------------------------------------------------------
# Portfolio guards
# ---------------------------------------------------------------------------
def test_drawdown_guardrail_derisks_beyond_threshold():
    flat = pd.Series(np.ones(50))
    assert rport.drawdown_guardrail(flat) == 1.0
    crashed = pd.Series(np.concatenate([np.ones(30), [1.0 - 0.25]]))  # 25% dd > 15% rail
    g = rport.drawdown_guardrail(crashed)
    assert config.RISK_CFG.dd_derisk_floor <= g < 1.0


def test_gross_cap_scales_back_over_levered_days():
    idx = pd.bdate_range("2020-01-01", periods=2)
    w = pd.DataFrame({"A": [2.0, 0.5], "B": [-2.0, 0.5]}, index=idx)
    capped = rport.cap_gross(w)
    assert capped.abs().sum(axis=1).iloc[0] == pytest.approx(config.RISK_CFG.max_gross)
    assert capped.iloc[1].tolist() == [0.5, 0.5]  # under the cap -> untouched


def test_correlation_throttle_shrinks_duplicated_bets():
    idx = pd.bdate_range("2019-01-01", periods=200)
    rng = np.random.default_rng(2)
    common = rng.normal(0, 0.01, 200)
    rets = pd.DataFrame({
        "T1": common + rng.normal(0, 0.0005, 200),   # near-clones
        "T2": common + rng.normal(0, 0.0005, 200),
        "T3": rng.normal(0, 0.01, 200),              # independent
    }, index=idx)
    w = pd.DataFrame(0.10, index=idx, columns=rets.columns)
    out = rport.correlation_throttle(w, rets)
    assert out["T1"].iloc[-1] < 0.10          # clones shrunk
    assert out["T3"].iloc[-1] == pytest.approx(0.10)  # independent untouched


# ---------------------------------------------------------------------------
# Intra-trade exits
# ---------------------------------------------------------------------------
def test_hard_stop_fires_on_adverse_atr_move():
    pos = rexits.OpenPosition(direction=1.0, entry_price=100.0, entry_atr=2.0)
    pos.update(96.0)
    # 2.5 ATR * 2.0 = 5 points: 95.0 is the stop.
    assert rexits.check_exit(pos, close=94.9, atr=2.0, ma=None) == "hard_stop"
    assert rexits.check_exit(pos, close=95.5, atr=2.0, ma=None) is None


def test_chandelier_arms_only_after_profit():
    cfg = config.EXIT_CFG
    pos = rexits.OpenPosition(direction=1.0, entry_price=100.0, entry_atr=2.0)
    pos.update(110.0)  # in profit, peak 110
    stop = 110.0 - cfg.chandelier_atr * 2.0
    assert rexits.check_exit(pos, close=stop - 0.01, atr=2.0, ma=None) == "chandelier"
    # Never in profit: same drop from entry must NOT be a chandelier (hard stop domain).
    fresh = rexits.OpenPosition(direction=1.0, entry_price=100.0, entry_atr=2.0)
    fresh.update(99.0)
    assert rexits.check_exit(fresh, close=96.0, atr=2.0, ma=None) is None


def test_time_stop_and_trend_break():
    pos = rexits.OpenPosition(direction=1.0, entry_price=100.0, entry_atr=2.0)
    for _ in range(config.EXIT_CFG.time_stop_days):
        pos.update(100.5)
    assert rexits.check_exit(pos, close=100.5, atr=2.0, ma=None) == "time_stop"
    young = rexits.OpenPosition(direction=1.0, entry_price=100.0, entry_atr=2.0)
    young.update(100.5)
    assert rexits.check_exit(young, close=100.5, atr=2.0, ma=101.0) == "trend_break"


def test_short_side_exits_are_symmetric():
    pos = rexits.OpenPosition(direction=-1.0, entry_price=100.0, entry_atr=2.0)
    pos.update(104.0)
    assert rexits.check_exit(pos, close=105.1, atr=2.0, ma=None) == "hard_stop"
