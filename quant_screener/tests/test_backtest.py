"""Backtester tests — including the two non-negotiable correctness properties:
no look-ahead, and costs that monotonically reduce returns."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from quant_screener import backtest, config


BT_WEIGHTS = {k: config.FACTOR_WEIGHTS[k] for k in config.BACKTEST_FACTORS}


# ---------------------------------------------------------------------------
# THE critical property: no look-ahead
# ---------------------------------------------------------------------------
def test_no_look_ahead_future_data_cannot_change_past_rankings(close_panel):
    """Mutating data strictly *after* an as-of date must not change the ranking at or
    before it. If this fails, the backtester is leaking future information."""
    positions = [700, 800, 900]
    as_ofs = [close_panel.index[p] for p in positions]
    baseline = {p: backtest.rank_at(a, close_panel, BT_WEIGHTS)
                for p, a in zip(positions, as_ofs)}

    # Drastically corrupt every bar strictly after the last as-of date.
    corrupted = close_panel.copy()
    future = corrupted.index > close_panel.index[900]
    corrupted.loc[future] = corrupted.loc[future] * 100.0

    for p, a in zip(positions, as_ofs):
        after = backtest.rank_at(a, corrupted, BT_WEIGHTS)
        pd.testing.assert_series_equal(baseline[p], after)


def test_no_look_ahead_test_has_teeth(close_panel):
    """Sanity check the guard above is not vacuous: changing a *recent past* bar
    (inside the factor windows) genuinely moves the as-of ranking."""
    as_of = close_panel.index[900]
    baseline = backtest.rank_at(as_of, close_panel, BT_WEIGHTS)
    perturbed = close_panel.copy()
    perturbed.iloc[895] = perturbed.iloc[895] * 1.5   # a bar the factors actually see
    changed = backtest.rank_at(as_of, perturbed, BT_WEIGHTS)
    assert not changed.equals(baseline)


# ---------------------------------------------------------------------------
# Costs reduce returns monotonically
# ---------------------------------------------------------------------------
def test_costs_monotonically_reduce_returns(synth_prices):
    finals = []
    for bps in (0.0, 5.0, 10.0, 20.0):
        cfg = dataclasses.replace(config.BACKTEST_CFG, cost_bps=bps, slippage_bps=0.0)
        wf = backtest.walk_forward(synth_prices, cfg=cfg, weights=BT_WEIGHTS)
        finals.append(float(wf.equity.iloc[-1]))
    for higher, lower in zip(finals, finals[1:]):
        assert higher >= lower - 1e-12          # non-increasing in cost
    assert finals[0] > finals[-1]               # zero cost strictly beats 20 bps


# ---------------------------------------------------------------------------
# Purged & embargoed CV
# ---------------------------------------------------------------------------
def test_purged_kfold_purges_and_embargoes():
    n, horizon, embargo_pct = 100, 5, 0.1
    embargo = int(n * embargo_pct)
    kf = backtest.PurgedKFold(n_splits=5, embargo_pct=embargo_pct)
    folds = list(kf.split(n, horizon=horizon))
    assert len(folds) == 5
    for train, test in folds:
        train_s, test_s = set(train.tolist()), set(test.tolist())
        assert train_s.isdisjoint(test_s)
        t0, t1 = int(test.min()), int(test.max())
        # Purge band immediately before the test window.
        assert train_s.isdisjoint(range(max(0, t0 - horizon), t0))
        # Embargo band immediately after the test window.
        assert train_s.isdisjoint(range(t1 + 1, min(n, t1 + 1 + embargo)))


# ---------------------------------------------------------------------------
# Deflated / probabilistic Sharpe
# ---------------------------------------------------------------------------
def test_deflated_sharpe_falls_as_more_trials_are_tried():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0008, 0.01, 500))
    d_few = backtest.deflated_sharpe_ratio(r, n_trials=2, sr_variance=0.01)
    d_many = backtest.deflated_sharpe_ratio(r, n_trials=100, sr_variance=0.01)
    assert 0.0 <= d_many <= d_few <= 1.0        # more trials -> harder null -> lower DSR


def test_probabilistic_sharpe_is_a_probability():
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0.001, 0.01, 400))
    psr = backtest.probabilistic_sharpe_ratio(r, sr_benchmark=0.0)
    assert 0.0 <= psr <= 1.0


def test_expected_max_sharpe_grows_with_trials():
    assert backtest.expected_max_sharpe(100, 0.01) > backtest.expected_max_sharpe(5, 0.01)


# ---------------------------------------------------------------------------
# Scheduling and end-to-end wiring
# ---------------------------------------------------------------------------
def test_rebalance_dates_are_month_ends():
    idx = pd.bdate_range("2020-01-01", "2020-06-30")
    dates = [pd.Timestamp(d) for d in backtest.rebalance_dates(idx, "M")]
    assert len(dates) == 6
    assert all(d in idx for d in dates)
    assert dates[0] == pd.Timestamp("2020-01-31")   # last business day of January


def test_walk_forward_produces_a_result(synth_prices):
    wf = backtest.walk_forward(synth_prices, weights=BT_WEIGHTS)
    assert wf.n_rebalances > 0
    assert len(wf.returns) == len(wf.equity) > 0
    assert np.isfinite(wf.equity.iloc[-1])
    assert wf.turnover_annual >= 0.0


def test_run_backtest_reports_benchmarks_and_stats(synth_prices):
    from quant_screener import data
    bench = data.get_prices([config.BENCHMARK], "10y", offline=True)
    result = backtest.run_backtest(synth_prices, bench)
    assert "strategy" in result["stats"] and "equal_weight" in result["stats"]
    assert config.BENCHMARK in result["stats"]
    for key in ("cagr", "sharpe", "max_drawdown", "deflated_sharpe"):
        assert key in result["stats"]["strategy"]
