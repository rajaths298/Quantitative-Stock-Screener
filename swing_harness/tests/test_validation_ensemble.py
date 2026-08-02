"""Validation machinery: deflation, purged CV, bootstrap, walk-forward windows — and the
ensemble's decorrelation filter (a duplicated strategy must be excluded)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing_harness import config
from swing_harness.backtest import ensemble, metrics, validation


# ---------------------------------------------------------------------------
# Deflated Sharpe
# ---------------------------------------------------------------------------
def _sample_returns(seed: int = 3, n: int = 750, mu: float = 0.0008) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mu, 0.01, n),
                     index=pd.bdate_range("2020-01-01", periods=n))


def test_deflated_sharpe_below_raw_psr_when_trials_exceed_one():
    r = _sample_returns()
    raw_psr = validation.probabilistic_sharpe_ratio(r, 0.0)   # no deflation
    dsr = validation.deflated_sharpe_ratio(r, n_trials=30)
    assert np.isfinite(raw_psr) and np.isfinite(dsr)
    assert dsr < raw_psr


def test_deflated_sharpe_decreases_with_trial_count():
    r = _sample_returns()
    d5 = validation.deflated_sharpe_ratio(r, n_trials=5, sr_variance=0.005)
    d100 = validation.deflated_sharpe_ratio(r, n_trials=100, sr_variance=0.005)
    assert 0.0 <= d100 < d5 <= 1.0


def test_expected_max_sharpe_grows_with_trials():
    assert validation.expected_max_sharpe(200, 0.01) > validation.expected_max_sharpe(5, 0.01)


# ---------------------------------------------------------------------------
# Purged K-fold
# ---------------------------------------------------------------------------
def test_purged_kfold_purges_and_embargoes():
    n, horizon, embargo_pct = 120, 7, 0.1
    embargo = int(n * embargo_pct)
    kf = validation.PurgedKFold(n_splits=4, embargo_pct=embargo_pct)
    folds = list(kf.split(n, horizon=horizon))
    assert len(folds) == 4
    for train, test in folds:
        train_s = set(train.tolist())
        t0, t1 = int(test.min()), int(test.max())
        assert train_s.isdisjoint(range(t0, t1 + 1))
        assert train_s.isdisjoint(range(max(0, t0 - horizon), t0))          # purge
        assert train_s.isdisjoint(range(t1 + 1, min(n, t1 + 1 + embargo)))  # embargo


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
def test_block_bootstrap_distribution_brackets_the_sample():
    r = _sample_returns(seed=9)
    dist = validation.block_bootstrap(r, n_boot=300, seed=1)
    assert len(dist) == 300
    point = metrics.summary(r)["cagr"]
    lo, hi = validation.bootstrap_ci(dist["cagr"], level=0.98)
    assert lo <= point <= hi
    assert (dist["max_drawdown"] <= 0).all()


# ---------------------------------------------------------------------------
# Walk-forward windows
# ---------------------------------------------------------------------------
def test_walk_forward_windows_tile_without_overlap():
    idx = pd.bdate_range("2015-01-01", periods=1600)
    cfg = config.VALIDATION_CFG
    windows = validation.walk_forward_windows(idx, cfg)
    assert windows, "expected at least one window"
    seen = set()
    for train, test in windows:
        assert len(train) == cfg.train_days and len(test) == cfg.test_days
        assert train[-1] < test[0]                     # test strictly after train
        assert seen.isdisjoint(set(test))              # test segments never overlap
        seen.update(set(test))


# ---------------------------------------------------------------------------
# Regime split
# ---------------------------------------------------------------------------
def test_regime_masks_are_causal_partitions():
    close = pd.Series(
        100.0 * np.exp(np.cumsum(np.random.default_rng(4).normal(0.0003, 0.012, 800))),
        index=pd.bdate_range("2019-01-01", periods=800),
    )
    masks = validation.regime_masks(close)
    assert ((masks["up_trend"] ^ masks["down_trend"])).all()   # exact partition
    assert ((masks["high_vol"] ^ masks["low_vol"])).all()


# ---------------------------------------------------------------------------
# Ensemble construction
# ---------------------------------------------------------------------------
def _strategy_streams(n: int = 900) -> pd.DataFrame:
    """Three independent edges + one deliberate near-clone of the best one.

    Drifts are strong enough that every stream clears the v4 eligibility bar
    (min Sortino 0.5) by construction — this fixture tests the CORRELATION filter,
    so eligibility must not be the binding constraint. (Seed 7 with a 0.0010 drift
    famously sampled a near-zero-edge alpha and made that mistake visible.)
    """
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2018-01-01", periods=n)
    alpha = pd.Series(rng.normal(0.0030, 0.010, n), index=idx)
    beta = pd.Series(rng.normal(0.0022, 0.010, n), index=idx)
    gamma = pd.Series(rng.normal(0.0018, 0.010, n), index=idx)
    clone = alpha + rng.normal(0.0, 0.0005, n)  # corr ~0.998 with alpha
    return pd.DataFrame({"alpha": alpha, "beta": beta, "gamma": gamma, "clone": clone})


def test_correlation_filter_excludes_duplicated_strategy():
    df = _strategy_streams()
    members = ensemble.select_members(df)
    assert "alpha" in members or "clone" in members
    assert not ("alpha" in members and "clone" in members)  # never both
    assert "beta" in members and "gamma" in members         # independents survive


def test_inverse_vol_weights_sum_to_one_and_favor_low_vol():
    idx = pd.bdate_range("2020-01-01", periods=500)
    rng = np.random.default_rng(11)
    df = pd.DataFrame({
        "calm": rng.normal(0.0005, 0.005, 500),
        "wild": rng.normal(0.0005, 0.020, 500),
    }, index=idx)
    # Request the inverse-vol scheme explicitly (v2 default is score_over_vol, and the
    # default member cap makes a 2-member book fall back to equal weights).
    cfg = config.EnsembleCfg(weighting="inverse_vol", max_member_weight=1.0)
    w = ensemble.member_weights(df, ["calm", "wild"], cfg)
    assert w.sum() == pytest.approx(1.0)
    assert w["calm"] > w["wild"]


def test_walk_forward_ensemble_only_uses_test_windows_oos():
    df = _strategy_streams()
    res = ensemble.walk_forward_ensemble(df)
    cfg = config.VALIDATION_CFG
    # OOS stream must start exactly one full train window into the sample.
    assert res.oos_returns.index[0] == df.index[cfg.train_days]
    assert len(res.final_members) >= 1
    assert res.final_weights.sum() == pytest.approx(1.0)
