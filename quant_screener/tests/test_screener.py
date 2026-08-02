"""Screener tests: winsorised z-scoring, weight renormalisation, and ranking."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant_screener import screener


def test_winsorized_zscore_clips_and_preserves_nan():
    # Twenty tightly-clustered inliers and one extreme outlier: the outlier's raw
    # z-score exceeds 3, so it must be winsorised down to the +3 ceiling.
    s = pd.Series([0.0] * 20 + [1000.0] + [np.nan])
    z = screener.winsorized_zscore(s, sigma=3.0)
    assert z.max() <= 3.0 + 1e-12 and z.min() >= -3.0 - 1e-12
    assert math.isnan(z.iloc[-1])              # NaN stays NaN
    assert z.iloc[20] == pytest.approx(3.0)    # outlier clipped to the ceiling


def test_winsorized_zscore_zero_dispersion_is_neutral():
    z = screener.winsorized_zscore(pd.Series({"a": 5.0, "b": 5.0, "c": 5.0}))
    assert (z == 0.0).all()


def test_composite_renormalises_over_available_factors():
    # Name B is missing factor f2; its composite must use f1 alone, not be penalised.
    zframe = pd.DataFrame(
        {"f1": {"A": 2.0, "B": 2.0, "C": np.nan}, "f2": {"A": 2.0, "B": np.nan, "C": np.nan}}
    )
    comp = screener.composite_score(zframe, {"f1": 0.5, "f2": 0.5})
    assert comp["A"] == pytest.approx(2.0)
    assert comp["B"] == pytest.approx(2.0)     # renormalised, not 1.0
    assert math.isnan(comp["C"])               # no factors available -> NaN


def test_rank_frame_puts_clearly_superior_name_first():
    factor_frame = pd.DataFrame(
        {
            "momentum_12_1": {"GOOD": 0.40, "MID": 0.10, "BAD": -0.20},
            "trend_strength": {"GOOD": 15.0, "MID": 2.0, "BAD": -8.0},
            "low_volatility": {"GOOD": -0.10, "MID": -0.25, "BAD": -0.50},
            "rsi": {"GOOD": 55.0, "MID": 50.0, "BAD": 45.0},
        }
    )
    weights = {"momentum_12_1": 0.4, "trend_strength": 0.3, "low_volatility": 0.3}
    ranked = screener.rank_frame(factor_frame, weights=weights)
    assert ranked.index[0] == "GOOD"
    assert ranked.loc["GOOD", "rank_pct"] == pytest.approx(1.0)
    assert bool(ranked.loc["GOOD", "buy_candidate"]) is True


def test_rank_frame_flags_overbought_names_not_buyable():
    factor_frame = pd.DataFrame(
        {
            "momentum_12_1": {"HOT": 0.50, "CALM": 0.10},
            "trend_strength": {"HOT": 20.0, "CALM": 3.0},
            "low_volatility": {"HOT": -0.30, "CALM": -0.20},
            "rsi": {"HOT": 95.0, "CALM": 55.0},   # HOT is overbought
        }
    )
    weights = {"momentum_12_1": 0.4, "trend_strength": 0.3, "low_volatility": 0.3}
    ranked = screener.rank_frame(factor_frame, weights=weights)
    assert bool(ranked.loc["HOT", "buy_candidate"]) is False   # excluded by RSI ceiling
    assert bool(ranked.loc["CALM", "buy_candidate"]) is True
