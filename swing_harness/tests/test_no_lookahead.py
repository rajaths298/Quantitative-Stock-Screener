"""THE critical test: perturbing future bars must not change any historical signal,
weight, or net return. If any assertion here fails, the harness is leaking the future
into the past and every performance number it prints is fiction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing_harness.backtest import engine
from swing_harness.strategies import REGISTRY


def _perturb_future(panel: dict, cut: pd.Timestamp) -> dict:
    """Return a copy of the panel with every bar strictly after ``cut`` corrupted."""
    out = {}
    for t, df in panel.items():
        df2 = df.copy()
        future = df2.index > cut
        df2.loc[future, ["Open", "High", "Low", "Close"]] *= 7.7   # drastic corruption
        df2.loc[future, "Volume"] *= 13.0
        out[t] = df2
    return out


@pytest.mark.parametrize("key", sorted(REGISTRY))
def test_future_perturbation_cannot_change_past_signals(panel, key):
    """Every strategy's signal panel up to the cut must be identical after the future
    is corrupted."""
    strategy = REGISTRY[key]()
    idx = next(iter(panel.values())).index
    cut = idx[int(len(idx) * 0.7)]

    base = strategy.target_positions(panel)
    perturbed = REGISTRY[key]().target_positions(_perturb_future(panel, cut))

    past_base = base.loc[:cut]
    past_pert = perturbed.loc[:cut].reindex_like(past_base)
    pd.testing.assert_frame_equal(past_base, past_pert, check_exact=True)


def test_future_perturbation_cannot_change_past_engine_returns(panel):
    """End-to-end: the engine's daily net returns before the cut are unchanged when the
    future is corrupted — covering exits, sizing, risk layers, costs, and fills.

    Note the guardrail/vol layers only see trailing data, so nothing after ``cut`` can
    reach any return dated at or before it. (The bar *at* the cut is excluded for the
    next_open fill's overnight leg, which legitimately spans cut -> cut+1.)
    """
    strategy = REGISTRY["donchian_breakout"]()
    idx = next(iter(panel.values())).index
    cut = idx[int(len(idx) * 0.7)]

    base = engine.run_strategy(panel, strategy)
    pert = engine.run_strategy(_perturb_future(panel, cut), REGISTRY["donchian_breakout"]())

    past_base = base.returns.loc[:cut]
    past_pert = pert.returns.loc[:cut]
    pd.testing.assert_series_equal(past_base, past_pert, check_exact=True)


def test_perturbation_guard_has_teeth(panel):
    """Sanity: corrupting a *past* bar genuinely changes past signals — proving the
    equality test above is not vacuously true."""
    strategy = REGISTRY["donchian_breakout"]()
    idx = next(iter(panel.values())).index
    cut = idx[int(len(idx) * 0.7)]
    base = strategy.target_positions(panel).loc[:cut]

    tampered = {t: df.copy() for t, df in panel.items()}
    name = next(iter(tampered))
    mid = idx[int(len(idx) * 0.5)]
    # Tamper Close only (NOT the whole bar): a uniform rescale of O/H/L/C would be
    # invisible to scale-invariant signals like a Donchian breakout, making this guard
    # vacuous. Distorting the close against its own channel genuinely changes signals.
    tampered[name].loc[:mid, "Close"] *= 1.6

    changed = REGISTRY["donchian_breakout"]().target_positions(tampered).loc[:cut]
    assert not changed.reindex_like(base).equals(base)
