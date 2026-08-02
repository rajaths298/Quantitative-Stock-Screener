"""Trading-friction model: commission, slippage, and borrow cost for shorts.

Cost realism is a first-order concern for swing strategies: holding periods of days mean
dozens of round trips per year per name, so a few basis points per side compounds into
percent-per-year drags that can erase a thin edge entirely. Every cost here is charged
inside the daily return stream (never netted afterwards), and higher configured costs must
produce lower returns — the monotonicity test in the suite enforces that.
"""

from __future__ import annotations

import pandas as pd

from .. import config


def transaction_costs(
    weights: pd.DataFrame,
    cfg: config.CostCfg = config.COST_CFG,
) -> pd.Series:
    """Per-day cost (as a return drag) from commission + slippage on weight changes.

    Turnover on day *t* is ``sum |w_t - w_{t-1}|`` — the fraction of the book traded. Each
    traded unit pays ``commission_bps + slippage_bps`` (per side, since each weight change
    is one side of a trade; a full round trip pays it twice, once on entry and once on
    exit).
    """
    turnover = weights.diff().abs().sum(axis=1)
    if len(turnover):
        turnover.iloc[0] = weights.iloc[0].abs().sum()  # opening the book is a trade too
    per_unit = (cfg.commission_bps + cfg.slippage_bps) / 1e4
    return turnover * per_unit


def borrow_costs(
    weights: pd.DataFrame,
    cfg: config.CostCfg = config.COST_CFG,
) -> pd.Series:
    """Daily borrow drag on short exposure.

    Shorts pay stock-borrow fees continuously while open: ``|negative weight| *
    borrow_bps_annual / trading_days`` each day. Long-only books pay nothing here.
    """
    short_gross = weights.clip(upper=0.0).abs().sum(axis=1)
    daily_rate = cfg.borrow_bps_annual / 1e4 / cfg.trading_days
    return short_gross * daily_rate


def total_costs(
    weights: pd.DataFrame,
    cfg: config.CostCfg = config.COST_CFG,
) -> pd.Series:
    """Total per-day cost drag: transactions + borrow."""
    return transaction_costs(weights, cfg) + borrow_costs(weights, cfg)
