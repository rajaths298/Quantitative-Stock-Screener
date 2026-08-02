"""Performance metrics: CAGR, vol, Sharpe, Sortino, Calmar, maxDD, hit rate, etc.

One function, one dictionary, used identically for every strategy, the ensemble, and the
benchmarks — comparability matters more than sophistication. All annualisation assumes
daily bars and 252 trading days.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough decline of an equity curve (negative number)."""
    if len(equity) == 0:
        return float("nan")
    dd = equity / equity.cummax() - 1.0
    return float(dd.min())


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Full drawdown path (for reporting/plotting)."""
    return equity / equity.cummax() - 1.0


def summary(
    returns: pd.Series,
    *,
    rf_annual: float = 0.0,
    turnover: Optional[float] = None,
    avg_holding_days: Optional[float] = None,
    extra: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """The standard performance panel for a daily-return series.

    Args:
        returns: Daily returns, net of costs.
        rf_annual: Annual risk-free rate for Sharpe/Sortino excess returns.
        turnover: Annualised two-way turnover, if the caller tracked it.
        avg_holding_days: Mean bars-per-trade, if tracked (swing-band check).
        extra: Additional key/values merged into the result (e.g. deflated Sharpe).
    """
    r = returns.dropna().astype(float)
    n = len(r)
    out: dict[str, float] = {k: float("nan") for k in (
        "cagr", "ann_vol", "sharpe", "sortino", "calmar", "max_drawdown",
        "hit_rate", "avg_win", "avg_loss", "win_loss_ratio",
        "avg_holding_days", "turnover", "n_days",
    )}
    if n < 2:
        if extra:
            out.update(extra)
        return out

    equity = (1.0 + r).cumprod()
    years = n / TRADING_DAYS
    growth = float(equity.iloc[-1])
    out["cagr"] = growth ** (1.0 / years) - 1.0 if growth > 0 else float("nan")
    std = float(r.std(ddof=1))
    out["ann_vol"] = std * math.sqrt(TRADING_DAYS)

    rf_daily = rf_annual / TRADING_DAYS
    excess = r - rf_daily
    out["sharpe"] = float(excess.mean()) / std * math.sqrt(TRADING_DAYS) if std > 0 else float("nan")
    downside = excess[excess < 0]
    dd_std = math.sqrt(float((downside**2).mean())) if len(downside) else 0.0
    out["sortino"] = float(excess.mean()) / dd_std * math.sqrt(TRADING_DAYS) if dd_std > 0 else float("nan")

    mdd = max_drawdown(equity)
    out["max_drawdown"] = mdd
    out["calmar"] = out["cagr"] / abs(mdd) if mdd < 0 and np.isfinite(out["cagr"]) else float("nan")

    active = r[r != 0.0]  # only days with exposure count toward hit rate / win-loss
    if len(active):
        wins = active[active > 0]
        losses = active[active < 0]
        out["hit_rate"] = float(len(wins)) / len(active)
        out["avg_win"] = float(wins.mean()) if len(wins) else float("nan")
        out["avg_loss"] = float(losses.mean()) if len(losses) else float("nan")
        if len(wins) and len(losses) and losses.mean() != 0:
            out["win_loss_ratio"] = abs(float(wins.mean()) / float(losses.mean()))

    out["turnover"] = float(turnover) if turnover is not None else float("nan")
    out["avg_holding_days"] = float(avg_holding_days) if avg_holding_days is not None else float("nan")
    out["n_days"] = float(n)
    if extra:
        out.update(extra)
    return out
