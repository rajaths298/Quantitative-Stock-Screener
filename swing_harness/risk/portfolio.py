"""Portfolio-level risk: vol targeting, correlation-aware limits, drawdown guardrail.

Position sizing controls each bet; this module controls the *book*:

1. **Portfolio vol targeting** — scale all weights so trailing portfolio vol matches the
   annualised target (10-12% = "moderate risk"). Scaling is capped so a quiet stretch
   cannot silently lever the book up.
2. **Correlation-aware limits** — when several held names are highly correlated they are
   one bet wearing different tickers; their combined weight is throttled so the book
   cannot stack the same risk repeatedly.
3. **Drawdown guardrail** — when rolling drawdown breaches the threshold, gross exposure is
   cut progressively (down to a floor) until the curve recovers. This is the mechanical
   "live to fight another day" rule.

Every estimator uses trailing data only; the guardrail reacts to *realised* drawdown, so
the whole layer is causal and backtestable without look-ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def portfolio_vol_scale(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: config.RiskCfg = config.RISK_CFG,
) -> pd.Series:
    """Per-day multiplier bringing trailing portfolio vol to the target.

    Uses the realised vol of the *implied* portfolio return (yesterday's weights times
    today's asset returns) over ``vol_lookback`` days. Scale is capped at
    ``cfg.vol_scale_cap`` so low measured vol cannot lever the book without bound —
    higher-vol profiles carry more headroom by design.
    """
    port_ret = (weights.shift(1) * returns).sum(axis=1)
    trailing = port_ret.rolling(cfg.vol_lookback, min_periods=cfg.vol_lookback).std(ddof=1)
    trailing_ann = trailing * np.sqrt(252.0)
    scale = (cfg.portfolio_target_vol / trailing_ann).clip(upper=cfg.vol_scale_cap)
    return scale.fillna(1.0)


def correlation_throttle(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: config.RiskCfg = config.RISK_CFG,
) -> pd.DataFrame:
    """Shrink clusters of highly-correlated same-direction positions.

    At each rebalance-relevant day, names whose pairwise trailing correlation exceeds
    ``max_pair_corr`` (and share direction) form a cluster; the cluster's weights are
    scaled by ``1/sqrt(cluster size)``. Under equal correlation that roughly equalises the
    cluster's risk contribution with a single independent bet, instead of stacking it.

    Computed on a monthly grid (correlation matrices are expensive and slow-moving), then
    forward-filled — still causal, since each grid point uses trailing data only.
    """
    corr_dates = weights.index[cfg.corr_lookback :: 21]
    factor = pd.DataFrame(1.0, index=weights.index, columns=weights.columns)
    for d in corr_dates:
        loc = returns.index.get_loc(d)
        window = returns.iloc[max(0, loc - cfg.corr_lookback) : loc]
        if len(window) < cfg.corr_lookback // 2:
            continue
        corr = window.corr()
        w_row = weights.loc[d]
        held = [c for c in weights.columns if w_row.get(c, 0.0) != 0.0]
        seen: set[str] = set()
        for name in held:
            if name in seen:
                continue
            cluster = [
                other
                for other in held
                if other == name
                or (
                    np.sign(w_row[other]) == np.sign(w_row[name])
                    and float(corr.loc[name, other]) > cfg.max_pair_corr
                )
            ]
            if len(cluster) > 1:
                shrink = 1.0 / np.sqrt(len(cluster))
                for member in cluster:
                    factor.loc[d, member] = shrink
            seen.update(cluster)
    factor = factor.reindex(weights.index)
    # Broadcast each grid decision forward until the next one.
    factor = factor.where(factor != 1.0).ffill(limit=21).fillna(1.0)
    return weights * factor


def drawdown_guardrail(
    equity: pd.Series,
    cfg: config.RiskCfg = config.RISK_CFG,
) -> float:
    """Gross-exposure multiplier given the current drawdown of an equity curve.

    Linear de-risking: no cut until ``dd_guardrail``, then exposure falls linearly to
    ``dd_derisk_floor`` at twice the guardrail. Returning a scalar (for "today") keeps the
    engine's daily loop simple.
    """
    if len(equity) == 0:
        return 1.0
    peak = float(equity.cummax().iloc[-1])
    if peak <= 0:
        return 1.0
    dd = 1.0 - float(equity.iloc[-1]) / peak
    if dd <= cfg.dd_guardrail:
        return 1.0
    worst = cfg.dd_guardrail * 2.0
    frac = min((dd - cfg.dd_guardrail) / max(worst - cfg.dd_guardrail, 1e-9), 1.0)
    return float(1.0 - frac * (1.0 - cfg.dd_derisk_floor))


def cap_gross(weights: pd.DataFrame, cfg: config.RiskCfg = config.RISK_CFG) -> pd.DataFrame:
    """Scale any day whose gross exposure (sum |w|) exceeds ``max_gross`` back to the cap."""
    gross = weights.abs().sum(axis=1)
    scale = (cfg.max_gross / gross).clip(upper=1.0).fillna(1.0)
    return weights.mul(scale, axis=0)
