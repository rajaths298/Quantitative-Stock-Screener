"""Position sizing: volatility targeting, fixed-fractional, capped-fraction Kelly.

Sizing is where "moderate risk" is actually implemented. The philosophy:

* **Volatility targeting** (default): each position is scaled so its trailing realised vol
  contributes a fixed annualised budget. High-vol names get small weights, low-vol names
  larger ones — equalising risk, not notional.
* **Capped-fraction Kelly** (optional): the Kelly fraction maximises log growth *if* the
  edge estimate is exact; it is famously ruinous when the edge is overestimated (which, in
  a backtest-driven workflow, it always is). We therefore only ever use a small fraction of
  Kelly, hard-capped in config — **never full Kelly**.

All estimators here are trailing (rolling windows of past returns) so sizing is as
point-in-time as the signals it scales.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config


def realized_vol_panel(close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Trailing annualised vol per name — the denominator of vol-target weights."""
    log_ret = np.log(close).diff()
    return log_ret.rolling(lookback, min_periods=lookback).std(ddof=1) * np.sqrt(252.0)


def vol_target_weights(
    signals: pd.DataFrame,
    close: pd.DataFrame,
    cfg: config.RiskCfg = config.RISK_CFG,
) -> pd.DataFrame:
    """Scale signed signals so each position runs at ``per_name_target_vol``.

    ``weight = signal * min(target_vol / realised_vol, cap)``. The per-name scale is capped
    so a temporarily sleepy name cannot be levered absurdly, and final weights are clipped
    to ``max_name_weight``.
    """
    vol = realized_vol_panel(close, cfg.vol_lookback).reindex(signals.index)
    vol = vol.reindex(columns=signals.columns)
    scale = (cfg.per_name_target_vol / vol).clip(upper=3.0)
    weights = (signals * scale).fillna(0.0)
    return weights.clip(-cfg.max_name_weight, cfg.max_name_weight)


def fixed_fractional_weights(
    signals: pd.DataFrame,
    fraction: float = 0.05,
    cfg: config.RiskCfg = config.RISK_CFG,
) -> pd.DataFrame:
    """Constant fraction of equity per unit signal — the simplest baseline sizer."""
    return (signals * fraction).fillna(0.0).clip(-cfg.max_name_weight, cfg.max_name_weight)


def kelly_fraction(returns: pd.Series) -> float:
    """Full-Kelly fraction estimated from a return sample: mean / variance.

    For small per-period returns this is the standard continuous approximation
    ``f* = mu / sigma^2``. It is an *estimate* built on noisy inputs — which is exactly why
    callers must cap it.
    """
    r = returns.dropna()
    var = float(r.var(ddof=1))
    if len(r) < 20 or var <= 0:
        return 0.0
    return float(r.mean()) / var


def capped_kelly_weights(
    signals: pd.DataFrame,
    close: pd.DataFrame,
    cfg: config.RiskCfg = config.RISK_CFG,
    lookback: int = 126,
) -> pd.DataFrame:
    """Per-name capped-fraction Kelly sizing (never full Kelly).

    Each name's Kelly fraction is estimated on its own trailing returns, then multiplied by
    ``kelly_cap`` (e.g. 0.3 => 30% of Kelly) and clipped to the per-name weight cap. Names
    with non-positive estimated edge size to zero — Kelly never shorts an edge estimate.
    """
    rets = close.pct_change(fill_method=None)
    weights = pd.DataFrame(0.0, index=signals.index, columns=signals.columns)
    # Rolling mean/var give a causal, vectorised Kelly estimate per name and day.
    mu = rets.rolling(lookback, min_periods=lookback).mean()
    var = rets.rolling(lookback, min_periods=lookback).var(ddof=1)
    f_full = (mu / var).replace([np.inf, -np.inf], np.nan)
    f_used = (f_full.clip(lower=0.0) * cfg.kelly_cap).reindex(signals.index)
    f_used = f_used.reindex(columns=signals.columns).fillna(0.0)
    weights = signals * f_used
    return weights.clip(-cfg.max_name_weight, cfg.max_name_weight)


def size_positions(
    signals: pd.DataFrame,
    close: pd.DataFrame,
    cfg: config.RiskCfg = config.RISK_CFG,
) -> pd.DataFrame:
    """Dispatch to the configured sizing scheme."""
    if cfg.sizing == "kelly":
        return capped_kelly_weights(signals, close, cfg)
    if cfg.sizing == "fixed":
        return fixed_fractional_weights(signals, cfg=cfg)
    return vol_target_weights(signals, close, cfg)
