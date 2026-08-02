"""Event-driven, no-look-ahead walk-forward backtest engine — the core of the harness.

Causality model (the part that must be right):

* A strategy's ``target_positions`` row for day *t* is its desired state **as of the close
  of t**, computed from data through *t* only.
* Execution is lagged: nothing decided at the close of *t* can earn day-*t* returns.
  Two fill modes:
    - ``"next_close"`` — the classic one-bar-lag model: the weight decided at close *t*
      earns the close(t+1)→close(t+2)... stream starting with day t+1's close-to-close
      return; slippage stands in for execution noise.
    - ``"next_open"`` — decided at close *t*, filled at the open of *t+1*: day t+1 splits
      into an overnight leg (old weights, close_t→open_{t+1}) and an intraday leg (new
      weights, open_{t+1}→close_{t+1}).
* Intra-trade risk exits (:mod:`swing_harness.risk.exits`) are applied bar-by-bar on the
  signal panel *before* sizing, so a stopped-out position flattens days before its
  strategy would have flipped — and cannot re-enter until the strategy signal itself
  resets to flat.
* The drawdown guardrail is inherently sequential (it reacts to realised equity), so the
  final pass is a daily loop; everything before it is vectorised.

The no-look-ahead property is enforced structurally (trailing indicators, shifted fills)
and verified by a test that perturbs future bars and asserts historical results are
byte-identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .. import config
from ..data.prices import field_panel
from ..risk import exits as rexits
from ..risk import portfolio as rport
from ..risk import sizing as rsizing
from ..signals import technicals as ta
from ..strategies.base import Strategy
from . import costs as costmod


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class BacktestResult:
    """Everything a run produces, for metrics, validation, and reporting."""

    returns: pd.Series                 # daily net returns
    equity: pd.Series                  # cumulative equity (starts at 1.0)
    weights: pd.DataFrame              # post-risk desired weights (decision-day rows)
    turnover_annual: float
    avg_holding_days: float
    n_trades: int
    exit_counts: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Intra-trade exit pass
# ---------------------------------------------------------------------------
def apply_intra_trade_exits(
    signals: pd.DataFrame,
    panel: dict[str, pd.DataFrame],
    exit_cfg: config.ExitCfg = config.EXIT_CFG,
    trend_ma_len: Optional[int] = None,
) -> tuple[pd.DataFrame, dict[str, int], list[int]]:
    """Overlay risk exits on a signed signal panel, bar by bar, causally.

    For each name: when the signal opens a position, an :class:`OpenPosition` is tracked
    (entry referenced to that decision bar's close). Every subsequent bar the exit rules
    are checked on that bar's close/ATR/MA; if one fires the signal is forced flat from
    that bar onward, and re-entry is blocked until the *strategy's own* signal returns to
    flat — otherwise a persistent trend signal would re-buy the day after every stop.

    ``trend_ma_len`` overrides the trend-break MA length (``None`` = use
    ``exit_cfg.trend_ma``; ``0`` = trend-break disabled) — see
    ``Strategy.trend_exit_ma``.

    Returns the adjusted panel, exit-rule counts, and per-trade holding durations (bars).
    """
    effective_trend_ma = exit_cfg.trend_ma if trend_ma_len is None else trend_ma_len
    adjusted = signals.copy()
    exit_counts: dict[str, int] = {}
    holds: list[int] = []

    for ticker in signals.columns:
        if ticker not in panel:
            continue
        df = panel[ticker]
        sig = signals[ticker].reindex(df.index).fillna(0.0)
        atr = ta.atr(df, exit_cfg.atr_len)
        ma = ta.sma(df["Close"], effective_trend_ma) if effective_trend_ma > 0 else None
        close = df["Close"]

        out = sig.to_numpy(copy=True)
        pos: Optional[rexits.OpenPosition] = None
        blocked_dir = 0.0  # direction we may not re-enter until the raw signal resets

        for i in range(len(out)):
            raw = out[i]
            if blocked_dir != 0.0:
                if raw == 0.0 or np.sign(raw) != blocked_dir:
                    blocked_dir = 0.0  # strategy reset — unblock
                else:
                    out[i] = 0.0
                    continue
            if pos is None:
                if raw != 0.0:
                    pos = rexits.OpenPosition(
                        direction=float(np.sign(raw)),
                        entry_price=float(close.iloc[i]),
                        entry_atr=float(atr.iloc[i]) if np.isfinite(atr.iloc[i]) else float("nan"),
                    )
                continue
            # Position open: strategy flip/flat closes it naturally.
            if raw == 0.0 or np.sign(raw) != pos.direction:
                holds.append(pos.bars_held)
                pos = rexits.OpenPosition(
                    direction=float(np.sign(raw)),
                    entry_price=float(close.iloc[i]),
                    entry_atr=float(atr.iloc[i]) if np.isfinite(atr.iloc[i]) else float("nan"),
                ) if raw != 0.0 else None
                continue
            pos.update(float(close.iloc[i]))
            rule = rexits.check_exit(
                pos,
                close=float(close.iloc[i]),
                atr=float(atr.iloc[i]) if np.isfinite(atr.iloc[i]) else float("nan"),
                ma=float(ma.iloc[i]) if ma is not None and np.isfinite(ma.iloc[i]) else None,
                cfg=exit_cfg,
            )
            if rule is not None:
                exit_counts[rule] = exit_counts.get(rule, 0) + 1
                holds.append(pos.bars_held)
                blocked_dir = pos.direction
                pos = None
                out[i] = 0.0
        if pos is not None:
            holds.append(pos.bars_held)

        adjusted[ticker] = pd.Series(out, index=df.index).reindex(signals.index).fillna(0.0)
    return adjusted, exit_counts, holds


def signal_run_lengths(signals: pd.DataFrame) -> list[int]:
    """Holding duration (bars) of each contiguous same-sign position run, per name.

    Used for holding-period stats when a strategy bypasses the exit overlay and the
    per-trade bookkeeping it produces.
    """
    holds: list[int] = []
    for col in signals.columns:
        sign = np.sign(signals[col].to_numpy())
        run = 0
        prev = 0.0
        for v in sign:
            if v != 0.0 and v == prev:
                run += 1
            elif v != 0.0:
                if run:
                    holds.append(run)
                run = 1
            else:
                if run:
                    holds.append(run)
                run = 0
            prev = v
        if run:
            holds.append(run)
    return holds


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------
def regime_exposure(
    benchmark_close: pd.Series,
    index: pd.Index,
    down_exposure: float,
    ma_len: int = 200,
) -> pd.Series:
    """Causal exposure multiplier from the benchmark's long-term trend.

    1.0 while the benchmark closes above its ``ma_len``-day MA, ``down_exposure``
    below it. Both the close and the MA are trailing, so the multiplier at day *t*
    never sees a bar after *t*. Days before the MA exists default to full exposure.
    """
    close = benchmark_close.dropna()
    ma = ta.sma(close, ma_len)
    up = (close > ma)
    mult = up.map(lambda is_up: 1.0 if is_up else down_exposure)
    mult[ma.isna()] = 1.0  # warm-up: no regime opinion yet
    return mult.reindex(index).ffill().fillna(1.0)


def run_strategy(
    panel: dict[str, pd.DataFrame],
    strategy: Strategy,
    *,
    risk_cfg: config.RiskCfg = config.RISK_CFG,
    cost_cfg: config.CostCfg = config.COST_CFG,
    exit_cfg: config.ExitCfg = config.EXIT_CFG,
    fill: str = "next_close",
    use_guardrail: bool = True,
    benchmark_close: Optional[pd.Series] = None,
) -> BacktestResult:
    """Backtest one strategy end-to-end: signals → exits → sizing → risk → net returns.

    The pipeline mirrors how a live book would be run daily, in this exact order:
    strategy signal, regime gate (for gated strategies, when a benchmark is supplied),
    intra-trade risk exits, per-position sizing, correlation throttle, portfolio vol
    scaling, gross cap, then the sequential drawdown guardrail during the daily P&L
    loop, with costs charged inside the return stream.
    """
    close = field_panel(panel, "Close")
    open_ = field_panel(panel, "Open")
    if close.empty:
        empty = pd.Series(dtype=float)
        return BacktestResult(empty, empty, pd.DataFrame(), 0.0, 0.0, 0, {})
    asset_ret = close.pct_change(fill_method=None)

    # 1) Signals + intra-trade exits (both causal). Strategies that manage their own
    #    exits (e.g. market-neutral pairs) skip the directional overlay.
    raw = strategy.target_positions(panel)
    if raw.empty:
        empty = pd.Series(dtype=float)
        return BacktestResult(empty, empty, pd.DataFrame(), 0.0, 0.0, 0, {})
    raw = raw.reindex(index=close.index, columns=close.columns).fillna(0.0)

    # Regime gate: scale a gated strategy's exposure down in benchmark down-trends.
    # Applied to the *signal* panel (before exits/sizing) so stops and sizing see the
    # gated book. Causal: the multiplier at day t uses benchmark data through t only.
    if strategy.regime_gated and benchmark_close is not None and risk_cfg.regime_down_exposure < 1.0:
        gate = regime_exposure(benchmark_close, close.index, risk_cfg.regime_down_exposure)
        raw = raw.mul(gate, axis=0)

    if strategy.manages_own_exits:
        adjusted, exit_counts, holds = raw, {}, signal_run_lengths(raw)
    else:
        adjusted, exit_counts, holds = apply_intra_trade_exits(
            raw, panel, exit_cfg, trend_ma_len=strategy.trend_exit_ma)

    # 2) Risk layers (all trailing estimators).
    sized = rsizing.size_positions(adjusted, close, risk_cfg)
    throttled = rport.correlation_throttle(sized, asset_ret, risk_cfg)
    vol_scale = rport.portfolio_vol_scale(throttled, asset_ret, risk_cfg)
    weights = rport.cap_gross(throttled.mul(vol_scale, axis=0), risk_cfg)

    # 3) Execution-lagged exposure and cost streams.
    w1 = weights.shift(1).fillna(0.0)  # decided t-1 -> in force day t (next_close fill)
    if fill == "next_open":
        w2 = weights.shift(2).fillna(0.0)
        overnight = (open_ / close.shift(1) - 1.0).reindex_like(close)
        intraday = (close / open_ - 1.0).reindex_like(close)
        gross_ret = (w2 * overnight.fillna(0.0)).sum(axis=1) + (
            w1 * intraday.fillna(0.0)
        ).sum(axis=1)
    else:
        gross_ret = (w1 * asset_ret.fillna(0.0)).sum(axis=1)

    cost_stream = costmod.total_costs(w1, cost_cfg)  # charged when the fill takes effect

    # 4) Sequential pass: drawdown guardrail scales exposure on realised drawdown.
    dates = gross_ret.index
    net = np.zeros(len(dates))
    equity_val = 1.0
    peak = 1.0
    for i in range(len(dates)):
        if use_guardrail:
            dd = 1.0 - equity_val / peak
            if dd <= risk_cfg.dd_guardrail:
                g = 1.0
            else:
                worst = risk_cfg.dd_guardrail * 2.0
                frac = min((dd - risk_cfg.dd_guardrail) / max(worst - risk_cfg.dd_guardrail, 1e-9), 1.0)
                g = 1.0 - frac * (1.0 - risk_cfg.dd_derisk_floor)
        else:
            g = 1.0
        net[i] = g * (float(gross_ret.iloc[i]) - float(cost_stream.iloc[i]))
        equity_val *= 1.0 + net[i]
        peak = max(peak, equity_val)

    returns = pd.Series(net, index=dates, name=strategy.name)
    equity = (1.0 + returns).cumprod()

    years = max(len(returns) / 252.0, 1e-9)
    turnover_annual = float(w1.diff().abs().sum(axis=1).sum()) / years
    avg_hold = float(np.mean(holds)) if holds else 0.0
    return BacktestResult(
        returns=returns,
        equity=equity,
        weights=weights,
        turnover_annual=turnover_annual,
        avg_holding_days=avg_hold,
        n_trades=len(holds),
        exit_counts=exit_counts,
    )


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
def buy_and_hold_returns(panel: dict[str, pd.DataFrame], ticker: str) -> pd.Series:
    """Daily returns of one buy-and-hold name (e.g. SPY)."""
    if ticker not in panel:
        return pd.Series(dtype=float, name=ticker)
    close = panel[ticker]["Close"].sort_index()
    return close.pct_change(fill_method=None).fillna(0.0).rename(ticker)


def equal_weight_returns(panel: dict[str, pd.DataFrame]) -> pd.Series:
    """Daily-rebalanced equal-weight portfolio of the universe (naive benchmark)."""
    close = field_panel(panel, "Close")
    return close.pct_change(fill_method=None).mean(axis=1).fillna(0.0).rename("equal_weight")
