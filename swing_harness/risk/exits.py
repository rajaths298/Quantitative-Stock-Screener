"""Intra-trade risk exits: ATR/chandelier stops, trend break, time stop, profit target.

Strategies decide *why* to be in a trade; this module decides when the trade has failed or
finished regardless of the signal. The engine consults :func:`check_exit` every bar for
every open position, so a position can exit days before its strategy would flip — which is
what bounds per-trade loss and keeps holding periods inside the swing band.

Rules are expressed in ATR units so stops adapt to each name's own volatility: a flat
percentage would whipsaw high-vol names and sit uselessly wide on quiet ones. All rules are
evaluated on trailing data (entry price, running peak/trough, current close/ATR/MA), so the
layer adds no look-ahead. Long and short positions are handled symmetrically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import config


@dataclass
class OpenPosition:
    """Mutable state the engine tracks for one open trade."""

    direction: float          # +1 long, -1 short
    entry_price: float
    entry_atr: float
    bars_held: int = 0
    peak: float = float("nan")     # highest close since entry (longs)
    trough: float = float("nan")   # lowest close since entry (shorts)

    def __post_init__(self) -> None:
        if not np.isfinite(self.peak):
            self.peak = self.entry_price
        if not np.isfinite(self.trough):
            self.trough = self.entry_price

    def update(self, close: float) -> None:
        """Advance one bar: refresh peak/trough and holding-time counters."""
        self.bars_held += 1
        self.peak = max(self.peak, close)
        self.trough = min(self.trough, close)


def check_exit(
    pos: OpenPosition,
    close: float,
    atr: float,
    ma: Optional[float],
    cfg: config.ExitCfg = config.EXIT_CFG,
) -> Optional[str]:
    """Return the name of the first exit rule that fires, or ``None`` to stay in.

    Priority order = severity: hard stop (capital preservation) > chandelier (protect open
    profit) > trend break (thesis invalidated) > profit target > time stop (swing-horizon
    ceiling). ATR falls back to the entry ATR when the live value is unusable.
    """
    unit = atr if np.isfinite(atr) and atr > 0 else pos.entry_atr
    d = pos.direction

    # 1) Hard stop: adverse move of hard_stop_atr ATRs from entry.
    if np.isfinite(unit) and unit > 0:
        if d > 0 and close <= pos.entry_price - cfg.hard_stop_atr * unit:
            return "hard_stop"
        if d < 0 and close >= pos.entry_price + cfg.hard_stop_atr * unit:
            return "hard_stop"

        # 2) Chandelier: trailing stop from the best close since entry; arms only once
        #    the trade has been in profit, so losers are the hard stop's job.
        if d > 0 and pos.peak > pos.entry_price and close <= pos.peak - cfg.chandelier_atr * unit:
            return "chandelier"
        if d < 0 and pos.trough < pos.entry_price and close >= pos.trough + cfg.chandelier_atr * unit:
            return "chandelier"

        # 4) Profit target (optional): take the win after profit_target_atr ATRs.
        if cfg.profit_target_atr > 0:
            if d > 0 and close >= pos.entry_price + cfg.profit_target_atr * unit:
                return "profit_target"
            if d < 0 and close <= pos.entry_price - cfg.profit_target_atr * unit:
                return "profit_target"

    # 3) Trend break: close through the exit MA against the position.
    if cfg.trend_ma > 0 and ma is not None and np.isfinite(ma):
        if d > 0 and close < ma:
            return "trend_break"
        if d < 0 and close > ma:
            return "trend_break"

    # 5) Time stop: the swing horizon is days-to-weeks, enforce its ceiling.
    if cfg.time_stop_days > 0 and pos.bars_held >= cfg.time_stop_days:
        return "time_stop"

    return None


def initial_stop_price(direction: float, entry_price: float, atr: float,
                       cfg: config.ExitCfg = config.EXIT_CFG) -> float:
    """The initial hard-stop level for a new trade — reported by the `screen` CLI."""
    if not np.isfinite(atr) or atr <= 0:
        return float("nan")
    return entry_price - direction * cfg.hard_stop_atr * atr
