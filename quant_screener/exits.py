"""Rule-based exit-discipline engine.

Screens tell you what to *buy*; discipline is mostly about what to *sell*. This module
encodes a fixed set of exit rules so the sell decision is mechanical and auditable
rather than emotional. Given an open :class:`Position` and a :class:`MarketSnapshot`,
:func:`evaluate_position` runs every enabled rule and returns the single highest-urgency
:class:`ExitSignal` — a SELL always outranks a TRIM, and the hard stop outranks
everything.

Stops are quoted in ATR (average true range) units as well as percentages so that a
volatile name is given more room than a placid one; a flat percentage stop would whipsaw
out of high-vol names and sit uselessly wide on low-vol ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Urgency scale
# ---------------------------------------------------------------------------
class Urgency:
    """Ordinal urgency levels. Higher wins when several rules fire at once."""

    HOLD = 0
    TRIM = 10          # signal decay / profit taking — reduce, don't exit
    TIME_STOP = 20     # dead-money exit
    TREND_BREAK = 30   # structural: below the long-term trend
    CHANDELIER = 40    # giving back too much of the run
    HARD_STOP = 50     # capital preservation — always dominates


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class Position:
    """An open long position.

    Attributes:
        ticker: Symbol.
        entry_date: Date the position was opened (parsed leniently).
        entry_price: Fill price at entry.
        shares: Position size (informational; the rules are price-based).
        entry_atr: ATR at entry, used as the volatility unit for stops when a live ATR
            is unavailable.
        peak_price: Highest price seen since entry. The caller (backtester or CLI)
            keeps this current; it defaults to the entry price.
    """

    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: float = 0.0
    entry_atr: float = float("nan")
    peak_price: float = float("nan")

    def __post_init__(self) -> None:
        self.entry_date = pd.Timestamp(self.entry_date)
        if not np.isfinite(self.peak_price):
            self.peak_price = self.entry_price


@dataclass
class MarketSnapshot:
    """Current market state for one name, as of ``as_of``.

    Attributes:
        price: Latest close.
        ma: Latest long-term moving average (e.g. 200-day); ``None`` if unavailable.
        atr: Current ATR; falls back to the position's entry ATR when ``None``.
        rank_pct: The name's latest live-screen rank percentile (1 = best); ``None`` if
            the screen was not consulted.
        as_of: Date of this snapshot (drives the time stop).
    """

    price: float
    ma: Optional[float] = None
    atr: Optional[float] = None
    rank_pct: Optional[float] = None
    as_of: Optional[pd.Timestamp] = None


@dataclass
class ExitSignal:
    """The engine's verdict for one position."""

    action: str        # "SELL" | "TRIM" | "HOLD"
    reason: str        # short rule name
    urgency: int       # see Urgency
    detail: str = ""   # human-readable explanation with the numbers


# ---------------------------------------------------------------------------
# Individual rules — each returns an ExitSignal or None
# ---------------------------------------------------------------------------
def _atr_unit(position: Position, market: MarketSnapshot) -> float:
    """The ATR value to size stops with: prefer the live ATR, fall back to entry ATR."""
    if market.atr is not None and np.isfinite(market.atr):
        return float(market.atr)
    return float(position.entry_atr)


def hard_stop(position: Position, market: MarketSnapshot, cfg: config.ExitCfg) -> ExitSignal | None:
    """Capital-preservation stop: the *tighter* of a fixed % loss or an ATR loss.

    Taking the tighter (higher) of the two stop prices means a low-volatility name is
    protected by the percentage stop while a high-volatility name is protected by the
    ATR stop, whichever triggers first.
    """
    pct_stop = position.entry_price * (1.0 - cfg.hard_stop_pct)
    atr = _atr_unit(position, market)
    stop = pct_stop
    basis = f"{cfg.hard_stop_pct:.0%}"
    if np.isfinite(atr) and atr > 0:
        atr_stop = position.entry_price - cfg.hard_stop_atr * atr
        if atr_stop > stop:
            stop, basis = atr_stop, f"{cfg.hard_stop_atr:g}xATR"
    if market.price <= stop:
        return ExitSignal(
            "SELL", "hard_stop", Urgency.HARD_STOP,
            f"price {market.price:.2f} <= hard stop {stop:.2f} ({basis} below entry "
            f"{position.entry_price:.2f})",
        )
    return None


def chandelier_stop(position: Position, market: MarketSnapshot, cfg: config.ExitCfg) -> ExitSignal | None:
    """Trailing stop ``N x ATR`` below the peak since entry; arms only once in profit.

    The rule protects open profit: it does nothing until the position has traded above
    entry (so a name that never worked is left to the hard/time stops), then it exits if
    price falls more than ``chandelier_atr`` ATRs from the highest close reached.
    """
    atr = _atr_unit(position, market)
    if not np.isfinite(atr) or atr <= 0:
        return None
    peak = max(position.peak_price, market.price)
    if peak <= position.entry_price:  # never been in profit -> not armed
        return None
    stop = peak - cfg.chandelier_atr * atr
    if market.price <= stop:
        return ExitSignal(
            "SELL", "chandelier_stop", Urgency.CHANDELIER,
            f"price {market.price:.2f} <= trailing stop {stop:.2f} "
            f"({cfg.chandelier_atr:g}xATR below peak {peak:.2f})",
        )
    return None


def trend_break(position: Position, market: MarketSnapshot, cfg: config.ExitCfg) -> ExitSignal | None:
    """Structural exit: a close below the long-term (e.g. 200-day) moving average."""
    if market.ma is None or not np.isfinite(market.ma):
        return None
    if market.price < market.ma:
        return ExitSignal(
            "SELL", "trend_break", Urgency.TREND_BREAK,
            f"close {market.price:.2f} < {cfg.trend_ma}d MA {market.ma:.2f}",
        )
    return None


def signal_decay(position: Position, market: MarketSnapshot, cfg: config.ExitCfg) -> ExitSignal | None:
    """TRIM when the name's live-screen rank falls below the floor.

    This is not a stop-loss; it is a conviction check. If a holding is no longer among
    the stronger names in the universe, the position is trimmed rather than fully exited.
    """
    if market.rank_pct is None or not np.isfinite(market.rank_pct):
        return None
    if market.rank_pct < cfg.rank_floor_pct:
        return ExitSignal(
            "TRIM", "signal_decay", Urgency.TRIM,
            f"rank_pct {market.rank_pct:.2f} < floor {cfg.rank_floor_pct:.2f}",
        )
    return None


def time_stop(position: Position, market: MarketSnapshot, cfg: config.ExitCfg) -> ExitSignal | None:
    """Dead-money exit: held longer than ``time_stop_days`` and (optionally) underwater."""
    as_of = market.as_of if market.as_of is not None else pd.Timestamp.today()
    days_held = (pd.Timestamp(as_of) - position.entry_date).days
    if days_held <= cfg.time_stop_days:
        return None
    if cfg.time_stop_underwater and market.price >= position.entry_price:
        return None
    return ExitSignal(
        "SELL", "time_stop", Urgency.TIME_STOP,
        f"held {days_held}d > {cfg.time_stop_days}d"
        + ("" if not cfg.time_stop_underwater else " and underwater"),
    )


def profit_target(position: Position, market: MarketSnapshot, cfg: config.ExitCfg) -> ExitSignal | None:
    """Optional hard take-profit: TRIM once up ``profit_target_pct`` from entry."""
    if cfg.profit_target_pct is None:
        return None
    target = position.entry_price * (1.0 + cfg.profit_target_pct)
    if market.price >= target:
        return ExitSignal(
            "TRIM", "profit_target", Urgency.TRIM,
            f"price {market.price:.2f} >= target {target:.2f} "
            f"(+{cfg.profit_target_pct:.0%} from entry)",
        )
    return None


# Rule registry with per-config enable flags, so ablations are declarative.
_RULES = [
    ("enable_hard_stop", hard_stop),
    ("enable_chandelier", chandelier_stop),
    ("enable_trend_break", trend_break),
    ("enable_signal_decay", signal_decay),
    ("enable_time_stop", time_stop),
    ("enable_profit_target", profit_target),
]


def evaluate_position(
    position: Position,
    market: MarketSnapshot,
    cfg: config.ExitCfg = config.EXIT_CFG,
) -> ExitSignal:
    """Run all enabled rules and return the highest-urgency signal (HOLD if none fire).

    When several rules trigger simultaneously the most urgent wins — capital
    preservation (hard stop) outranks trend/trailing exits, which outrank the time stop,
    which outranks a discretionary trim. Ties keep the first rule in registry order,
    which is also urgency order.
    """
    best: ExitSignal | None = None
    for flag, rule in _RULES:
        if not getattr(cfg, flag):
            continue
        signal = rule(position, market, cfg)
        if signal is None:
            continue
        if best is None or signal.urgency > best.urgency:
            best = signal
    if best is None:
        return ExitSignal("HOLD", "hold", Urgency.HOLD, "no exit rule triggered")
    return best
