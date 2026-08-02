"""Rating engine: apply the strategy's own exit rules to the desk watchlist.

This is the piece that makes the desk *the strategy* rather than a tracker: a
watchlist entry is rated with :func:`swing_harness.risk.exits.check_exit` — the exact
hard-stop / chandelier / trend-break / time-stop cascade the backtest was scored with.
``SELL`` means one of those rules fired on trailing data; ``HOLD`` means none did.
It is mechanical discipline, not a prediction.

Each rating also carries the risk picture: the currently binding stop level (hard vs
chandelier, whichever is tighter *now*), dollars-at-risk to it, a volatility bucket,
days held against the time stop, and whether the name is still in the strategy's
current book (informational — dropping out is context, not itself an exit rule).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from swing_harness import config as scfg
from swing_harness.risk import exits as rexits
from swing_harness.signals import technicals as ta

RISK_LOW = 0.20
RISK_HIGH = 0.35

RULE_LABELS = {
    "hard_stop": "hard stop hit (capital preservation)",
    "chandelier": "trailing stop hit (giving back too much)",
    "trend_break": "closed below the 50d trend line",
    "profit_target": "profit target reached",
    "time_stop": "time stop: swing horizon exceeded",
}


def risk_bucket(vol_ann: Optional[float]) -> Optional[str]:
    if vol_ann is None or not np.isfinite(vol_ann):
        return None
    if vol_ann < RISK_LOW:
        return "low"
    if vol_ann < RISK_HIGH:
        return "medium"
    return "high"


def rate_entry(
    entry: dict[str, Any],
    hist: pd.DataFrame,
    exit_cfg: scfg.ExitCfg,
    in_book: Optional[bool] = None,
) -> dict[str, Any]:
    """Rate one watchlist entry against its price history through today.

    Args:
        entry: The stored snapshot (ticker, entry_date, entry_price, shares, entry_atr).
        hist: Daily OHLC for the ticker covering the holding period (and enough
            look-back for ATR/MA warm-up).
        exit_cfg: The profile's exit parameters — the same ones the backtest used.
        in_book: Whether the name is in the strategy's current picks (informational).

    Returns a dict with ``rating`` ("SELL"/"HOLD"/None when unpriceable), ``reason``,
    P&L, the binding stop and its type, and the risk fields.
    """
    out: dict[str, Any] = {
        "rating": None, "reason": "no price data", "rule": None,
        "last": None, "gain_pct": None, "gain_dollars": None,
        "stop_level": None, "stop_kind": None, "dollars_at_risk": None,
        "vol_ann": None, "risk_level": None,
        "days_held": None, "time_stop_days": exit_cfg.time_stop_days,
        "peak": None, "in_book": in_book,
    }
    if hist is None or hist.empty or "Close" not in hist:
        return out
    close = hist["Close"].dropna()
    if close.empty:
        return out

    entry_date = pd.Timestamp(entry["entry_date"])
    entry_price = float(entry["entry_price"])
    shares = float(entry.get("shares") or 0.0)

    last = float(close.iloc[-1])
    held = close.loc[close.index >= entry_date]
    peak = float(held.max()) if len(held) else max(last, entry_price)
    bars_held = max(len(held) - 1, 0)

    atr_series = ta.atr(hist, exit_cfg.atr_len)
    atr_now = float(atr_series.iloc[-1]) if np.isfinite(atr_series.iloc[-1]) else float("nan")
    entry_atr = float(entry.get("entry_atr") or float("nan"))
    unit = atr_now if np.isfinite(atr_now) and atr_now > 0 else entry_atr

    ma = None
    if exit_cfg.trend_ma > 0 and len(close) >= exit_cfg.trend_ma:
        ma = float(close.iloc[-exit_cfg.trend_ma:].mean())

    pos = rexits.OpenPosition(direction=1.0, entry_price=entry_price,
                              entry_atr=entry_atr, bars_held=bars_held, peak=peak)
    rule = rexits.check_exit(pos, close=last, atr=atr_now, ma=ma, cfg=exit_cfg)

    # The currently binding stop: hard stop from entry vs chandelier from the peak
    # (armed only once in profit) — whichever is tighter (higher) right now.
    stop_level, stop_kind = None, None
    if np.isfinite(unit) and unit > 0:
        hard = entry_price - exit_cfg.hard_stop_atr * unit
        stop_level, stop_kind = hard, "hard"
        if peak > entry_price:
            chand = peak - exit_cfg.chandelier_atr * unit
            if chand > hard:
                stop_level, stop_kind = chand, "chandelier"

    vol = ta.realized_vol(close, 20)
    vol_ann = float(vol.iloc[-1]) if len(vol) and np.isfinite(vol.iloc[-1]) else None

    out.update({
        "rating": "SELL" if rule else "HOLD",
        "rule": rule,
        "reason": RULE_LABELS.get(rule, rule) if rule else (
            "in the strategy's current book" if in_book
            else ("no exit rule fired" if in_book is None
                  else "no exit rule fired (name left the strategy book)")),
        "last": round(last, 2),
        "gain_pct": (last / entry_price - 1.0) if entry_price > 0 else None,
        "gain_dollars": (last - entry_price) * shares if shares else None,
        "stop_level": round(stop_level, 2) if stop_level is not None else None,
        "stop_kind": stop_kind,
        "dollars_at_risk": (max(last - stop_level, 0.0) * shares
                            if stop_level is not None and shares else None),
        "vol_ann": round(vol_ann, 4) if vol_ann is not None else None,
        "risk_level": risk_bucket(vol_ann),
        "days_held": bars_held,
        "peak": round(peak, 2),
        "in_book": in_book,
    })
    return out


def rate_watchlist(
    watchlist: list[dict[str, Any]],
    histories: dict[str, pd.DataFrame],
    profile: scfg.Profile,
    current_book: Optional[set] = None,
) -> list[dict[str, Any]]:
    """Rate every entry; one bad ticker never blocks the rest."""
    rated = []
    for entry in watchlist:
        ticker = entry["ticker"]
        in_book = (ticker in current_book) if current_book is not None else None
        try:
            rating = rate_entry(entry, histories.get(ticker), profile.exit, in_book)
        except Exception:
            rating = {"rating": None, "reason": "rating failed", "rule": None}
        rated.append({**entry, **rating})
    return rated


def desk_totals(rated: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate P&L and at-risk across the rated watchlist."""
    value = sum((r.get("last") or 0.0) * float(r.get("shares") or 0.0) for r in rated)
    cost = sum(float(r["entry_price"]) * float(r.get("shares") or 0.0) for r in rated)
    at_risk = sum(r["dollars_at_risk"] for r in rated if r.get("dollars_at_risk"))
    sells = sum(1 for r in rated if r.get("rating") == "SELL")
    return {
        "value": value, "cost": cost, "gain": value - cost,
        "gain_pct": (value / cost - 1.0) if cost > 0 else None,
        "at_risk": at_risk,
        "at_risk_pct": (at_risk / value) if value > 0 else None,
        "n": len(rated), "n_sell": sells,
    }
