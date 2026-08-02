"""Exit-engine tests: each rule fires when it should, stays silent otherwise, and the
highest-urgency rule wins when several trigger at once."""

from __future__ import annotations

import pandas as pd

from quant_screener import config, exits


CFG = config.EXIT_CFG


def _pos(entry_price=100.0, entry_atr=2.0, peak=None, entry_date="2024-01-01"):
    return exits.Position(
        ticker="X", entry_date=entry_date, entry_price=entry_price,
        entry_atr=entry_atr, peak_price=entry_price if peak is None else peak,
    )


# ---------------------------------------------------------------------------
# Individual rules
# ---------------------------------------------------------------------------
def test_hard_stop_uses_tighter_of_pct_and_atr():
    # entry 100: pct stop = 85, ATR stop = 100 - 3*2 = 94 -> tighter (higher) = 94.
    pos = _pos()
    assert exits.hard_stop(pos, exits.MarketSnapshot(price=93.0, atr=2.0), CFG).action == "SELL"
    assert exits.hard_stop(pos, exits.MarketSnapshot(price=95.0, atr=2.0), CFG) is None


def test_chandelier_arms_only_in_profit():
    pos_profit = _pos(peak=120.0)                 # has been in profit
    # stop = 120 - 4*2 = 112.
    assert exits.chandelier_stop(pos_profit, exits.MarketSnapshot(price=111.0, atr=2.0), CFG).action == "SELL"
    assert exits.chandelier_stop(pos_profit, exits.MarketSnapshot(price=113.0, atr=2.0), CFG) is None
    # Never in profit (peak == entry) -> not armed, never fires even far below.
    pos_flat = _pos(peak=100.0)
    assert exits.chandelier_stop(pos_flat, exits.MarketSnapshot(price=80.0, atr=2.0), CFG) is None


def test_trend_break_below_ma():
    pos = _pos()
    assert exits.trend_break(pos, exits.MarketSnapshot(price=99.0, ma=100.0), CFG).action == "SELL"
    assert exits.trend_break(pos, exits.MarketSnapshot(price=101.0, ma=100.0), CFG) is None
    assert exits.trend_break(pos, exits.MarketSnapshot(price=99.0, ma=None), CFG) is None


def test_signal_decay_trims_below_floor():
    pos = _pos()
    below = exits.signal_decay(pos, exits.MarketSnapshot(price=100.0, rank_pct=0.30), CFG)
    assert below.action == "TRIM"
    assert exits.signal_decay(pos, exits.MarketSnapshot(price=100.0, rank_pct=0.50), CFG) is None
    assert exits.signal_decay(pos, exits.MarketSnapshot(price=100.0, rank_pct=None), CFG) is None


def test_time_stop_requires_age_and_underwater():
    pos = _pos(entry_date="2024-01-01")
    old_underwater = exits.MarketSnapshot(price=90.0, as_of=pd.Timestamp("2024-09-01"))
    assert exits.time_stop(pos, old_underwater, CFG).action == "SELL"
    # Old but in profit -> not triggered (underwater required).
    old_profit = exits.MarketSnapshot(price=110.0, as_of=pd.Timestamp("2024-09-01"))
    assert exits.time_stop(pos, old_profit, CFG) is None
    # Underwater but too recent -> not triggered.
    recent = exits.MarketSnapshot(price=90.0, as_of=pd.Timestamp("2024-02-01"))
    assert exits.time_stop(pos, recent, CFG) is None


def test_profit_target_trims_above_target_and_respects_disable():
    pos = _pos()  # target = 100 * 1.5 = 150
    assert exits.profit_target(pos, exits.MarketSnapshot(price=151.0), CFG).action == "TRIM"
    assert exits.profit_target(pos, exits.MarketSnapshot(price=149.0), CFG) is None
    disabled = config.ExitCfg(profit_target_pct=None)
    assert exits.profit_target(pos, exits.MarketSnapshot(price=1000.0), disabled) is None


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def test_highest_urgency_wins_when_several_fire():
    pos = _pos(peak=120.0, entry_date="2024-01-01")
    # price 80: hard stop, chandelier, trend break, time stop and signal decay ALL fire.
    snap = exits.MarketSnapshot(
        price=80.0, ma=100.0, atr=2.0, rank_pct=0.10, as_of=pd.Timestamp("2024-12-01"),
    )
    signal = exits.evaluate_position(pos, snap, CFG)
    assert signal.action == "SELL"
    assert signal.reason == "hard_stop"
    assert signal.urgency == exits.Urgency.HARD_STOP


def test_hold_when_no_rule_fires():
    pos = _pos(peak=140.0, entry_date="2024-11-01")
    snap = exits.MarketSnapshot(
        price=140.0, ma=100.0, atr=2.0, rank_pct=0.90, as_of=pd.Timestamp("2024-12-01"),
    )
    signal = exits.evaluate_position(pos, snap, CFG)
    assert signal.action == "HOLD"
    assert signal.urgency == exits.Urgency.HOLD
