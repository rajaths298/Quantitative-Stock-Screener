"""Strategy-desk tests: the exit-engine rating rules, the offline pipeline, and
persistence. Fully offline and deterministic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strategy_desk import logic, pipeline, store
from swing_harness import config as scfg

EXIT = scfg.PROFILES["aggressive"].exit  # profit target off, chandelier 5x, hard 2.5x


def _hist(closes, start="2026-01-02"):
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range(start=start, periods=len(closes), name="Date")
    return pd.DataFrame({
        "Open": closes, "High": closes * 1.01, "Low": closes * 0.99,
        "Close": closes, "Volume": np.full(len(closes), 1e6),
    }, index=idx)


def _entry(entry_price=100.0, shares=10, entry_atr=2.0, entry_date="2026-03-02"):
    return store.new_entry("TST", entry_price, shares, entry_atr, entry_date)


# ---------------------------------------------------------------------------
# Rating rules (the strategy's exit engine on desk entries)
# ---------------------------------------------------------------------------
def test_hold_while_no_rule_fires():
    # Steady climb after entry: no stop, no trend break, no time-out.
    closes = np.concatenate([np.linspace(95, 100, 40), np.linspace(100, 106, 10)])
    r = logic.rate_entry(_entry(entry_date="2026-02-25"), _hist(closes), EXIT)
    assert r["rating"] == "HOLD"
    assert r["rule"] is None
    assert r["gain_pct"] == pytest.approx(0.06, abs=0.01)


def test_hard_stop_rates_sell():
    # Price collapses more than 2.5 ATRs below entry right after entry.
    closes = np.concatenate([np.full(40, 100.0), [100.0, 97.0, 92.0]])
    hist = _hist(closes)
    entry = _entry(entry_date=str(hist.index[40].date()))
    r = logic.rate_entry(entry, hist, EXIT)
    assert r["rating"] == "SELL"
    assert r["rule"] == "hard_stop"
    assert "hard stop" in r["reason"]


def test_chandelier_rates_sell_after_giving_back_from_peak():
    # Runs up to ~140 then falls 5+ ATRs off the peak (still above entry).
    up = np.linspace(100, 140, 30)
    down = np.linspace(140, 120, 6)          # ~20 points >> 5 * ATR
    closes = np.concatenate([np.full(30, 100.0), up, down])
    hist = _hist(closes)
    entry = _entry(entry_date=str(hist.index[30].date()))
    r = logic.rate_entry(entry, hist, EXIT)
    assert r["rating"] == "SELL"
    assert r["rule"] in ("chandelier", "trend_break")   # both are legitimate here
    assert r["stop_kind"] == "chandelier"               # trailing stop is the binding one
    assert r["peak"] == pytest.approx(140.0, rel=0.01)


def test_time_stop_rates_sell_after_horizon():
    # Flat drift for longer than the 20-bar time stop.
    closes = np.concatenate([np.full(60, 100.0), np.full(30, 100.5)])
    hist = _hist(closes)
    entry = _entry(entry_date=str(hist.index[60].date()))
    r = logic.rate_entry(entry, hist, EXIT)
    assert r["rating"] == "SELL"
    assert r["rule"] == "time_stop"
    assert r["days_held"] >= EXIT.time_stop_days


def test_dollars_at_risk_uses_binding_stop():
    closes = np.concatenate([np.full(40, 100.0), np.linspace(100, 110, 10)])
    hist = _hist(closes)
    entry = _entry(entry_date=str(hist.index[40].date()), shares=10)
    r = logic.rate_entry(entry, hist, EXIT)
    assert r["stop_level"] is not None and r["dollars_at_risk"] is not None
    # stop_level is rounded to cents for display while dollars_at_risk uses the
    # unrounded stop internally, so allow a per-share cent of slack.
    expected = max(r["last"] - r["stop_level"], 0.0) * 10
    assert r["dollars_at_risk"] == pytest.approx(expected, abs=0.1 * 10)


def test_unpriceable_entry_rates_none_not_crash():
    r = logic.rate_entry(_entry(), None, EXIT)
    assert r["rating"] is None and "no price data" in r["reason"]
    rated = logic.rate_watchlist([_entry()], {}, scfg.PROFILES["aggressive"])
    assert rated[0]["rating"] is None


def test_desk_totals_aggregate():
    rows = [
        {**_entry(shares=10), "last": 110.0, "gain_dollars": 100.0, "gain_pct": 0.1,
         "dollars_at_risk": 50.0, "rating": "HOLD"},
        {**_entry(shares=5), "last": 90.0, "gain_dollars": -50.0, "gain_pct": -0.1,
         "dollars_at_risk": 25.0, "rating": "SELL"},
    ]
    t = logic.desk_totals(rows)
    assert t["value"] == pytest.approx(10 * 110 + 5 * 90)
    assert t["at_risk"] == pytest.approx(75.0)
    assert t["n_sell"] == 1 and t["n"] == 2


# ---------------------------------------------------------------------------
# Pipeline (offline, deterministic)
# ---------------------------------------------------------------------------
def test_generate_offline_produces_picks_and_deflated_stats():
    payload = pipeline.generate("aggressive", 50_000.0, offline=True, fresh=False)
    assert payload["profile"] == "aggressive"
    assert payload["as_of"]
    assert 0 <= payload["stats"]["deflated_sharpe"] <= 1
    assert "cagr" in payload["stats"] and "max_drawdown" in payload["stats"]
    assert payload["members"]                     # ensemble selected members
    for row in payload["rows"]:
        assert row["side"] in ("LONG", "SHORT")
        assert row["last"] > 0
        if row["side"] == "LONG" and row["init_stop"] is not None:
            assert row["init_stop"] < row["last"]     # stop below price for longs
        assert row["suggested_shares"] * row["last"] <= abs(row["weight"]) * 50_000.0 + row["last"]


def test_generate_default_profile_is_aggressive_with_evidence():
    """v4: the desk default moved off weekly after the live A/B measured it at
    -6.2% CAGR / DSR 0.00 (turnover-driven cost drag)."""
    payload = pipeline.generate(None, 100_000.0, offline=True, fresh=False)
    assert payload["profile"] == "aggressive"
    # Per-strategy historical stats ship with the payload ("data backup").
    assert set(payload["strategy_stats"]) >= set(payload["members"])
    for key, s in payload["strategy_stats"].items():
        assert "hit_rate" in s and "avg_holding_days" in s and "deflated_sharpe" in s
    # Every pick carries an evidence card for its backing strategies, and the
    # condition strings contain actual values/thresholds.
    assert payload["rows"], "expected at least one pick on the synthetic panel"
    for row in payload["rows"]:
        assert isinstance(row["evidence"], dict)
        for strat_key, conds in row["evidence"].items():
            assert strat_key in row["strategies"]
            assert conds and all(isinstance(v, str) and v for v in conds.values())


def test_weekly_strategy_stats_show_short_holds():
    payload = pipeline.generate("weekly", 100_000.0, offline=True, fresh=False)
    holds = [s["avg_holding_days"] for s in payload["strategy_stats"].values()
             if s.get("avg_holding_days")]
    assert holds and max(holds) <= 7.0      # the 5-day horizon, with evaluation slack


# ---------------------------------------------------------------------------
# Rotation diff (different stocks day to day, made visible)
# ---------------------------------------------------------------------------
def _picks(as_of, tickers):
    return {"as_of": as_of, "rows": [{"ticker": t} for t in tickers]}


def test_rotation_diff_marks_new_and_dropped_across_days():
    from strategy_desk.server import apply_rotation_diff
    prev = _picks("2026-07-14", ["JPM", "GS", "ABBV"])
    today = apply_rotation_diff(_picks("2026-07-15", ["JPM", "WFC"]), prev)
    by = {r["ticker"]: r for r in today["rows"]}
    assert by["WFC"]["new_today"] is True
    assert by["JPM"]["new_today"] is False
    assert today["dropped"] == ["ABBV", "GS"]
    assert today["prev_as_of"] == "2026-07-14"


def test_rotation_diff_is_neutral_same_day_and_first_run():
    from strategy_desk.server import apply_rotation_diff
    # Re-generating the same day: a refresh, not rotation.
    prev = _picks("2026-07-15", ["JPM"])
    again = apply_rotation_diff(_picks("2026-07-15", ["GS"]), prev)
    assert all(not r["new_today"] for r in again["rows"])
    assert again["dropped"] == []
    # First ever run: nothing to diff against.
    first = apply_rotation_diff(_picks("2026-07-15", ["JPM"]), None)
    assert all(not r["new_today"] for r in first["rows"])
    assert first["dropped"] == []


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def test_store_round_trip_and_corruption_tolerance(tmp_path):
    path = str(tmp_path / "desk.json")
    data = store.load(path)                       # missing -> empty desk
    assert data["watchlist"] == [] and data["picks"] is None
    data["watchlist"].append(_entry())
    data["settings"]["equity"] = 250_000.0
    store.save(data, path)
    loaded = store.load(path)
    assert loaded["watchlist"][0]["ticker"] == "TST"
    assert loaded["settings"]["equity"] == 250_000.0
    (tmp_path / "desk.json").write_text("{broken", encoding="utf-8")
    assert store.load(path)["watchlist"] == []    # corrupt -> fresh, never a crash
