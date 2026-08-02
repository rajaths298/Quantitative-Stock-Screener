"""Flag rules, gain/loss math, totals, validation, and persistence round-trip.

No network: quotes are plain dicts here; the yfinance path is exercised only live.
"""

from __future__ import annotations

import json

import pytest

from portfolio_tracker import logic, store


def _holding(**over):
    base = {"id": "x1", "ticker": "AAPL", "name": "Apple", "qty": 10.0,
            "buy_price": 100.0, "target_price": 150.0, "stop_price": 80.0}
    base.update(over)
    return base


# ---------------------------------------------------------------------------
# Flag rule
# ---------------------------------------------------------------------------
def test_sell_when_price_at_or_above_target():
    assert logic.flag_for(150.0, 150.0, 80.0) == ("SELL", "target hit")
    assert logic.flag_for(151.0, 150.0, None) == ("SELL", "target hit")


def test_sell_when_price_at_or_below_stop():
    assert logic.flag_for(80.0, 150.0, 80.0) == ("SELL", "stop-loss hit")
    assert logic.flag_for(79.0, 150.0, 80.0) == ("SELL", "stop-loss hit")


def test_hold_between_thresholds_and_no_stop():
    assert logic.flag_for(120.0, 150.0, 80.0) == ("HOLD", None)
    assert logic.flag_for(50.0, 150.0, None) == ("HOLD", None)  # no stop set -> no stop exit


def test_no_flag_without_a_price():
    assert logic.flag_for(None, 150.0, 80.0) == (None, None)


# ---------------------------------------------------------------------------
# Gain/loss + totals
# ---------------------------------------------------------------------------
def test_enrich_computes_gain_loss_both_directions():
    rows = logic.enrich([_holding()], {"AAPL": 130.0})
    r = rows[0]
    assert r["gain_dollars"] == pytest.approx(300.0)      # (130-100)*10
    assert r["gain_pct"] == pytest.approx(0.30)
    assert r["market_value"] == pytest.approx(1300.0)
    loser = logic.enrich([_holding()], {"AAPL": 90.0})[0]
    assert loser["gain_dollars"] == pytest.approx(-100.0)
    assert loser["flag"] == "HOLD"


def test_enrich_handles_missing_quote_gracefully():
    r = logic.enrich([_holding()], {})[0]
    assert r["current_price"] is None
    assert r["gain_dollars"] is None and r["flag"] is None


def test_totals_carry_unpriced_at_cost_and_count_priced():
    rows = logic.enrich(
        [_holding(id="a"), _holding(id="b", ticker="MSFT", name="Microsoft")],
        {"AAPL": 130.0},   # MSFT unpriced
    )
    t = logic.totals(rows)
    assert t["total_cost"] == pytest.approx(2000.0)
    assert t["total_value"] == pytest.approx(1300.0 + 1000.0)  # MSFT at cost
    assert t["total_gain_dollars"] == pytest.approx(300.0)
    assert t["n_priced"] == 1 and t["n_holdings"] == 2


def test_payload_shape():
    p = logic.payload({"holdings": [_holding()], "quotes": {"AAPL": 160.0},
                       "last_refreshed": "2026-07-14T10:00:00"})
    assert p["holdings"][0]["flag"] == "SELL"
    assert p["totals"]["n_holdings"] == 1
    assert p["last_refreshed"] == "2026-07-14T10:00:00"


# ---------------------------------------------------------------------------
# Watch-only rows + risk enrichment (v2)
# ---------------------------------------------------------------------------
def test_watch_only_rows_use_alert_watch_flags():
    assert logic.flag_for(120.0, 150.0, 80.0, watch_only=True) == ("WATCH", None)
    assert logic.flag_for(151.0, 150.0, None, watch_only=True) == ("ALERT", "target hit")
    assert logic.flag_for(79.0, 150.0, 80.0, watch_only=True) == ("ALERT", "stop-loss hit")


def test_watch_only_holding_has_no_pnl_and_no_risk_dollars():
    r = logic.enrich([_holding(qty=0, buy_price=0)],
                     {"AAPL": {"price": 130.0, "atr": 2.0, "vol_ann": 0.25}})[0]
    assert r["watch_only"] is True
    assert r["gain_dollars"] is None and r["dollars_at_risk"] is None
    assert r["flag"] == "WATCH"


def test_risk_level_buckets():
    assert logic.risk_level(0.10) == "low"
    assert logic.risk_level(0.25) == "medium"
    assert logic.risk_level(0.50) == "high"
    assert logic.risk_level(None) is None


def test_suggested_stop_used_when_none_set_and_marked():
    r = logic.enrich([_holding(stop_price=None)],
                     {"AAPL": {"price": 130.0, "atr": 2.0}})[0]
    assert r["stop_is_suggested"] is True
    assert r["effective_stop"] == pytest.approx(130.0 - logic.SUGGESTED_STOP_ATR * 2.0)
    # A user-set stop always wins and is not marked suggested.
    r2 = logic.enrich([_holding(stop_price=100.0)],
                      {"AAPL": {"price": 130.0, "atr": 2.0}})[0]
    assert r2["stop_is_suggested"] is False and r2["effective_stop"] == 100.0


def test_dollars_at_risk_math_and_floor():
    # 10 shares, price 130, stop 100 -> 300 at risk.
    r = logic.enrich([_holding(stop_price=100.0)],
                     {"AAPL": {"price": 130.0}})[0]
    assert r["dollars_at_risk"] == pytest.approx(300.0)
    assert r["stop_distance_pct"] == pytest.approx(30.0 / 130.0)
    # Price already through the stop -> at-risk floors at zero (flag says SELL).
    r2 = logic.enrich([_holding(stop_price=100.0)],
                      {"AAPL": {"price": 95.0}})[0]
    assert r2["dollars_at_risk"] == pytest.approx(0.0)
    assert r2["flag"] == "SELL"


def test_totals_aggregate_at_risk_and_watch_counts():
    rows = logic.enrich(
        [_holding(id="a", stop_price=90.0),
         _holding(id="b", ticker="MSFT", name="Microsoft", qty=0, buy_price=0)],
        {"AAPL": {"price": 100.0}, "MSFT": {"price": 400.0}},
    )
    t = logic.totals(rows)
    assert t["n_owned"] == 1 and t["n_watch"] == 1
    assert t["total_at_risk"] == pytest.approx(100.0)   # 10 * (100-90)
    assert t["at_risk_pct"] == pytest.approx(100.0 / 1000.0)


def test_day_change_passthrough_and_v1_float_quote_tolerated():
    r = logic.enrich([_holding()], {"AAPL": {"price": 130.0, "day_change_pct": 0.012}})[0]
    assert r["day_change_pct"] == pytest.approx(0.012)
    legacy = logic.enrich([_holding()], {"AAPL": 130.0})[0]   # v1 bare float
    assert legacy["current_price"] == pytest.approx(130.0)
    assert legacy["risk_level"] is None


def test_store_migrates_v1_float_quotes(tmp_path):
    path = str(tmp_path / "data.json")
    (tmp_path / "data.json").write_text(json.dumps({
        "holdings": [_holding()], "quotes": {"AAPL": 314.86},
        "last_refreshed": "2026-07-14T16:35:43-05:00",
    }), encoding="utf-8")
    data = store.load(path)
    assert data["quotes"]["AAPL"] == {"price": 314.86}


def test_validation_allows_watch_only_but_requires_target():
    assert store.validate_holding(_holding(qty=0, buy_price=0)) is None
    assert store.validate_holding(_holding(qty=None, buy_price=None)) is None
    assert "target_price" in store.validate_holding(
        _holding(qty=0, buy_price=0, target_price=None))
    assert "qty" in store.validate_holding(_holding(qty=-5))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_validate_rejects_bad_input_and_accepts_optional_stop():
    assert store.validate_holding(_holding()) is None
    assert store.validate_holding(_holding(stop_price=None)) is None
    assert "ticker" in store.validate_holding(_holding(ticker="  "))
    assert "qty" in store.validate_holding(_holding(qty="ten"))
    assert "buy_price" in store.validate_holding(_holding(buy_price=-5))
    assert "target_price" in store.validate_holding(_holding(target_price=None))


def test_clean_holding_normalises_ticker_and_assigns_id():
    c = store.clean_holding(_holding(id=None, ticker=" aapl "))
    assert c["ticker"] == "AAPL"
    assert c["id"]


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def test_save_load_round_trip(tmp_path):
    path = str(tmp_path / "data.json")
    doc = {"holdings": [_holding()], "quotes": {"AAPL": {"price": 123.45, "atr": 2.0}},
           "last_refreshed": "2026-07-14T09:00:00"}
    store.save(doc, path)
    assert store.load(path) == doc


def test_load_missing_or_corrupt_file_yields_empty_portfolio(tmp_path):
    missing = str(tmp_path / "nope.json")
    assert store.load(missing)["holdings"] == []
    corrupt = tmp_path / "bad.json"
    corrupt.write_text("{not json", encoding="utf-8")
    assert store.load(str(corrupt))["holdings"] == []


def test_save_is_atomic_no_temp_left_behind(tmp_path):
    path = str(tmp_path / "data.json")
    store.save({"holdings": [], "quotes": {}, "last_refreshed": None}, path)
    leftovers = [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    assert leftovers == []
    assert json.loads((tmp_path / "data.json").read_text())["holdings"] == []
