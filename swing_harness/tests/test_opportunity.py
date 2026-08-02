"""Opportunity-scanner tests: causality, costs, taxonomy, scoring, alerts, backtest.

Fully offline and deterministic, mirroring the suite's contracts: a future-perturbation
no-look-ahead test (with a has-teeth check), cost monotonicity, and seeded determinism.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from swing_harness import config
from swing_harness.opportunity import alerts as al
from swing_harness.opportunity import backtest as bt
from swing_harness.opportunity import catalysts as cat
from swing_harness.opportunity import events, features, scoring

CFG = config.OPPORTUNITY_CFG


# ---------------------------------------------------------------------------
# Shared helpers / fixtures
# ---------------------------------------------------------------------------
def _perturb_future(panel: dict, cut: pd.Timestamp) -> dict:
    out = {}
    for t, df in panel.items():
        df2 = df.copy()
        future = df2.index > cut
        df2.loc[future, ["Open", "High", "Low", "Close"]] *= 7.7
        df2.loc[future, "Volume"] *= 13.0
        out[t] = df2
    return out


_TEST_SECTORS = {t: ("Alpha" if i % 2 == 0 else "Beta")
                 for i, t in enumerate(["A1", "B2", "C3", "D4", "E5",
                                        "F6", "G7", "H8", "I9", "J10"])}


def _score_history(panel: dict) -> pd.DataFrame:
    bench = next(iter(panel.values()))["Close"]
    panels = features.feature_panels(panel, bench, sectors=_TEST_SECTORS)
    proxy = events.catalyst_proxy_panel(panel, offline=True)
    return scoring.score_panel(panels, proxy)


@pytest.fixture(scope="module")
def small_universe():
    return ["A1", "B2", "C3", "D4", "E5", "F6", "G7", "H8"]


@pytest.fixture(scope="module")
def offline_scan(small_universe, tmp_path_factory):
    """One offline scan against a temp store, shared by the alert-payload tests."""
    store = tmp_path_factory.mktemp("alerts") / "opportunity_alerts.json"
    scan = al.run_scan(universe=small_universe, offline=True, threshold=0.0, top=5,
                       store_path=str(store))
    return scan, str(store)


# ---------------------------------------------------------------------------
# No-look-ahead (the critical contract)
# ---------------------------------------------------------------------------
def test_score_panel_no_lookahead_future_perturbation(panel):
    idx = next(iter(panel.values())).index
    cut = idx[int(len(idx) * 0.7)]

    base = _score_history(panel).loc[:cut]
    pert = _score_history(_perturb_future(panel, cut)).loc[:cut].reindex_like(base)
    pd.testing.assert_frame_equal(base, pert, check_exact=True)


def test_score_lookahead_test_has_teeth(panel):
    """Corrupting a PAST bar must change past scores — the equality above is not vacuous."""
    idx = next(iter(panel.values())).index
    cut = idx[int(len(idx) * 0.7)]
    base = _score_history(panel).loc[:cut]

    tampered = {t: df.copy() for t, df in panel.items()}
    name = next(iter(tampered))
    mid = idx[int(len(idx) * 0.5)]
    tampered[name].loc[:mid, "Close"] *= 1.6

    changed = _score_history(tampered).loc[:cut]
    assert not changed.reindex_like(base).equals(base)


def test_realized_event_panel_is_causal(panel):
    idx = next(iter(panel.values())).index
    cut = idx[int(len(idx) * 0.7)]
    base = events.realized_event_panel(panel).loc[:cut]
    pert = events.realized_event_panel(_perturb_future(panel, cut)).loc[:cut]
    pd.testing.assert_frame_equal(base, pert.reindex_like(base), check_exact=True)


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------
def test_scan_backtest_costs_monotonically_reduce_returns(panel):
    score = _score_history(panel)
    totals = []
    for bps in (0.0, 5.0, 15.0, 40.0):
        cost_cfg = dataclasses.replace(config.COST_CFG, commission_bps=0.0,
                                       slippage_bps=bps)
        net, _ = bt.portfolio_sim(panel, score, threshold=55.0, cost_cfg=cost_cfg)
        totals.append(float(net.sum()))
    assert all(a >= b for a, b in zip(totals, totals[1:]))
    assert totals[0] > totals[-1]  # zero cost strictly beats 40 bps


# ---------------------------------------------------------------------------
# Catalyst taxonomy / credibility / speculation
# ---------------------------------------------------------------------------
def test_classifier_covers_taxonomy_and_speculation_labels():
    cases = {
        "MegaCorp to acquire SmallCo in $5bn takeover": "ma",
        "Q3 earnings beat estimates as revenue tops forecasts": "guidance",  # forecast hits guidance first
        "MegaCorp reports quarterly results, EPS misses estimates": "earnings",
        "MegaCorp raises full-year guidance": "guidance",
        "Analyst upgrades MegaCorp to overweight with new price target": "analyst",
        "FDA approval granted for new therapy": "regulatory",
        "MegaCorp faces lawsuit over alleged fraud": "legal",
        "MegaCorp wins $2bn defense contract": "contract",
        "MegaCorp launches next-gen chip platform": "product",
        "CEO steps down; board names new chief": "executive",
        "Shares of MegaCorp were volatile on Tuesday": "other",
    }
    for text, expected in cases.items():
        assert cat.classify_catalyst(text) == expected, text

    assert cat.speculation_level("MegaCorp reportedly in talks to merge") == cat.RUMORED
    assert cat.speculation_level("MegaCorp could rise on potential wins") == cat.SPECULATIVE
    assert cat.speculation_level("MegaCorp announces record profit") == cat.CONFIRMED
    # Unattributed claims default to speculative — the conservative direction.
    assert cat.speculation_level("A big week ahead for MegaCorp") == cat.SPECULATIVE


def test_unknown_source_defaults_to_low_credibility():
    assert cat.credibility("Reuters") == 1.0
    assert cat.credibility("Barron's") == 0.7
    assert cat.credibility("Some Random Blog") == 0.4
    assert cat.credibility("") == 0.4


def test_parse_news_items_handles_nested_and_legacy_shapes():
    nested = [{"content": {"title": "MegaCorp beats estimates", "pubDate": "2026-07-01T12:00:00Z",
                           "provider": {"displayName": "Reuters"},
                           "canonicalUrl": {"url": "https://x/y"}}}]
    legacy = [{"title": "MegaCorp misses estimates", "publisher": "CNBC",
               "link": "https://a/b", "providerPublishTime": 1751371200}]
    junk = [{"content": {}}, {"nonsense": 1}]
    got = cat.parse_news_items("MC", nested + legacy + junk)
    assert len(got) == 2
    assert got[0].source == "Reuters" and got[0].credibility == 1.0
    assert got[0].sentiment > 0 and got[1].sentiment < 0
    assert got[0].when == pd.Timestamp("2026-07-01")   # normalized to the date
    assert got[1].when == pd.Timestamp("2025-07-01")   # epoch 1751371200 = 2025-07-01Z


def test_synthetic_catalysts_deterministic_and_colocated_with_gap_days(panel):
    a = cat.synthetic_catalysts(panel, seed=11)
    b = cat.synthetic_catalysts(panel, seed=11)
    assert {t: [c.to_dict() for c in v] for t, v in a.items()} \
        == {t: [c.to_dict() for c in v] for t, v in b.items()}

    ticker = next(iter(panel))
    df = panel[ticker]
    gap = (df["Open"] / df["Close"].shift(1) - 1.0).abs()
    dated = [c for c in a[ticker] if not c.upcoming]
    assert dated, "synthetic feed should produce dated events"
    for c in dated:
        assert gap.loc[c.when] > 0.012  # co-located with a genuine synthetic gap day
    # Sign discipline: headline sentiment matches the gap direction.
    signed = (df["Open"] / df["Close"].shift(1) - 1.0)
    for c in dated:
        if c.sentiment != 0.0:
            assert np.sign(c.sentiment) == np.sign(signed.loc[c.when])


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def test_score_bounded_0_100(panel):
    score = _score_history(panel)
    vals = score.stack().dropna()
    assert len(vals) > 1000
    assert float(vals.min()) >= 0.0 and float(vals.max()) <= 100.0


def test_score_renormalizes_when_news_missing(panel):
    bench = next(iter(panel.values()))["Close"]
    feats = features.latest_features(panel, bench, sectors=_TEST_SECTORS)
    as_of = next(iter(panel.values())).index[-1]
    scored, summaries = scoring.score_universe(feats, {}, as_of=as_of)
    assert summaries == {}
    assert scored["c_catalyst"].isna().all()      # no news -> component absent...
    assert scored["score"].notna().any()          # ...but market components still score


def test_speculative_catalyst_scores_below_confirmed(panel):
    bench = next(iter(panel.values()))["Close"]
    feats = features.latest_features(panel, bench, sectors=_TEST_SECTORS)
    as_of = next(iter(panel.values())).index[-1]
    t1, t2 = list(feats.index)[:2]
    mk = lambda t, spec: [cat.make_catalyst(
        t, as_of, "MegaCorp wins approval for breakthrough product", "Reuters",
        ctype="regulatory", speculation=spec)]
    scored, _ = scoring.score_universe(
        feats, {t1: mk(t1, cat.CONFIRMED), t2: mk(t2, cat.SPECULATIVE)}, as_of=as_of)
    assert scored.loc[t1, "c_catalyst"] > scored.loc[t2, "c_catalyst"]


def test_explanation_accounts_for_every_component_and_penalty(panel):
    bench = next(iter(panel.values()))["Close"]
    feats = features.latest_features(panel, bench, sectors=_TEST_SECTORS)
    as_of = next(iter(panel.values())).index[-1]
    t = feats.index[0]
    cmap = {t: [cat.make_catalyst(t, as_of, "MegaCorp beats estimates", "Reuters")]}
    scored, summaries = scoring.score_universe(feats, cmap, as_of=as_of)
    exp = scoring.explain_score(scored.loc[t], summaries.get(t))

    assert "score" in exp and "not a forecast" in exp["score"]
    labeled = {"catalyst strength", "source credibility", "momentum / relative strength",
               "volume confirmation", "news sentiment", "technical setup", "expected timing"}
    present = set(exp) & labeled
    missing_line = exp.get("no data (weights renormalized)", "")
    # Every component is either explained or explicitly listed as missing.
    assert len(present) + len([m for m in labeled if m in missing_line]) == len(labeled)
    if scored.loc[t, "penalty"] > 0:
        assert "risk penalty" in exp


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------
REQUIRED_ALERT_FIELDS = {
    "ticker", "score", "confidence", "catalyst_type", "headline", "source",
    "published_at", "speculation", "current_price", "key_levels", "catalyst_window",
    "suggested_stop", "profit_target", "suggested_weight", "suggested_dollars",
    "exposure_note", "downside_risks", "invalidation", "components", "explanation",
    "as_of", "created_at", "expires_at", "banner",
}


def test_alert_payload_contains_all_required_fields(offline_scan):
    scan, _ = offline_scan
    assert scan["alerts"], "threshold 0 should always fire alerts"
    for a in scan["alerts"]:
        assert REQUIRED_ALERT_FIELDS <= set(a), REQUIRED_ALERT_FIELDS - set(a)
        assert a["speculation"] in ("confirmed", "rumored", "speculative", "n/a")
        assert a["confidence"] in ("high", "medium", "low")
        assert isinstance(a["downside_risks"], list) and a["downside_risks"]
        assert isinstance(a["invalidation"], list) and a["invalidation"]
        assert "advice" in scan["banner"] or "advice" in a["banner"]


def test_dedupe_suppresses_repeat_within_window(offline_scan, small_universe):
    _, store_path = offline_scan
    # Same day, same scores: everything alerted in the fixture scan must now dedupe.
    scan2 = al.run_scan(universe=small_universe, offline=True, threshold=0.0, top=5,
                        store_path=store_path)
    assert scan2["suppressed"], "second same-day scan should suppress duplicates"
    suppressed = {s["ticker"] for s in scan2["suppressed"]}
    assert not any(a["ticker"] in suppressed for a in scan2["alerts"])


def test_realert_allowed_on_score_jump():
    as_of = pd.Timestamp("2026-07-10")
    ledger = {"NVDA::earnings": {"last_alerted": "2026-07-08", "last_score": 70.0}}
    assert al.is_duplicate(ledger, "NVDA::earnings", 75.0, as_of)          # +5 -> suppressed
    assert not al.is_duplicate(ledger, "NVDA::earnings", 81.0, as_of)      # +11 -> re-alert
    assert not al.is_duplicate(ledger, "NVDA::ma", 75.0, as_of)            # new catalyst type
    late = pd.Timestamp("2026-07-20")
    assert not al.is_duplicate(ledger, "NVDA::earnings", 70.0, late)       # window elapsed


def test_stale_alerts_expire():
    store = {"scan": {"alerts": [
        {"ticker": "AAA", "expires_at": "2026-07-20"},
        {"ticker": "BBB", "expires_at": "2026-07-10"},
    ]}, "ledger": {}}
    live = al.active_alerts(store, as_of=pd.Timestamp("2026-07-15"))
    assert [a["ticker"] for a in live] == ["AAA"]


def test_liquidity_gate_excludes_and_flag_overrides(small_universe, tmp_path):
    tight = dataclasses.replace(CFG, min_median_dollar_volume=1e18)
    gated = al.run_scan(universe=small_universe, offline=True, threshold=0.0,
                        cfg=tight, store_path=str(tmp_path / "a.json"))
    assert set(gated["skipped_illiquid"]) == set(small_universe)
    assert gated["alerts"] == []

    open_ = al.run_scan(universe=small_universe, offline=True, threshold=0.0,
                        cfg=tight, include_illiquid=True,
                        store_path=str(tmp_path / "b.json"))
    assert open_["skipped_illiquid"] == {}
    assert open_["alerts"]


def test_ledger_atomic_write_survives_corrupt_file(tmp_path):
    path = tmp_path / "opportunity_alerts.json"
    path.write_text("{ this is not json")
    doc = al.load_store(str(path))
    assert doc == {"scan": None, "ledger": {}}

    doc["ledger"]["X::market"] = {"last_alerted": "2026-07-16", "last_score": 71.0}
    al.save_store(doc, str(path))
    assert json.loads(path.read_text())["ledger"]["X::market"]["last_score"] == 71.0
    assert not (tmp_path / "opportunity_alerts.json.tmp").exists()


# ---------------------------------------------------------------------------
# Backtest mechanics
# ---------------------------------------------------------------------------
def _flat_panel(closes, lows=None):
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range(start="2024-01-02", periods=len(closes), name="Date")
    lows = closes * 0.995 if lows is None else np.asarray(lows, dtype=float)
    df = pd.DataFrame({"Open": closes, "High": closes * 1.005, "Low": lows,
                       "Close": closes, "Volume": np.full(len(closes), 1e6)}, index=idx)
    return {"T": df}, pd.Series(100.0, index=idx)


def test_event_study_entry_lagged_one_bar():
    closes = np.full(60, 100.0)
    closes[41] = 105.0                      # entry bar (t+1)
    closes[42] = 115.5                      # +10% the day after entry
    panel, bench = _flat_panel(closes)
    idx = panel["T"].index
    trigs = pd.DataFrame([(idx[40], "T", 90.0)], columns=["date", "ticker", "score"])

    study = bt.event_study(panel, bench, trigs)
    rec = study.iloc[0]
    assert rec["entry_date"] == idx[41]
    assert rec["entry_price"] == pytest.approx(105.0)   # NOT the trigger-day close
    assert rec["ret_1d"] == pytest.approx(0.10)
    assert rec["excess_1d"] == pytest.approx(0.10)      # flat benchmark


def test_false_positive_definition_on_constructed_series():
    idx_len = 60
    # Winner: +8% by day 5, never near the stop.
    win = np.full(idx_len, 100.0); win[42:] = 108.0
    panel, bench = _flat_panel(win)
    trigs = pd.DataFrame([(panel["T"].index[40], "T", 90.0)],
                         columns=["date", "ticker", "score"])
    assert not bt.event_study(panel, bench, trigs).iloc[0]["false_positive"]

    # Loser: -3% by day 5 -> excess <= 0 -> false positive.
    lose = np.full(idx_len, 100.0); lose[42:] = 97.0
    panel, bench = _flat_panel(lose)
    trigs = pd.DataFrame([(panel["T"].index[40], "T", 90.0)],
                         columns=["date", "ticker", "score"])
    assert bt.event_study(panel, bench, trigs).iloc[0]["false_positive"]

    # Stopped-then-recovered: finishes positive but the stop was hit first -> FP.
    whip = np.full(idx_len, 100.0); whip[44:] = 108.0
    lows = whip * 0.995
    lows[43] = 40.0                                    # intraday plunge through any stop
    panel, bench = _flat_panel(whip, lows)
    trigs = pd.DataFrame([(panel["T"].index[40], "T", 90.0)],
                         columns=["date", "ticker", "score"])
    rec = bt.event_study(panel, bench, trigs).iloc[0]
    assert rec["excess_5d"] > 0 and rec["stop_hit_5d"] and rec["false_positive"]


def test_random_baseline_is_seeded_deterministic(panel):
    sub = {t: panel[t] for t in list(panel)[:3]}
    bench = next(iter(sub.values()))["Close"]
    score = pd.DataFrame(60.0, index=next(iter(sub.values())).index, columns=list(sub))
    a = bt.random_baseline(sub, bench, score, n_triggers=5, n_boot=5, seed=3)
    b = bt.random_baseline(sub, bench, score, n_triggers=5, n_boot=5, seed=3)
    assert a == b and a["n_boot"] == 5


def test_find_triggers_respects_dedupe_window(panel):
    idx = next(iter(panel.values())).index
    score = pd.DataFrame(0.0, index=idx, columns=["T1"])
    score.iloc[100:110] = 90.0            # ten consecutive hot days
    trigs = bt.find_triggers(score, threshold=80.0, dedupe_days=5)
    assert list(trigs["date"]) == [idx[100], idx[105]]
