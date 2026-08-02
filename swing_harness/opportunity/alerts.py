"""Threshold alerts with risk fields, invalidation conditions, dedupe, and staleness.

An alert is the scanner saying "this setup crossed the score threshold today" — with
the catalyst, its source and confirmed/rumored/speculative label, the technical
levels, a suggested stop/size/target from the existing risk stack, the conditions
that would invalidate the signal, and a confidence tier. It is a research signal:
the payload carries the non-goal banner and never claims a stock will rise.

Duplicate/stale protection: a ledger keyed ``ticker::catalyst_type`` suppresses
re-alerts for ``dedupe_days`` trading days (unless the score improved by
``realert_score_gain``), and every alert expires ``stale_after_days`` trading days
after it fires. The ledger + latest scan persist to one JSON document at the project
root (atomic replace, corrupt files recover to empty), shared by the CLI and the
Strategy Desk card.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from .. import config
from ..data.prices import get_prices
from ..risk.exits import initial_stop_price
from ..signals import technicals as ta
from . import scoring
from .catalysts import CONFIRMED, fetch_catalyst_map, synthetic_catalysts
from .features import latest_features, latest_levels


# ---------------------------------------------------------------------------
# The alert object
# ---------------------------------------------------------------------------
@dataclass
class Alert:
    """Everything a reader needs to judge one alert without trusting it."""

    id: str
    ticker: str
    score: float
    confidence: str                 # high | medium | low
    catalyst_type: str              # taxonomy key, or "market" when signal is price-only
    headline: str
    source: str
    published_at: Optional[str]     # ISO date of the catalyst, None for market-only
    speculation: str                # confirmed | rumored | speculative | n/a
    current_price: float
    key_levels: dict                # support/resistance/SMA20/SMA50/52w high/trigger low
    catalyst_window: str            # e.g. "earnings scheduled 2026-07-22" or 1-7d note
    suggested_stop: Optional[float]
    profit_target: Optional[float]
    suggested_weight: float         # fraction of equity (vol-targeted, capped)
    suggested_dollars: float
    exposure_note: str              # portfolio-level caps this suggestion assumes
    downside_risks: list
    invalidation: list
    components: dict                # c_<name> -> value or None (renormalized away)
    explanation: dict               # scoring.explain_score payload
    as_of: str
    created_at: str
    expires_at: str
    sentiment: Optional[float] = None
    banner: str = config.SCANNER_BANNER

    def to_dict(self) -> dict:
        return asdict(self)


def confidence_tier(score: float, credibility: float, speculation: str) -> str:
    """high | medium | low. A speculative or low-credibility catalyst is never high.

    ``high``  : score >= 85 AND tier-1/2 source AND confirmed catalyst.
    ``medium``: score >= 70 (default alert band).
    ``low``   : everything else that still crossed the threshold.
    """
    cred = credibility if np.isfinite(credibility) else 0.0
    if score >= 85.0 and cred >= 0.7 and speculation == CONFIRMED:
        return "high"
    if score >= 70.0:
        return "medium"
    return "low"


# ---------------------------------------------------------------------------
# Persistence (atomic JSON at the project root; corrupt -> empty)
# ---------------------------------------------------------------------------
def _empty_store() -> dict:
    # Freshly constructed every call: a shared module-level dict would leak one
    # caller's ledger mutations into every later "empty" store.
    return {"scan": None, "ledger": {}}


def default_store_path() -> str:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(root, "opportunity_alerts.json")


def load_store(path: Optional[str] = None) -> dict:
    path = path or default_store_path()
    try:
        with open(path, "r") as fh:
            doc = json.load(fh)
        if not isinstance(doc, dict):
            return _empty_store()
        doc.setdefault("scan", None)
        doc.setdefault("ledger", {})
        return doc
    except Exception:
        return _empty_store()


def save_store(doc: Mapping, path: Optional[str] = None) -> None:
    path = path or default_store_path()
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1, default=str)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Dedupe / staleness
# ---------------------------------------------------------------------------
def _dedupe_key(ticker: str, catalyst_type: str) -> str:
    return f"{ticker}::{catalyst_type}"


def _busdays_between(a: pd.Timestamp, b: pd.Timestamp) -> int:
    return int(np.busday_count(np.datetime64(pd.Timestamp(a).date()),
                               np.datetime64(pd.Timestamp(b).date())))


def _busday_offset(a: pd.Timestamp, days: int) -> pd.Timestamp:
    return pd.Timestamp(np.busday_offset(np.datetime64(pd.Timestamp(a).date()),
                                         days, roll="forward"))


def is_duplicate(ledger: Mapping, key: str, score: float, as_of: pd.Timestamp,
                 cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG) -> bool:
    """True when this key alerted within ``dedupe_days`` without enough score gain."""
    prev = ledger.get(key)
    if not prev:
        return False
    try:
        last = pd.Timestamp(prev["last_alerted"])
        last_score = float(prev.get("last_score", 0.0))
    except Exception:
        return False
    if _busdays_between(last, as_of) >= cfg.dedupe_days:
        return False
    return score < last_score + cfg.realert_score_gain


def active_alerts(store: Mapping, as_of: Optional[pd.Timestamp] = None) -> list:
    """The persisted alerts that have not yet passed their expiry date."""
    scan = store.get("scan") or {}
    as_of = pd.Timestamp.now().normalize() if as_of is None else pd.Timestamp(as_of)
    out = []
    for a in scan.get("alerts", []):
        try:
            if pd.Timestamp(a["expires_at"]) >= as_of:
                out.append(a)
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Alert construction
# ---------------------------------------------------------------------------
def _downside_risks(feat_row: pd.Series, summary: Optional[dict],
                    cfg: config.OpportunityCfg) -> list:
    out = []
    rsi = feat_row.get("rsi14")
    if pd.notna(rsi) and rsi >= cfg.rsi_overheat:
        out.append(f"overextended: RSI {rsi:.0f} >= {cfg.rsi_overheat:.0f}")
    gap = feat_row.get("gap_atr")
    if pd.notna(gap) and abs(gap) >= cfg.chase_gap_atr:
        out.append(f"already gapped {gap:+.1f} ATRs — chasing risk / gap-fill risk")
    vr = feat_row.get("vol_ratio")
    if pd.notna(vr) and vr >= cfg.vol_blowout_ratio:
        out.append(f"volatility expanding ({vr:.1f}x its 60d norm) — wider swings both ways")
    if summary:
        best = summary.get("best")
        if best is not None and best.speculation != CONFIRMED:
            out.append(f"catalyst is {best.speculation}, not confirmed — may be denied or fade")
        nxt = summary.get("next_event")
        if nxt is not None:
            out.append(f"binary event risk: {nxt.ctype} scheduled {nxt.when.date()} can gap either way")
        if pd.notna(summary.get("sentiment", np.nan)) and summary["sentiment"] < 0:
            out.append("net headline sentiment is negative")
    else:
        out.append("no news catalyst found — signal is price/volume only")
    out.append("short-horizon signals decay fast; a prior 5-day-horizon variant of this "
               "harness measured negative after costs")
    return out


def _invalidation(levels: Mapping, stop: Optional[float], expires: pd.Timestamp,
                  summary: Optional[dict]) -> list:
    out = []
    low = levels.get("trigger_day_low")
    if low is not None:
        out.append(f"close below trigger-day low {low:.2f}")
    if stop is not None and np.isfinite(stop):
        out.append(f"close below suggested stop {stop:.2f}")
    sup = levels.get("support_20d")
    if sup is not None:
        out.append(f"close below 20d support {sup:.2f}")
    if summary and summary.get("best") is not None and summary["best"].speculation != CONFIRMED:
        out.append("catalyst denied / not confirmed by a credible source")
    out.append(f"no follow-through by {expires.date()} (alert expires)")
    return out


def build_alert(
    ticker: str,
    row: pd.Series,
    feat_row: pd.Series,
    df: pd.DataFrame,
    summary: Optional[dict],
    *,
    as_of: pd.Timestamp,
    equity: float,
    risk_cfg: config.RiskCfg,
    exit_cfg: config.ExitCfg,
    cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG,
) -> Alert:
    """Assemble the full alert payload for one above-threshold name."""
    price = float(df["Close"].iloc[-1])
    atr_last = float(ta.atr(df, exit_cfg.atr_len).iloc[-1])
    vol_ann = ta.realized_vol(df["Close"], risk_cfg.vol_lookback).iloc[-1]
    levels = latest_levels(df)

    stop = initial_stop_price(1.0, price, atr_last, exit_cfg)
    stop = round(stop, 2) if np.isfinite(stop) else None
    target = round(price + exit_cfg.profit_target_atr * atr_last, 2) \
        if exit_cfg.profit_target_atr > 0 and np.isfinite(atr_last) else None

    if pd.notna(vol_ann) and vol_ann > 0:
        weight = float(min(risk_cfg.per_name_target_vol / float(vol_ann), 3.0))
    else:
        weight = 0.0
    weight = min(weight, risk_cfg.max_name_weight)

    best = summary.get("best") if summary else None
    cred = summary.get("credibility", np.nan) if summary else np.nan
    speculation = best.speculation if best is not None else "n/a"
    expires = _busday_offset(as_of, cfg.stale_after_days)
    window = (summary.get("window") if summary else None) \
        or "momentum window: 1-7 trading days (no dated catalyst)"

    components = {}
    for name in scoring.ALL_COMPONENTS:
        v = row.get(f"c_{name}")
        components[name] = round(float(v), 3) if pd.notna(v) else None

    return Alert(
        id=os.urandom(6).hex(),
        ticker=ticker,
        score=round(float(row["score"]), 1),
        confidence=confidence_tier(float(row["score"]), float(cred) if pd.notna(cred) else np.nan,
                                   speculation),
        catalyst_type=best.ctype if best is not None else "market",
        headline=best.headline if best is not None else "price/volume setup (no news catalyst)",
        source=best.source if best is not None else "market data",
        published_at=best.when.date().isoformat() if best is not None else None,
        speculation=speculation,
        current_price=round(price, 2),
        key_levels=levels,
        catalyst_window=window,
        suggested_stop=stop,
        profit_target=target,
        suggested_weight=round(weight, 4),
        suggested_dollars=round(weight * equity, 2),
        exposure_note=(f"assumes caps: {risk_cfg.max_name_weight:.0%} per name, "
                       f"{risk_cfg.max_gross:.1f}x max gross portfolio exposure"),
        downside_risks=_downside_risks(feat_row, summary, cfg),
        invalidation=_invalidation(levels, stop, expires, summary),
        components=components,
        explanation=scoring.explain_score(row, summary, cfg),
        sentiment=round(float(summary["sentiment"]), 2)
            if summary and pd.notna(summary.get("sentiment", np.nan)) else None,
        as_of=as_of.date().isoformat(),
        created_at=pd.Timestamp.now().isoformat(timespec="seconds"),
        expires_at=expires.date().isoformat(),
    )


# ---------------------------------------------------------------------------
# The scan
# ---------------------------------------------------------------------------
def run_scan(
    universe: Iterable[str] = tuple(config.UNIVERSE),
    *,
    offline: bool = False,
    fresh: bool = True,
    period: str = "1y",
    equity: float = 100_000.0,
    threshold: Optional[float] = None,
    include_illiquid: bool = False,
    top: Optional[int] = None,
    profile: config.Profile = config.PROFILES[config.DEFAULT_PROFILE],
    cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG,
    store_path: Optional[str] = None,
    save: bool = True,
    now: Optional[pd.Timestamp] = None,
) -> dict:
    """One full scan: prices -> features -> gate -> catalysts -> score -> alerts.

    Live scans refetch the price history by default (``fresh=True``) because the CSV
    cache never expires — a daily scanner on week-old bars would be silently wrong.
    News is fetched only for the ``news_top_n`` best *market-scored* names to stay
    inside Yahoo's rate limits. Returns the scan document (also persisted to the
    shared store unless ``save=False``): alerts, the full scored table, what was
    skipped and why, and the banner.
    """
    universe = list(dict.fromkeys(universe))
    panel = get_prices(universe, period, offline=offline, cache=offline or not fresh)
    bench = get_prices([config.BENCHMARK], period, offline=offline,
                       cache=offline or not fresh)
    bench_close = bench.get(config.BENCHMARK, pd.DataFrame()).get("Close")

    if not panel:
        return {"error": "no price data", "alerts": [], "banner": config.SCANNER_BANNER}
    as_of = max(df.index[-1] for df in panel.values()) if now is None else pd.Timestamp(now)

    features = latest_features(panel, bench_close)

    # Liquidity / manipulability gate (research honesty: thin names score noisy).
    skipped_illiquid = {}
    if not include_illiquid:
        for t in list(features.index):
            price = float(panel[t]["Close"].iloc[-1])
            dvol = features.loc[t, "dollar_vol_med"]
            if price < cfg.min_price:
                skipped_illiquid[t] = f"price {price:.2f} < {cfg.min_price:.0f}"
            elif pd.notna(dvol) and dvol < cfg.min_median_dollar_volume:
                skipped_illiquid[t] = (f"median dollar volume "
                                       f"{dvol / 1e6:.1f}M < {cfg.min_median_dollar_volume / 1e6:.0f}M")
        features = features.drop(index=list(skipped_illiquid))

    if features.empty:
        return {"as_of": str(as_of.date()), "alerts": [], "table": [],
                "skipped_illiquid": skipped_illiquid, "suppressed": [],
                "banner": config.SCANNER_BANNER}

    # Market-only pre-score decides who earns a (rate-limited) news fetch.
    pre_scored, _ = scoring.score_universe(features, {}, as_of=as_of, cfg=cfg)
    if offline:
        catalyst_map = synthetic_catalysts({t: panel[t] for t in features.index})
    else:
        news_names = list(pre_scored.index[: cfg.news_top_n])
        catalyst_map = fetch_catalyst_map(news_names, offline=offline, now=as_of,
                                          opp_cfg=cfg)

    scored, summaries = scoring.score_universe(features, catalyst_map, as_of=as_of, cfg=cfg)

    threshold = cfg.alert_threshold if threshold is None else float(threshold)
    top = cfg.max_alerts if top is None else int(top)
    store = load_store(store_path)
    ledger = store.get("ledger", {})

    alerts, suppressed = [], []
    for t, row in scored.iterrows():
        if pd.isna(row["score"]) or row["score"] < threshold or len(alerts) >= top:
            continue
        summary = summaries.get(t)
        best = summary.get("best") if summary else None
        key = _dedupe_key(t, best.ctype if best is not None else "market")
        if is_duplicate(ledger, key, float(row["score"]), as_of, cfg):
            suppressed.append({"ticker": t, "key": key,
                               "reason": f"already alerted within {cfg.dedupe_days} trading days"})
            continue
        alert = build_alert(t, row, features.loc[t], panel[t], summary,
                            as_of=as_of, equity=equity,
                            risk_cfg=profile.risk, exit_cfg=profile.exit, cfg=cfg)
        alerts.append(alert)
        ledger[key] = {"last_alerted": as_of.date().isoformat(),
                       "last_score": float(row["score"])}

    table = []
    for t, row in scored.iterrows():
        rec = {"ticker": t, "score": None if pd.isna(row["score"]) else round(float(row["score"]), 1)}
        rec.update({f"c_{n}": (None if pd.isna(row.get(f"c_{n}")) else round(float(row[f"c_{n}"]), 3))
                    for n in scoring.ALL_COMPONENTS})
        rec["penalty"] = None if pd.isna(row.get("penalty")) else round(float(row["penalty"]), 1)
        table.append(rec)

    scan_doc = {
        "as_of": as_of.date().isoformat(),
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "offline": bool(offline),
        "profile": profile.name,
        "threshold": threshold,
        "equity": equity,
        "alerts": [a.to_dict() for a in alerts],
        "table": table,
        "skipped_illiquid": skipped_illiquid,
        "suppressed": suppressed,
        "banner": config.SCANNER_BANNER,
    }
    if save:
        store["scan"] = scan_doc
        store["ledger"] = ledger
        save_store(store, store_path)
    return scan_doc
