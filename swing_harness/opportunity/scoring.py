"""The 0-100 opportunity score: normalization, weighting, penalties, explanations.

Each component is normalized to [0, 1] (cross-sectional winsorized z-scores squashed
through a logistic for the relative features; natural [0, 1] constructions elsewhere),
combined with the ``OpportunityCfg`` weights **renormalized per name over the
components that actually have data** (the quant_screener composite convention: a name
with no news competes on its market components, it is not zero-filled), scaled to 100,
and reduced by capped risk penalties.

Two entry points with one construction:

* :func:`score_universe` — live: today's features + real catalysts.
* :func:`score_panel`    — backtest: the full history, where the catalyst component is
  the PIT proxy panel and the credibility/sentiment components are *absent by design*
  (no point-in-time headline archive exists) and renormalize away.

The score ranks setups. It is not a probability, not a forecast, and the explanation
payload never phrases it as one.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import pandas as pd

from .. import config
from .catalysts import SPECULATION_MULT, TYPE_BASE_WEIGHT

MARKET_COMPONENTS = ("momentum", "volume", "technical")
NEWS_COMPONENTS = ("catalyst", "credibility", "sentiment", "timing")
ALL_COMPONENTS = MARKET_COMPONENTS + NEWS_COMPONENTS


# ---------------------------------------------------------------------------
# Normalization primitives
# ---------------------------------------------------------------------------
def winsorized_z(frame: pd.DataFrame, sigma: float = 3.0) -> pd.DataFrame:
    """Cross-sectional z-score per date row, clipped to +/- sigma.

    Population std (ddof=0) over the names available that day; a row with no
    dispersion scores neutral 0 rather than exploding.
    """
    mean = frame.mean(axis=1)
    std = frame.std(axis=1, ddof=0).replace(0.0, np.nan)
    z = frame.sub(mean, axis=0).div(std, axis=0)
    return z.clip(-sigma, sigma).where(frame.notna())


def squash(z):
    """Logistic map of a (winsorized) z-score into [0, 1]; 0 -> 0.5."""
    return 1.0 / (1.0 + np.exp(-z))


def _composite(components: Mapping[str, pd.DataFrame], weights: Mapping[str, float]):
    """Weighted mean over the components available per cell (weight renormalized)."""
    num = None
    den = None
    for name, comp in components.items():
        w = weights[name]
        term = comp.fillna(0.0) * w
        mask = comp.notna().astype(float) * w
        num = term if num is None else num + term
        den = mask if den is None else den + mask
    return num / den.replace(0.0, np.nan)


# ---------------------------------------------------------------------------
# Component constructions shared by live + backtest
# ---------------------------------------------------------------------------
def _momentum_component(panels: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    parts = [squash(winsorized_z(panels[k])) for k in
             ("mom_5d", "mom_20d", "rel_20d", "sector_rel_20d") if k in panels]
    stacked = pd.concat(parts, axis=0).groupby(level=0).mean()
    return stacked.reindex(panels["mom_5d"].index)


def _volume_component(volume_z: pd.DataFrame) -> pd.DataFrame:
    return (volume_z / 3.0).clip(0.0, 1.0).where(volume_z.notna())


def _technical_component(panels: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    breakout = ((panels["pct_52w_high"] - 0.90) / 0.10).clip(0.0, 1.0)
    channel = panels["donchian_pos"].clip(0.0, 1.0)
    trend = (panels["above_sma20"] + panels["above_sma50"]) / 2.0
    stacked = pd.concat([breakout, channel, trend], axis=0).groupby(level=0).mean()
    return stacked.reindex(panels["pct_52w_high"].index)


def _penalties(panels: Mapping[str, pd.DataFrame],
               cfg: config.OpportunityCfg) -> pd.DataFrame:
    """Risk penalties in score points, capped at ``penalty_cap``. NaN inputs = no penalty."""
    rsi = panels["rsi14"]
    overheat = ((rsi - cfg.rsi_overheat) / (100.0 - cfg.rsi_overheat)).clip(0.0, 1.0) * 10.0
    chase = (panels["gap_atr"].abs() >= cfg.chase_gap_atr).astype(float) * 10.0
    blowout = (panels["vol_ratio"] >= cfg.vol_blowout_ratio).astype(float) * 5.0
    total = overheat.fillna(0.0) + chase.fillna(0.0) + blowout.fillna(0.0)
    return total.clip(upper=cfg.penalty_cap)


# ---------------------------------------------------------------------------
# Live catalysts -> per-ticker component summary
# ---------------------------------------------------------------------------
def summarize_catalysts(
    cats: list,
    as_of: pd.Timestamp,
    cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG,
) -> Optional[dict]:
    """Collapse one ticker's catalysts into component values + the best catalyst.

    Strength per catalyst = type base weight x speculation multiplier x exponential
    recency decay (half-life ``catalyst_halflife_days``). Catalysts older than 7
    trading-ish days contribute nothing. Returns ``None`` when there is no usable
    catalyst — the news components then renormalize away.
    """
    as_of = pd.Timestamp(as_of).normalize()
    past, upcoming = [], []
    for c in cats or []:
        if c.upcoming and c.when > as_of:
            upcoming.append(c)
        elif c.when <= as_of and (as_of - c.when).days <= 9:  # ~7 trading days
            past.append(c)
    if not past and not upcoming:
        return None

    strength, best = 0.0, None
    weighted_sent, sent_weight = 0.0, 0.0
    for c in past:
        age = float((as_of - c.when).days)
        decay = 0.5 ** (age / cfg.catalyst_halflife_days)
        s = TYPE_BASE_WEIGHT.get(c.ctype, 0.3) * SPECULATION_MULT.get(c.speculation, 0.3) * decay
        if s > strength:
            strength, best = s, c
        weighted_sent += c.sentiment * decay
        sent_weight += decay

    sentiment = weighted_sent / sent_weight if sent_weight > 0 else np.nan
    recent = [c.sentiment for c in past if (as_of - c.when).days <= 2]
    older = [c.sentiment for c in past if 2 < (as_of - c.when).days <= 9]
    trend = None
    if recent and older:
        delta = float(np.mean(recent)) - float(np.mean(older))
        if abs(delta) > 0.05:
            trend = "improving" if delta > 0 else "declining"

    timing_fresh = 0.5 ** (float((as_of - best.when).days) / cfg.catalyst_halflife_days) \
        if best is not None else 0.0
    timing_sched, window, next_event = timing_fresh, None, None
    if upcoming:
        next_event = min(upcoming, key=lambda c: c.when)
        days_until = max(float((next_event.when - as_of).days), 0.0)
        if days_until <= 10:  # ~7 trading days
            timing_sched = max(timing_sched, 1.0 - max(days_until - 1.0, 0.0) / 10.0)
            window = f"{next_event.ctype} scheduled {next_event.when.date()}"
    if window is None and best is not None:
        age = int((as_of - best.when).days)
        window = f"catalyst {age}d old; typical follow-through window 1-7 trading days"

    return {
        # Strength measures *realized* catalysts; a name with only a scheduled event
        # scores through "timing" instead of being dragged down by a zero here.
        "strength": float(min(strength, 1.0)) if past else np.nan,
        "credibility": float(best.credibility) if best is not None else np.nan,
        "sentiment": sentiment,
        "sentiment_trend": trend,
        "timing": float(min(max(timing_sched, 0.0), 1.0)),
        "best": best if best is not None else next_event,
        "next_event": next_event,
        "window": window,
        "n_catalysts": len(past),
    }


# ---------------------------------------------------------------------------
# Live scoring
# ---------------------------------------------------------------------------
def score_universe(
    features: pd.DataFrame,
    catalyst_map: Mapping[str, list],
    *,
    as_of: pd.Timestamp,
    cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG,
):
    """Score today's universe. Returns ``(scored DataFrame, {ticker: summary})``.

    ``features`` is the :func:`features.latest_features` snapshot (ticker rows). The
    scored frame has ``score``, one ``c_<component>`` column per component (NaN =
    no data, renormalized away), and ``penalty``.
    """
    # Reuse the panel constructions on single-row frames (index = [as_of]).
    row_panels = {k: pd.DataFrame([features[k]], index=[as_of]) for k in features.columns}

    comp: dict = {
        "momentum": _momentum_component(row_panels),
        "volume": _volume_component(row_panels["volume_z"]),
        "technical": _technical_component(row_panels),
    }
    summaries: dict = {}
    news = pd.DataFrame(np.nan, index=[as_of], columns=features.index)
    cred, sent, timing = news.copy(), news.copy(), news.copy()
    for t in features.index:
        s = summarize_catalysts(catalyst_map.get(t, []), as_of, cfg)
        if s is None:
            continue
        summaries[t] = s
        news.loc[as_of, t] = s["strength"]
        cred.loc[as_of, t] = s["credibility"]
        base = s["sentiment"]
        if pd.notna(base):
            nudge = {"improving": 0.1, "declining": -0.1}.get(s["sentiment_trend"], 0.0)
            sent.loc[as_of, t] = float(np.clip((base + 1.0) / 2.0 + nudge, 0.0, 1.0))
        timing.loc[as_of, t] = s["timing"]
    comp.update({"catalyst": news, "credibility": cred, "sentiment": sent, "timing": timing})

    weights = component_weights(cfg)
    composite = _composite(comp, weights)
    penalty = _penalties(row_panels, cfg)
    score = (100.0 * composite - penalty).clip(0.0, 100.0)

    out = pd.DataFrame({"score": score.iloc[0], "penalty": penalty.iloc[0]})
    for name in ALL_COMPONENTS:
        out[f"c_{name}"] = comp[name].iloc[0]
    return out.sort_values("score", ascending=False), summaries


def component_weights(cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG) -> dict:
    return {
        "catalyst": cfg.w_catalyst, "credibility": cfg.w_credibility,
        "momentum": cfg.w_momentum, "volume": cfg.w_volume,
        "sentiment": cfg.w_sentiment, "technical": cfg.w_technical,
        "timing": cfg.w_timing,
    }


# ---------------------------------------------------------------------------
# Backtest scoring (panel; PIT proxies only)
# ---------------------------------------------------------------------------
def score_panel(
    panels: Mapping[str, pd.DataFrame],
    proxy: pd.DataFrame,
    cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG,
) -> pd.DataFrame:
    """Historical ``date x ticker`` scores from trailing features + PIT proxies.

    Credibility and sentiment do not exist historically (no point-in-time headline
    archive) — they are omitted and the remaining weights renormalize, exactly as a
    live name with no news is treated. Timing decays the proxy over the following
    days (a shifted, decayed copy — strictly causal).
    """
    proxy = proxy.reindex(panels["mom_5d"].index).astype(float)
    decayed = None
    for k in range(0, 4):
        term = proxy.shift(k) * (0.5 ** (k / cfg.catalyst_halflife_days))
        decayed = term if decayed is None else np.maximum(decayed, term.fillna(0.0))

    comp = {
        "momentum": _momentum_component(panels),
        "volume": _volume_component(panels["volume_z"]),
        "technical": _technical_component(panels),
        "catalyst": proxy,
        "timing": decayed,
    }
    weights = component_weights(cfg)
    composite = _composite(comp, {k: weights[k] for k in comp})
    penalty = _penalties(panels, cfg)
    return (100.0 * composite - penalty).clip(0.0, 100.0)


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------
def explain_score(row: pd.Series, summary: Optional[dict],
                  cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG) -> dict:
    """One human-readable line per component + penalty, in Strategy.explain style.

    Accounts for the entire score: each component's [0, 1] value and weight, which
    components had no data (and were renormalized away, not zero-filled), and every
    penalty applied. Descriptive of the trailing setup — never a forecast.
    """
    weights = component_weights(cfg)
    labels = {
        "catalyst": "catalyst strength", "credibility": "source credibility",
        "momentum": "momentum / relative strength", "volume": "volume confirmation",
        "sentiment": "news sentiment", "technical": "technical setup",
        "timing": "expected timing",
    }
    out: dict = {}
    missing = []
    for name in ALL_COMPONENTS:
        v = row.get(f"c_{name}")
        if pd.isna(v):
            missing.append(labels[name])
            continue
        line = f"{float(v):.2f} of 1 (weight {weights[name]:.0%})"
        if name == "sentiment" and summary and summary.get("sentiment_trend"):
            line += f", {summary['sentiment_trend']}"
        if name == "credibility" and summary and summary.get("best") is not None:
            line += f" — {summary['best'].source or 'unknown source'}"
        out[labels[name]] = line
    if summary and summary.get("best") is not None:
        best = summary["best"]
        out["driving catalyst"] = (
            f"[{best.ctype}/{best.speculation}] {best.headline[:80]}")
    penalty = row.get("penalty", 0.0)
    if pd.notna(penalty) and penalty > 0:
        out["risk penalty"] = f"-{float(penalty):.0f} pts (overextension/chase/vol-blowout)"
    if missing:
        out["no data (weights renormalized)"] = ", ".join(missing)
    out["score"] = f"{float(row['score']):.0f} / 100 — ranks the setup, not a forecast"
    return out
