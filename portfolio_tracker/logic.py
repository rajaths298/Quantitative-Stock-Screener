"""Portfolio arithmetic, risk enrichment, and the SELL/HOLD rule — one testable place.

All derived numbers (gain/loss, risk stats, flags, totals) are computed here on the
server, and the browser only renders them. That keeps every rule in one testable place
instead of duplicating it in JavaScript, where it would inevitably drift.

Flags are **threshold alerts, not advice**. For an owned position:

* ``SELL``  — current price >= the user's target, OR (a stop is set and current <= stop)
* ``HOLD``  — otherwise

A **watch-only** row (quantity 0 — a name on the list before any purchase) uses the
same thresholds but reads ``ALERT`` / ``WATCH``, since "sell" is meaningless for a
position you don't hold.

Risk fields are descriptive, from the same trailing data as everything else:

* ``vol_ann`` + ``risk_level`` — 20-day annualised volatility, bucketed low (<20%),
  medium (20-35%), high (>35%). A label for how much the name *moves*, not a forecast.
* ``effective_stop`` — the user's stop, or (when none is set) a **suggested** stop
  ``SUGGESTED_STOP_ATR`` ATRs below the current price, marked as suggested. The same
  volatility-scaled unit the swing harness uses: volatile names get wider stops.
* ``dollars_at_risk`` — qty x (price − effective stop): what one adverse move to the
  stop costs, assuming the stop actually fills there (gaps can and do fill worse).
"""

from __future__ import annotations

from typing import Any, Optional

SUGGESTED_STOP_ATR = 2.5   # matches the swing harness's hard-stop unit
RISK_LOW = 0.20            # annualised-vol bucket edges
RISK_HIGH = 0.35


# ---------------------------------------------------------------------------
# Flags
# ---------------------------------------------------------------------------
def flag_for(
    current: Optional[float],
    target: float,
    stop: Optional[float],
    *,
    watch_only: bool = False,
) -> tuple[Optional[str], Optional[str]]:
    """Apply the user's thresholds. Returns ``(flag, reason)``.

    Target is checked first so a simultaneous hit reports the profit-side reason.
    Watch-only rows alert on the same levels but never say "sell".
    """
    if current is None:
        return None, None
    hit_kind = None
    if current >= target:
        hit_kind = "target hit"
    elif stop is not None and current <= stop:
        hit_kind = "stop-loss hit"
    if watch_only:
        return ("ALERT", hit_kind) if hit_kind else ("WATCH", None)
    return ("SELL", hit_kind) if hit_kind else ("HOLD", None)


def risk_level(vol_ann: Optional[float]) -> Optional[str]:
    """Bucket annualised volatility into low / medium / high (None when unknown)."""
    if vol_ann is None:
        return None
    if vol_ann < RISK_LOW:
        return "low"
    if vol_ann < RISK_HIGH:
        return "medium"
    return "high"


# ---------------------------------------------------------------------------
# Enrichment
# ---------------------------------------------------------------------------
def _num(value: Any) -> Optional[float]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f


def enrich(
    holdings: list[dict[str, Any]],
    quotes: dict[str, dict],
) -> list[dict[str, Any]]:
    """Attach price, gain/loss, risk stats, and the flag to every holding."""
    rows: list[dict[str, Any]] = []
    for h in holdings:
        q = quotes.get(h["ticker"]) or {}
        if not isinstance(q, dict):          # tolerate the v1 bare-float quote format
            q = {"price": q}
        current = _num(q.get("price"))
        atr = _num(q.get("atr"))
        vol = _num(q.get("vol_ann"))
        qty = float(h.get("qty") or 0.0)
        buy = float(h.get("buy_price") or 0.0)
        stop = float(h["stop_price"]) if h.get("stop_price") is not None else None
        watch_only = qty == 0.0

        row = dict(h)
        row["watch_only"] = watch_only
        row["current_price"] = current
        row["day_change_pct"] = _num(q.get("day_change_pct"))
        row["vol_ann"] = vol
        row["atr"] = atr
        row["risk_level"] = risk_level(vol)

        # P&L (owned rows with a known price and cost basis only).
        if current is not None and buy > 0 and not watch_only:
            row["gain_dollars"] = (current - buy) * qty
            row["gain_pct"] = current / buy - 1.0
            row["market_value"] = current * qty
        else:
            row["gain_dollars"] = None
            row["gain_pct"] = None
            row["market_value"] = current * qty if (current is not None and qty > 0) else None

        # Effective stop: the user's, else an ATR-scaled suggestion.
        if stop is not None:
            row["effective_stop"] = stop
            row["stop_is_suggested"] = False
        elif current is not None and atr is not None and atr > 0:
            row["effective_stop"] = current - SUGGESTED_STOP_ATR * atr
            row["stop_is_suggested"] = True
        else:
            row["effective_stop"] = None
            row["stop_is_suggested"] = False

        # Dollars at risk to the effective stop (owned rows; floor at zero once the
        # price is already at/below the stop — the flag handles that state).
        eff = row["effective_stop"]
        if current is not None and eff is not None and qty > 0:
            row["stop_distance_pct"] = (current - eff) / current if current > 0 else None
            row["dollars_at_risk"] = max(current - eff, 0.0) * qty
        else:
            row["stop_distance_pct"] = None
            row["dollars_at_risk"] = None

        row["flag"], row["flag_reason"] = flag_for(
            current, float(h["target_price"]), stop, watch_only=watch_only,
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Totals
# ---------------------------------------------------------------------------
def totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Portfolio-level value, gain/loss, and aggregate risk.

    Owned names without a live quote are carried at cost (their buy price) so the
    total stays meaningful; ``n_priced``/``n_holdings`` lets the UI say "12 of 14
    priced". Watch-only rows contribute nothing to value or risk. ``total_at_risk``
    sums each owned position's loss-to-stop — a *scenario* number (every stop hit,
    filled exactly at the stop), not a guarantee of maximum loss.
    """
    cost = 0.0
    value = 0.0
    at_risk = 0.0
    n_priced = 0
    n_owned = 0
    for r in rows:
        qty = float(r.get("qty") or 0.0)
        if qty == 0.0:
            continue
        n_owned += 1
        cost += qty * float(r.get("buy_price") or 0.0)
        if r["current_price"] is not None:
            value += qty * float(r["current_price"])
            n_priced += 1
        else:
            value += qty * float(r.get("buy_price") or 0.0)
        if r.get("dollars_at_risk") is not None:
            at_risk += float(r["dollars_at_risk"])
    gain = value - cost
    return {
        "total_cost": cost,
        "total_value": value,
        "total_gain_dollars": gain,
        "total_gain_pct": (gain / cost) if cost > 0 else None,
        "total_at_risk": at_risk,
        "at_risk_pct": (at_risk / value) if value > 0 else None,
        "n_holdings": len(rows),
        "n_owned": n_owned,
        "n_watch": len(rows) - n_owned,
        "n_priced": n_priced,
    }


def payload(data: dict[str, Any]) -> dict[str, Any]:
    """The full document the UI renders: enriched rows + totals + refresh stamp."""
    rows = enrich(data["holdings"], data.get("quotes", {}))
    return {
        "holdings": rows,
        "totals": totals(rows),
        "last_refreshed": data.get("last_refreshed"),
    }
