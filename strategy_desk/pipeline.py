"""The generate step: run the backtested strategy on current data, emit today's picks.

This is a thin orchestration over swing_harness — the same code path the CLI's
``screen``/``research`` commands use, so what the desk shows is exactly what the
backtest validated:

* ``compute_current_book`` builds today's ensemble book (walk-forward member selection,
  score-over-vol weights, regime gate, profile risk stack).
* The ensemble's **out-of-sample** return stream is summarised (CAGR, Sharpe, Sortino,
  maxDD, hit rate) with the **deflated Sharpe** attached — the honesty headline shown
  at the top of the app.
* The factor screener's price-only rank is cross-referenced per pick, so a pick that
  both systems like is labelled as such.

Generation takes tens of seconds live (it is a full pipeline run), so the server
caches the result per day and the UI shows the cached picks instantly on open.
"""

from __future__ import annotations

import datetime as _dt
import math
from typing import Optional

import numpy as np

from swing_harness import config as scfg
from swing_harness.backtest import ensemble as sensemble
from swing_harness.backtest import metrics, validation
from swing_harness.data import prices as sprices
from swing_harness.risk import exits as rexits
from swing_harness.run import book_from_results, run_all_strategies
from swing_harness.signals import technicals as ta
from swing_harness.strategies import REGISTRY

# The desk defaults to the profile with the best measured OOS numbers. Weekly was
# tried as the default and MEASURED WORSE on the live 10y A/B (ensemble CAGR -6.2%,
# DSR 0.00 vs aggressive +5-7%): 5-day exits truncate edges that unfold over 2-4
# weeks while paying 2-3x the friction. Weekly remains selectable in the UI.
DESK_DEFAULT_PROFILE = "aggressive"


def _factor_ranks(offline: bool, cache: bool) -> dict[str, float]:
    """Best-effort price-factor rank percentile per ticker from quant_screener.

    Price factors only (point-in-time honest) and fully optional: any failure returns
    an empty map and the desk simply shows no cross-reference.
    """
    try:
        from quant_screener import config as qcfg
        from quant_screener import screener as qscreen

        ranked = qscreen.run_screen(qcfg.UNIVERSE, period="2y", offline=offline,
                                    cache=cache, with_fundamentals=False)
        if ranked.empty:
            return {}
        return {t: float(r) for t, r in ranked["rank_pct"].items() if np.isfinite(r)}
    except Exception:
        return {}


def generate(
    profile_name: Optional[str] = None,
    equity: float = 100_000.0,
    *,
    offline: bool = False,
    period: str = "10y",
    fresh: bool = True,
) -> dict:
    """Run the strategy and return the full picks payload (also cached by the server).

    Returns a dict with ``as_of`` (last bar date), ``stats`` (OOS backtest summary incl.
    deflated Sharpe), and ``rows`` — one per name in today's ensemble book, carrying
    weight, sizing, ATR stop, volatility bucket, backing strategies, and the factor
    screen's rank when available.
    """
    profile_name = profile_name or DESK_DEFAULT_PROFILE
    profile = scfg.PROFILES[profile_name]

    # A daily desk must see today's bars: bypass the never-expiring CLI price cache
    # when ``fresh`` (still writes through, so a failed retry can fall back to it).
    cache = not fresh
    panel = sprices.get_prices(scfg.UNIVERSE, period, offline=offline, cache=cache)
    bench = sprices.get_prices([scfg.BENCHMARK], period, offline=offline, cache=cache)
    bench_close = bench[scfg.BENCHMARK]["Close"] if scfg.BENCHMARK in bench else None
    if len(panel) < 3:
        raise RuntimeError("not enough price data to generate picks")

    # Run the strategies once, keeping per-strategy results for the evidence cards.
    strat_returns, results = run_all_strategies(panel, profile, bench_close)
    ens = sensemble.walk_forward_ensemble(
        strat_returns,
        target_vol=profile.risk.portfolio_target_vol,
        scale_cap=profile.risk.vol_scale_cap,
    )
    book, contributors = book_from_results(results, ens)

    # OOS backtest summary of the exact configuration producing these picks.
    oos = ens.oos_returns
    stats = metrics.summary(oos, extra={
        "deflated_sharpe": validation.deflated_sharpe_ratio(
            oos, scfg.VALIDATION_CFG.n_trials),
    })
    spy = None
    if bench_close is not None and len(oos):
        spy_r = bench_close.pct_change(fill_method=None).reindex(oos.index).dropna()
        spy = metrics.summary(spy_r)

    # Historical stats per strategy over the SAME OOS window — the "data backup"
    # behind every evidence card. Evidence about past behavior, never a forecast.
    strategy_stats: dict[str, dict] = {}
    for key, res in results.items():
        oos_r = res.returns.reindex(oos.index).dropna() if len(oos) else res.returns
        s = metrics.summary(oos_r, turnover=res.turnover_annual,
                            avg_holding_days=res.avg_holding_days)
        s["deflated_sharpe"] = validation.deflated_sharpe_ratio(
            oos_r, scfg.VALIDATION_CFG.n_trials)
        strategy_stats[key] = {k: (None if (isinstance(v, float) and not math.isfinite(v)) else v)
                               for k, v in s.items()}

    # Explainers, instantiated with the profile's overrides so the thresholds shown
    # are the ones that actually fired.
    explainers = {key: cls(params=profile.strategy_overrides.get(key))
                  for key, cls in REGISTRY.items()}

    factor_ranks = _factor_ranks(offline, cache)

    rows = []
    for ticker, w in sorted(book.items(), key=lambda kv: -abs(kv[1])):
        df = panel.get(ticker)
        if df is None or len(df) < profile.exit.atr_len + 1:
            continue
        close = df["Close"]
        last = float(close.iloc[-1])
        atr = float(ta.atr(df, profile.exit.atr_len).iloc[-1])
        vol = ta.realized_vol(close, 20)
        vol_ann = float(vol.iloc[-1]) if np.isfinite(vol.iloc[-1]) else None
        direction = 1.0 if w > 0 else -1.0
        stop = rexits.initial_stop_price(direction, last, atr, profile.exit)

        # Evidence card: per backing strategy, the trailing conditions with values.
        backing = contributors.get(ticker, [])
        evidence: dict[str, dict] = {}
        for key in backing:
            try:
                conditions = explainers[key].explain(df, panel=panel)
            except Exception:
                conditions = {}
            if conditions:
                evidence[key] = conditions

        rows.append({
            "ticker": ticker,
            "side": "LONG" if w > 0 else "SHORT",
            "weight": round(float(w), 5),
            "last": round(last, 2),
            "atr": round(atr, 3) if np.isfinite(atr) else None,
            "init_stop": round(stop, 2) if np.isfinite(stop) else None,
            "vol_ann": round(vol_ann, 4) if vol_ann is not None else None,
            "strategies": ",".join(backing),
            "factor_rank": round(factor_ranks[ticker], 3) if ticker in factor_ranks else None,
            "suggested_shares": int(abs(w) * equity / last) if last > 0 else 0,
            "evidence": evidence,
        })

    as_of = str(next(iter(panel.values())).index[-1].date())
    return {
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "as_of": as_of,
        "profile": profile_name,
        "target_vol": profile.risk.portfolio_target_vol,
        "equity": float(equity),
        "n_trials": scfg.VALIDATION_CFG.n_trials,
        "members": {m: round(float(ens.final_weights[m]) , 4) for m in ens.final_members},
        "vol_scale": round(float(ens.final_scale), 3),
        "stats": {k: (None if (isinstance(v, float) and not math.isfinite(v)) else v)
                  for k, v in stats.items()},
        "spy_stats": ({k: (None if (isinstance(v, float) and not math.isfinite(v)) else v)
                       for k, v in spy.items()} if spy else None),
        "strategy_stats": strategy_stats,
        "rows": rows,
    }
