"""Honest evaluation of the opportunity score: event study, walk-forward, baselines.

What this measures — and what it cannot:

* The score panel here uses ONLY trailing market features and PIT catalyst proxies
  (:mod:`events`). Live scans additionally see headlines/credibility/sentiment; that
  layer is *unmeasurable historically* (no free point-in-time news archive) and its
  value is therefore an open question, stated as such in the report.
* Execution is lagged one bar (alert at close t -> entry at close t+1), costs use the
  harness cost model, and the false-positive rate has one explicit definition:
  **an alert is a false positive when its 5-day forward benchmark-excess return is
  <= 0, or the 2.5-ATR hard stop is hit first.**
* A seeded random-trigger baseline (same number of alerts, random placement) shows
  whether the score adds anything over chance. If it does not, the report says so —
  the prior weekly-horizon experiment in this workspace measured *negative* after
  costs, and this system inherits that burden of proof.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import pandas as pd

from .. import config
from ..backtest import costs as costmod
from ..backtest import metrics
from ..backtest.validation import (block_bootstrap, bootstrap_ci,
                                   deflated_sharpe_ratio, walk_forward_windows)
from ..data.prices import close_panel
from ..signals import technicals as ta
from . import events, features, scoring


# ---------------------------------------------------------------------------
# Triggers
# ---------------------------------------------------------------------------
def find_triggers(
    score: pd.DataFrame,
    threshold: float,
    dedupe_days: int = config.OPPORTUNITY_CFG.dedupe_days,
) -> pd.DataFrame:
    """Alert triggers from a historical score panel, deduped like the live scanner.

    Returns one row per trigger: ``date, ticker, score``; per ticker, a new trigger
    must be at least ``dedupe_days`` trading days after the previous one.
    """
    rows = []
    for ticker in score.columns:
        s = score[ticker]
        hot = s[s >= threshold]
        last_pos = -10**9
        for d, v in hot.items():
            pos = int(score.index.get_loc(d))
            if pos - last_pos < dedupe_days:
                continue
            rows.append((d, ticker, float(v)))
            last_pos = pos
    return pd.DataFrame(rows, columns=["date", "ticker", "score"])


# ---------------------------------------------------------------------------
# Event study
# ---------------------------------------------------------------------------
def event_study(
    panel: Mapping[str, pd.DataFrame],
    bench_close: pd.Series,
    triggers: pd.DataFrame,
    proxy: Optional[pd.DataFrame] = None,
    *,
    cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG,
    cost_cfg: config.CostCfg = config.COST_CFG,
    stop_atr: float = config.EXIT_CFG.hard_stop_atr,
    atr_map: Optional[Mapping[str, pd.Series]] = None,
) -> pd.DataFrame:
    """Per-trigger forward outcomes with a 1-bar execution lag.

    For each trigger at close *t*: entry at close *t+1*; gross and benchmark-excess
    returns to *t+1+h* for each horizon; whether the ``stop_atr``-ATR hard stop
    (set from the trigger-day ATR) was touched intraday within 5 days; and the
    false-positive flag per the module-docstring definition. ``net_excess_5d``
    subtracts a full round trip of commission+slippage. ``atr_map`` lets repeated
    callers (the random baseline) reuse precomputed ATR series.
    """
    close = close_panel(panel)
    bench = bench_close.reindex(close.index).ffill()
    roundtrip = 2.0 * (cost_cfg.commission_bps + cost_cfg.slippage_bps) / 1e4
    if atr_map is None:
        atr_map = {t: ta.atr(df) for t, df in panel.items()}

    out = []
    for _, trig in triggers.iterrows():
        d, ticker = trig["date"], trig["ticker"]
        df = panel[ticker]
        idx = df.index
        if d not in idx:
            continue
        t = int(idx.get_loc(d))
        e = t + 1  # execution lag: enter at the NEXT close
        if e >= len(idx):
            continue
        entry_price = float(df["Close"].iloc[e])
        atr_t = float(atr_map[ticker].iloc[t])
        stop_price = entry_price - stop_atr * atr_t if np.isfinite(atr_t) and atr_t > 0 else np.nan

        rec = {"date": d, "ticker": ticker, "score": float(trig["score"]),
               "entry_date": idx[e], "entry_price": entry_price,
               "event_driven": bool(proxy is not None and d in proxy.index
                                    and float(proxy.loc[d, ticker]) > 0)}
        for h in cfg.horizons:
            if e + h >= len(idx):
                rec[f"ret_{h}d"] = np.nan
                rec[f"excess_{h}d"] = np.nan
                continue
            r = float(df["Close"].iloc[e + h]) / entry_price - 1.0
            b_now = bench.reindex([idx[e]]).iloc[0]
            b_fut = bench.reindex([idx[e + h]]).iloc[0]
            b = float(b_fut) / float(b_now) - 1.0 if pd.notna(b_now) and pd.notna(b_fut) else np.nan
            rec[f"ret_{h}d"] = r
            rec[f"excess_{h}d"] = r - b if pd.notna(b) else np.nan

        h5 = min(5, len(idx) - 1 - e)
        lows = df["Low"].iloc[e + 1 : e + 1 + h5]
        rec["stop_hit_5d"] = bool(np.isfinite(stop_price) and len(lows)
                                  and float(lows.min()) <= stop_price)
        ex5 = rec.get("excess_5d")
        rec["false_positive"] = bool(
            (pd.notna(ex5) and ex5 <= 0.0) or rec["stop_hit_5d"]) if pd.notna(ex5) or rec["stop_hit_5d"] else np.nan
        rec["net_excess_5d"] = ex5 - roundtrip if pd.notna(ex5) else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def study_summary(study: pd.DataFrame,
                  cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG) -> dict:
    """Aggregate the event study into the reported table (per horizon + FP splits)."""
    out: dict = {"n_alerts": int(len(study))}
    if study.empty:
        return out
    for h in cfg.horizons:
        ex = study[f"excess_{h}d"].dropna()
        out[f"win_rate_{h}d"] = float((ex > 0).mean()) if len(ex) else float("nan")
        out[f"avg_excess_{h}d"] = float(ex.mean()) if len(ex) else float("nan")
        out[f"median_excess_{h}d"] = float(ex.median()) if len(ex) else float("nan")
    net = study["net_excess_5d"].dropna()
    out["avg_net_excess_5d"] = float(net.mean()) if len(net) else float("nan")
    fp = study["false_positive"].dropna()
    out["false_positive_rate"] = float(fp.mean()) if len(fp) else float("nan")
    out["stop_hit_rate_5d"] = float(study["stop_hit_5d"].mean())

    for label, seg in (("event_driven", study[study["event_driven"]]),
                       ("market_only", study[~study["event_driven"]])):
        ex = seg["excess_5d"].dropna() if len(seg) else pd.Series(dtype=float)
        out[f"{label}_n"] = int(len(seg))
        out[f"{label}_avg_excess_5d"] = float(ex.mean()) if len(ex) else float("nan")
        fp_seg = seg["false_positive"].dropna() if len(seg) else pd.Series(dtype=float)
        out[f"{label}_fp_rate"] = float(fp_seg.mean()) if len(fp_seg) else float("nan")
    return out


# ---------------------------------------------------------------------------
# Random-trigger baseline (does the score beat chance?)
# ---------------------------------------------------------------------------
def random_baseline(
    panel: Mapping[str, pd.DataFrame],
    bench_close: pd.Series,
    score: pd.DataFrame,
    n_triggers: int,
    *,
    n_boot: int = 200,
    seed: int = 0,
    cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG,
    cost_cfg: config.CostCfg = config.COST_CFG,
) -> dict:
    """Distribution of avg 5d excess for ``n_triggers`` randomly placed alerts.

    Placement is uniform over cells where the score is defined (same warm-up, same
    names), seeded and deterministic. The scanner only earns credibility if its avg
    excess sits above this distribution's central mass.
    """
    valid = score.stack().dropna()
    if valid.empty or n_triggers == 0:
        return {"n_boot": 0}
    rng = np.random.default_rng(seed)
    cells = valid.index.to_list()
    atr_map = {t: ta.atr(df) for t, df in panel.items()}
    means, wins = [], []
    for _ in range(n_boot):
        pick = rng.choice(len(cells), size=min(n_triggers, len(cells)), replace=False)
        trigs = pd.DataFrame(
            [(cells[i][0], cells[i][1], float(valid.iloc[i])) for i in pick],
            columns=["date", "ticker", "score"])
        study = event_study(panel, bench_close, trigs, None, cfg=cfg, cost_cfg=cost_cfg,
                            atr_map=atr_map)
        ex = study["excess_5d"].dropna() if len(study) else pd.Series(dtype=float)
        if len(ex):
            means.append(float(ex.mean()))
            wins.append(float((ex > 0).mean()))
    if not means:
        return {"n_boot": 0}
    means_s = pd.Series(means)
    return {
        "n_boot": len(means),
        "avg_excess_5d_mean": float(means_s.mean()),
        "avg_excess_5d_p05": float(means_s.quantile(0.05)),
        "avg_excess_5d_p95": float(means_s.quantile(0.95)),
        "win_rate_5d_mean": float(np.mean(wins)),
    }


# ---------------------------------------------------------------------------
# Walk-forward stability
# ---------------------------------------------------------------------------
def walk_forward_table(
    study: pd.DataFrame,
    index: pd.DatetimeIndex,
    val_cfg: config.ValidationCfg = config.VALIDATION_CFG,
) -> pd.DataFrame:
    """Per out-of-sample window: alert count, 5d win rate, avg 5d excess.

    No parameters are fit per window (weights/thresholds are fixed convention,
    counted in ``n_trials``), so these windows measure *stability* of the
    score->forward-return relation, not out-of-sample selection.
    """
    rows = []
    for _, test in walk_forward_windows(index, val_cfg):
        seg = study[(study["date"] >= test[0]) & (study["date"] <= test[-1])] \
            if len(study) else study
        ex = seg["excess_5d"].dropna() if len(seg) else pd.Series(dtype=float)
        rows.append({
            "test_start": test[0].date(), "test_end": test[-1].date(),
            "n_alerts": int(len(seg)),
            "win_rate_5d": float((ex > 0).mean()) if len(ex) else float("nan"),
            "avg_excess_5d": float(ex.mean()) if len(ex) else float("nan"),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tradable simulation (portfolio of alerts, costs inside the stream)
# ---------------------------------------------------------------------------
def portfolio_sim(
    panel: Mapping[str, pd.DataFrame],
    score: pd.DataFrame,
    *,
    threshold: float,
    horizon: int = 5,
    max_name_weight: float = 0.20,
    cost_cfg: config.CostCfg = config.COST_CFG,
) -> tuple:
    """Daily returns of holding every above-threshold name for ``horizon`` days.

    Equal weight across active names (capped per name; excess stays in cash),
    weights decided at close t are in force from t+1 (1-bar lag), transaction costs
    charged on every weight change via the harness cost model. Long-only.
    Returns ``(net daily returns, weights-in-force)``.
    """
    close = close_panel(panel).reindex(score.index)
    sig = (score >= threshold).astype(float)
    held = sig.rolling(horizon, min_periods=1).max()
    n_active = held.sum(axis=1)
    weights = held.div(n_active.replace(0.0, np.nan), axis=0).fillna(0.0)
    weights = weights.clip(upper=max_name_weight)

    w_force = weights.shift(1).fillna(0.0)
    rets = close.pct_change(fill_method=None).fillna(0.0)
    gross = (w_force * rets).sum(axis=1)
    net = gross - costmod.transaction_costs(w_force, cost_cfg)
    return net, w_force


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_scan_backtest(
    panel: Mapping[str, pd.DataFrame],
    bench_close: pd.Series,
    *,
    offline: bool = False,
    threshold: Optional[float] = None,
    horizon: int = 5,
    cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG,
    cost_cfg: config.CostCfg = config.COST_CFG,
    val_cfg: config.ValidationCfg = config.VALIDATION_CFG,
    seed: int = 0,
) -> dict:
    """Full evaluation: score history -> triggers -> event study -> baselines.

    Returns a dict of frames/dicts for the CLI to render: ``study`` (per-trigger),
    ``summary`` (win rate / avg+median excess per horizon / FP rate / net),
    ``baseline`` (random-trigger distribution), ``walk_forward`` (per-window
    stability), ``portfolio`` (after-cost tradable sim + DSR headline),
    ``benchmark`` (SPY buy-and-hold), and ``bootstrap`` CIs.
    """
    threshold = cfg.alert_threshold if threshold is None else float(threshold)
    panels = features.feature_panels(panel, bench_close)
    proxy = events.catalyst_proxy_panel(panel, offline=offline, cfg=cfg)
    score = scoring.score_panel(panels, proxy, cfg)

    triggers = find_triggers(score, threshold, cfg.dedupe_days)
    study = event_study(panel, bench_close, triggers, proxy, cfg=cfg, cost_cfg=cost_cfg)
    summary = study_summary(study, cfg)
    baseline = random_baseline(panel, bench_close, score, len(study),
                               n_boot=100 if len(study) else 0, seed=seed,
                               cfg=cfg, cost_cfg=cost_cfg)
    wf = walk_forward_table(study, score.index, val_cfg)

    net, w_force = portfolio_sim(panel, score, threshold=threshold, horizon=horizon,
                                 cost_cfg=cost_cfg)
    turnover_ann = float(w_force.diff().abs().sum(axis=1).mean() * 252.0)
    port_stats = metrics.summary(
        net, turnover=turnover_ann,
        extra={"deflated_sharpe": deflated_sharpe_ratio(net, val_cfg.n_trials)})
    boot = block_bootstrap(net, n_boot=min(val_cfg.n_bootstrap, 500), seed=seed)

    bench_ret = bench_close.reindex(score.index).ffill().pct_change(fill_method=None).fillna(0.0)
    bench_stats = metrics.summary(bench_ret)

    return {
        "threshold": threshold,
        "horizon": horizon,
        "n_triggers": int(len(study)),
        "study": study,
        "summary": summary,
        "baseline": baseline,
        "walk_forward": wf,
        "portfolio": port_stats,
        "portfolio_returns": net,
        "benchmark": bench_stats,
        "bootstrap_cagr_ci": bootstrap_ci(boot["cagr"]) if len(boot) else (float("nan"),) * 2,
        "bootstrap_mdd_ci": bootstrap_ci(boot["max_drawdown"]) if len(boot) else (float("nan"),) * 2,
        "banner": config.SCANNER_BANNER,
    }
