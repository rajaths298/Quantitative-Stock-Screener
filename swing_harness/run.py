"""CLI: ``research`` | ``backtest`` | ``screen`` | ``ensemble`` | ``scan`` | ``scan-backtest``.

Run as a module::

    python -m swing_harness.run research --offline
    python -m swing_harness.run backtest --strategy donchian_breakout --offline
    python -m swing_harness.run screen --offline
    python -m swing_harness.run ensemble --offline
    python -m swing_harness.run scan --offline            # 1-7 day opportunity alerts
    python -m swing_harness.run scan-backtest --offline   # honest evaluation of the scanner

Every command prints the non-goal banner. Only ``research``/``backtest``/``scan-backtest``
report performance, always with the deflated Sharpe as the headline. Equity/drawdown
"plots" are rendered as ASCII in the terminal — deliberately, to keep dependencies minimal.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from typing import Optional

import numpy as np
import pandas as pd

from . import config
from .backtest import costs as costmod
from .backtest import engine, ensemble, metrics, validation
from .data import prices
from .risk import exits as rexits
from .signals import technicals as ta
from .strategies import REGISTRY

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _banner() -> str:
    line = "=" * 78
    return f"{line}\n{config.NON_GOAL_BANNER}\n{line}"


_PCT = {"cagr", "ann_vol", "max_drawdown", "hit_rate", "avg_win", "avg_loss", "ann_ret"}
_RATIO = {"sharpe", "sortino", "calmar", "deflated_sharpe", "win_loss_ratio"}


def _fmt(key: str, v: float) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    if key in _PCT:
        return f"{v * 100:,.1f}%"
    if key in _RATIO:
        return f"{v:,.2f}"
    if key == "turnover":
        return f"{v:,.1f}x"
    if key in ("avg_holding_days",):
        return f"{v:,.1f}d"
    if key in ("n_days", "n_trades"):
        return f"{int(v):,d}"
    return f"{v:,.3f}"


_ROWS = [
    ("cagr", "CAGR"), ("ann_vol", "Ann. vol"), ("sharpe", "Sharpe"),
    ("sortino", "Sortino"), ("calmar", "Calmar"), ("max_drawdown", "Max drawdown"),
    ("hit_rate", "Hit rate"), ("win_loss_ratio", "Avg win/loss"),
    ("avg_holding_days", "Avg hold"), ("turnover", "Turnover (ann.)"),
    ("deflated_sharpe", "Deflated Sharpe"), ("n_days", "Days"),
]


def _stats_table(stats: dict[str, dict[str, float]]) -> str:
    cols = list(stats.keys())
    rows = {label: {c: _fmt(k, stats[c].get(k, float("nan"))) for c in cols}
            for k, label in _ROWS}
    return pd.DataFrame.from_dict(rows, orient="index")[cols].to_string()


def _ascii_chart(series: pd.Series, title: str, height: int = 10, width: int = 70) -> str:
    """Minimal ASCII line chart — keeps 'plot equity and drawdown' dependency-free."""
    s = series.dropna()
    if len(s) < 2:
        return f"{title}: (insufficient data)"
    step = max(1, len(s) // width)
    vals = s.iloc[::step].to_numpy(dtype=float)
    lo, hi = float(np.min(vals)), float(np.max(vals))
    span = hi - lo if hi > lo else 1.0
    rows = []
    for level in range(height, -1, -1):
        threshold = lo + span * level / height
        line = "".join("█" if v >= threshold else " " for v in vals)
        label = f"{threshold:8.2f} |"
        rows.append(label + line)
    axis = " " * 9 + "+" + "-" * len(vals)
    dates = f"{' ' * 10}{s.index[0].date()}  ->  {s.index[-1].date()}"
    return f"{title}\n" + "\n".join(rows) + f"\n{axis}\n{dates}"


# ---------------------------------------------------------------------------
# Shared pipeline pieces
# ---------------------------------------------------------------------------
def _load_panel(args: argparse.Namespace) -> tuple[dict, dict]:
    """Fetch (universe panel, benchmark panel) honouring --offline/--period."""
    period = args.period
    print(f"\nLoading {len(config.UNIVERSE)} names + {config.BENCHMARK} "
          f"(period={period}{', offline/synthetic' if args.offline else ''}) ...")
    panel = prices.get_prices(config.UNIVERSE, period, offline=args.offline,
                              cache=not args.no_cache)
    bench = prices.get_prices([config.BENCHMARK], period, offline=args.offline,
                              cache=not args.no_cache)
    return panel, bench


def _bench_close(bench: dict) -> Optional[pd.Series]:
    """The benchmark close series (drives the regime gate), or None if unavailable."""
    if config.BENCHMARK in bench and len(bench[config.BENCHMARK]):
        return bench[config.BENCHMARK]["Close"]
    return None


def _profile(args: argparse.Namespace) -> config.Profile:
    return config.PROFILES[getattr(args, "profile", config.DEFAULT_PROFILE)]


def run_all_strategies(
    panel: dict,
    profile: config.Profile,
    benchmark_close: Optional[pd.Series] = None,
) -> tuple[pd.DataFrame, dict[str, engine.BacktestResult]]:
    """Backtest every registered strategy under a risk profile.

    The profile supplies the risk budget, exit posture, per-strategy parameter
    overrides, and (via the benchmark close) the regime gate for gated strategies.
    Public: the strategy desk reuses this to get per-strategy results alongside the
    ensemble.
    """
    results: dict[str, engine.BacktestResult] = {}
    streams: dict[str, pd.Series] = {}
    for key, cls in REGISTRY.items():
        print(f"  running {key} ...", flush=True)
        strategy = cls(params=profile.strategy_overrides.get(key))
        res = engine.run_strategy(
            panel, strategy,
            risk_cfg=profile.risk, exit_cfg=profile.exit,
            benchmark_close=benchmark_close,
        )
        if len(res.returns):
            results[key] = res
            streams[key] = res.returns
    return pd.DataFrame(streams).fillna(0.0), results


_run_all_strategies = run_all_strategies  # backwards-compatible alias


def book_from_results(
    results: dict[str, engine.BacktestResult],
    ens: ensemble.EnsembleResult,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Aggregate today's book from per-strategy latest weights + ensemble weights.

    Includes the ensemble-level vol-target scale, so the book reflects the full risk
    budget. Shared by ``compute_current_book`` and the strategy desk pipeline.
    """
    book: dict[str, float] = {}
    contributors: dict[str, list[str]] = {}
    for m in ens.final_members:
        if m not in results:
            continue
        w_row = results[m].weights.iloc[-1] * float(ens.final_weights[m]) * ens.final_scale
        for ticker, w in w_row.items():
            if abs(w) < 1e-6:
                continue
            book[ticker] = book.get(ticker, 0.0) + float(w)
            contributors.setdefault(ticker, []).append(m)
    return book, contributors


def _oos_slice(returns: pd.Series, oos_index: pd.Index) -> pd.Series:
    return returns.reindex(oos_index).dropna()


# ---------------------------------------------------------------------------
# research
# ---------------------------------------------------------------------------
def cmd_research(args: argparse.Namespace) -> int:
    print(_banner())
    profile = _profile(args)
    panel, bench = _load_panel(args)
    if len(panel) < 3:
        print("Not enough data (try --offline).")
        return 1
    vcfg, ecfg = config.VALIDATION_CFG, config.ENSEMBLE_CFG

    print(f"\nProfile: {profile.name.upper()} — target vol "
          f"{profile.risk.portfolio_target_vol:.0%}, DD guardrail "
          f"{profile.risk.dd_guardrail:.0%}, chandelier {profile.exit.chandelier_atr:g}xATR, "
          f"profit target {'off' if profile.exit.profit_target_atr <= 0 else f'{profile.exit.profit_target_atr:g}xATR'}.")
    print("A higher vol target amplifies losses exactly as much as gains — drawdowns "
          "scale with the budget.")

    print("\n[1/4] Backtesting the strategy library (full sample, costs on) ...")
    strat_returns, results = run_all_strategies(panel, profile, _bench_close(bench))

    print("[2/4] Walk-forward ensemble construction (train -> OOS test windows) ...")
    ens = ensemble.walk_forward_ensemble(
        strat_returns, vcfg, ecfg,
        target_vol=profile.risk.portfolio_target_vol,
        scale_cap=profile.risk.vol_scale_cap,
    )
    oos_idx = ens.oos_returns.index
    if len(oos_idx) < 60:
        print("Sample too short for walk-forward windows; increase --period.")
        return 1

    print("[3/4] Metrics, deflation, bootstrap, regimes ...")
    stats: dict[str, dict[str, float]] = {}
    for key, res in results.items():
        oos_r = _oos_slice(res.returns, oos_idx)
        stats[key] = metrics.summary(
            oos_r,
            turnover=res.turnover_annual,
            avg_holding_days=res.avg_holding_days,
            extra={"deflated_sharpe": validation.deflated_sharpe_ratio(oos_r, vcfg.n_trials)},
        )
    ens_r = ens.oos_returns
    stats["ENSEMBLE"] = metrics.summary(
        ens_r,
        extra={"deflated_sharpe": validation.deflated_sharpe_ratio(ens_r, vcfg.n_trials)},
    )

    # Benchmarks over the same OOS window.
    spy = _oos_slice(engine.buy_and_hold_returns(bench, config.BENCHMARK), oos_idx)
    eqw = _oos_slice(engine.equal_weight_returns(panel), oos_idx)
    if len(spy):
        stats[config.BENCHMARK] = metrics.summary(
            spy, extra={"deflated_sharpe": validation.deflated_sharpe_ratio(spy, 1)})
    stats["equal_weight"] = metrics.summary(
        eqw, extra={"deflated_sharpe": validation.deflated_sharpe_ratio(eqw, 1)})

    print("\n[4/4] Results — every column is the SAME out-of-sample window "
          f"({oos_idx[0].date()} -> {oos_idx[-1].date()}, {len(oos_idx)} days).\n")
    order = sorted(
        (k for k in results), key=lambda k: stats[k].get("sortino", float("nan"))
        if np.isfinite(stats[k].get("sortino", float("nan"))) else -9e9, reverse=True,
    )
    cols = order + ["ENSEMBLE"] + ([config.BENCHMARK] if config.BENCHMARK in stats else []) + ["equal_weight"]
    print(_stats_table({c: stats[c] for c in cols}))

    # Ensemble audit + honesty checks.
    print(f"\nEnsemble members (final window): {ens.final_members or 'none selected'}")
    if len(ens.final_weights):
        print("Weights:", {k: round(v, 3) for k, v in ens.final_weights.items()},
              f"| vol-target scale {ens.final_scale:.2f}x"
              + (" (levered; financing not modelled)" if ens.final_scale > 1.0 else ""))
    boot = validation.block_bootstrap(ens_r, vcfg.n_bootstrap)
    if len(boot):
        c_lo, c_hi = validation.bootstrap_ci(boot["cagr"])
        d_lo, d_hi = validation.bootstrap_ci(boot["max_drawdown"])
        print(f"Bootstrap 90% CI — CAGR: [{c_lo:.1%}, {c_hi:.1%}], "
              f"maxDD: [{d_lo:.1%}, {d_hi:.1%}]  (n={len(boot)})")

    if config.BENCHMARK in bench:
        bench_close = bench[config.BENCHMARK]["Close"]
        print("\nEnsemble by regime (trailing benchmark definitions):")
        print(validation.regime_table(ens_r, bench_close, vcfg).round(2).to_string())

    best_single = max(
        (k for k in results), key=lambda k: stats[k].get("deflated_sharpe", float("nan"))
        if np.isfinite(stats[k].get("deflated_sharpe", float("nan"))) else -9e9,
    )
    ens_dsr = stats["ENSEMBLE"].get("deflated_sharpe", float("nan"))
    best_dsr = stats[best_single].get("deflated_sharpe", float("nan"))
    print("\n" + "-" * 78)
    if np.isfinite(ens_dsr) and np.isfinite(best_dsr) and ens_dsr > best_dsr:
        print(f"Ensemble OOS deflated Sharpe ({ens_dsr:.2f}) beats the best single "
              f"strategy ({best_single}: {best_dsr:.2f}).")
    else:
        print(f"HONEST RESULT: the ensemble's OOS deflated Sharpe ({_fmt('deflated_sharpe', ens_dsr)}) "
              f"does NOT beat the best single strategy ({best_single}: "
              f"{_fmt('deflated_sharpe', best_dsr)}) in this sample.")
    print(f"Deflated Sharpe discounts for ~{vcfg.n_trials} configurations tried and for "
          "skew/fat tails.\nNear 1.0 = convincing; <=0.5 = plausibly overfit.")
    if args.offline:
        print("NOTE: --offline uses SYNTHETIC data; numbers exercise the machinery only.")
    print("Not investment advice. Backtest results are not live results.")
    print("-" * 78)

    if args.plot:
        equity = (1.0 + ens_r).cumprod()
        print("\n" + _ascii_chart(equity, "Ensemble OOS equity (log-ish scale, ASCII)"))
        print("\n" + _ascii_chart(metrics.drawdown_series(equity), "Ensemble OOS drawdown"))
    return 0


# ---------------------------------------------------------------------------
# backtest --strategy NAME
# ---------------------------------------------------------------------------
def cmd_backtest(args: argparse.Namespace) -> int:
    print(_banner())
    if args.strategy not in REGISTRY:
        print(f"Unknown strategy '{args.strategy}'. Available: {', '.join(REGISTRY)}")
        return 2
    profile = _profile(args)
    panel, bench = _load_panel(args)
    vcfg = config.VALIDATION_CFG

    print(f"\nProfile: {profile.name.upper()} (target vol "
          f"{profile.risk.portfolio_target_vol:.0%}).")
    strategy = REGISTRY[args.strategy](params=profile.strategy_overrides.get(args.strategy))
    res = engine.run_strategy(panel, strategy, risk_cfg=profile.risk,
                              exit_cfg=profile.exit, benchmark_close=_bench_close(bench))
    if not len(res.returns):
        print("No returns produced (insufficient data?).")
        return 1
    windows = validation.walk_forward_windows(res.returns.index, vcfg)
    oos_idx = (pd.DatetimeIndex(np.concatenate([t for _, t in windows]))
               if windows else res.returns.index)
    oos_r = res.returns.reindex(oos_idx).dropna()

    stats = {
        "full_sample": metrics.summary(
            res.returns, turnover=res.turnover_annual,
            avg_holding_days=res.avg_holding_days,
            extra={"deflated_sharpe": validation.deflated_sharpe_ratio(res.returns, vcfg.n_trials)},
        ),
        "walk_forward_oos": metrics.summary(
            oos_r, turnover=res.turnover_annual, avg_holding_days=res.avg_holding_days,
            extra={"deflated_sharpe": validation.deflated_sharpe_ratio(oos_r, vcfg.n_trials)},
        ),
    }
    print(f"\n{args.strategy}: {res.n_trades} trades, exit breakdown: "
          f"{res.exit_counts or 'strategy-managed exits'}\n")
    print(_stats_table(stats))

    boot = validation.block_bootstrap(oos_r, vcfg.n_bootstrap)
    if len(boot):
        c_lo, c_hi = validation.bootstrap_ci(boot["cagr"])
        d_lo, d_hi = validation.bootstrap_ci(boot["max_drawdown"])
        print(f"\nBootstrap 90% CI (OOS) — CAGR: [{c_lo:.1%}, {c_hi:.1%}], "
              f"maxDD: [{d_lo:.1%}, {d_hi:.1%}]")
    if config.BENCHMARK in bench:
        print("\nBy regime (OOS):")
        print(validation.regime_table(oos_r, bench[config.BENCHMARK]["Close"], vcfg)
              .round(2).to_string())
    if args.plot:
        print("\n" + _ascii_chart(res.equity, f"{args.strategy} equity (full sample)"))
        print("\n" + _ascii_chart(metrics.drawdown_series(res.equity), "Drawdown"))
    print("\nNot investment advice. Backtest results are not live results.")
    return 0


# ---------------------------------------------------------------------------
# screen
# ---------------------------------------------------------------------------
def compute_current_book(
    panel: dict,
    profile: Optional[config.Profile] = None,
    benchmark_close: Optional[pd.Series] = None,
) -> tuple[dict[str, float], dict[str, list[str]], ensemble.EnsembleResult]:
    """Today's ensemble-weighted book from the latest post-risk strategy weights.

    Returns (ticker -> aggregate signed weight, ticker -> contributing strategies,
    the ensemble result). Position weights include the ensemble-level vol-target
    scale, so the book reflects the profile's full risk budget. Reused by the
    ``screen`` command and the workspace-level ``picks`` command.
    """
    profile = profile or config.PROFILES[config.DEFAULT_PROFILE]
    strat_returns, results = run_all_strategies(panel, profile, benchmark_close)
    ens = ensemble.walk_forward_ensemble(
        strat_returns,
        target_vol=profile.risk.portfolio_target_vol,
        scale_cap=profile.risk.vol_scale_cap,
    )
    book, contributors = book_from_results(results, ens)
    return book, contributors, ens


def cmd_screen(args: argparse.Namespace) -> int:
    print(_banner())
    profile = _profile(args)
    panel, bench = _load_panel(args)
    if len(panel) < 3:
        print("Not enough data (try --offline).")
        return 1

    print(f"\nProfile: {profile.name.upper()} (target vol "
          f"{profile.risk.portfolio_target_vol:.0%}). Building ensemble weights on "
          "trailing data, then reading today's signals ...")
    book, contributors, ens = compute_current_book(panel, profile, _bench_close(bench))
    members = ens.final_members
    weights = ens.final_weights
    if not members:
        print("No ensemble members selected — no candidates today.")
        return 0

    if not book:
        print("Ensemble members are flat today — no swing candidates.")
        return 0

    rows = []
    for ticker, w in sorted(book.items(), key=lambda kv: -abs(kv[1])):
        df = panel.get(ticker)
        if df is None or len(df) < profile.exit.atr_len + 1:
            continue
        last_close = float(df["Close"].iloc[-1])
        cur_atr = float(ta.atr(df, profile.exit.atr_len).iloc[-1])
        direction = 1.0 if w > 0 else -1.0
        stop = rexits.initial_stop_price(direction, last_close, cur_atr, profile.exit)
        dollars = abs(w) * args.equity
        shares = int(dollars / last_close) if last_close > 0 else 0
        rows.append({
            "ticker": ticker,
            "side": "LONG" if w > 0 else "SHORT",
            "weight": round(w, 4),
            "$size": f"{dollars:,.0f}",
            "shares": shares,
            "last": round(last_close, 2),
            "ATR": round(cur_atr, 2),
            "init_stop": round(stop, 2) if np.isfinite(stop) else float("nan"),
            "strategies": ",".join(contributors[ticker]),
        })
    table = pd.DataFrame(rows)
    print(f"\nToday's ensemble book (as of {next(iter(panel.values())).index[-1].date()}, "
          f"sizing on ${args.equity:,.0f} equity):\n")
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print(table.to_string(index=False))
    print(f"\nMembers: { {m: round(float(weights[m]), 3) for m in members} }")
    print("These are TRAILING signals with mechanical stops — a ranking, not a forecast.")
    return 0


# ---------------------------------------------------------------------------
# ensemble
# ---------------------------------------------------------------------------
def cmd_ensemble(args: argparse.Namespace) -> int:
    print(_banner())
    profile = _profile(args)
    panel, bench = _load_panel(args)
    strat_returns, _ = run_all_strategies(panel, profile, _bench_close(bench))
    ens = ensemble.walk_forward_ensemble(
        strat_returns,
        target_vol=profile.risk.portfolio_target_vol,
        scale_cap=profile.risk.vol_scale_cap,
    )

    print(f"\nProfile: {profile.name.upper()} (target vol "
          f"{profile.risk.portfolio_target_vol:.0%}).")
    print(f"Final-window members: {ens.final_members or 'none'}")
    if len(ens.final_weights):
        print(f"Weights ({config.ENSEMBLE_CFG.weighting} on the last train window, "
              f"member cap {config.ENSEMBLE_CFG.max_member_weight:.0%}; "
              f"vol-target scale {ens.final_scale:.2f}x):")
        for k, v in ens.final_weights.items():
            print(f"  {k:22s} {v:6.3f}")
    print("\nPairwise correlation of strategy daily returns (full sample):")
    print(ens.correlation.round(2).to_string())
    print(f"\nSelection rule: rank by {config.ENSEMBLE_CFG.rank_metric}, then greedily "
          f"accept while pairwise corr <= {config.ENSEMBLE_CFG.max_pairwise_corr}.")
    print("\nPer-window membership history:")
    for w in ens.windows[-8:]:
        print(f"  {pd.Timestamp(w['test_start']).date()}: {w['members'] or '-'}")
    return 0


# ---------------------------------------------------------------------------
# scan — 1-7 day opportunity alerts
# ---------------------------------------------------------------------------
def cmd_scan(args: argparse.Namespace) -> int:
    from .opportunity import alerts as opp_alerts

    scan = opp_alerts.run_scan(
        offline=args.offline,
        fresh=not args.stale_ok,
        period=args.period,
        equity=args.equity,
        threshold=args.threshold,
        include_illiquid=args.include_illiquid,
        top=args.top,
        profile=_profile(args),
    )
    if args.json:
        import json
        print(json.dumps(scan, indent=2, default=str))
        return 0

    line = "=" * 78
    print(f"{line}\n{config.SCANNER_BANNER}\n{line}")
    if scan.get("error"):
        print(f"Scan failed: {scan['error']}")
        return 1
    print(f"\nScan as of {scan['as_of']} (profile {scan['profile']}, "
          f"threshold {scan['threshold']:.0f}, "
          f"{'offline/synthetic' if scan['offline'] else 'live'} data).")

    alerts = scan.get("alerts", [])
    if not alerts:
        print("\nNo alerts today — nothing crossed the threshold. That is a valid result.")
    for a in alerts:
        print("\n" + "-" * 78)
        print(f"ALERT  {a['ticker']}  score {a['score']:.0f}/100  "
              f"confidence {a['confidence'].upper()}  [{a['catalyst_type']}/{a['speculation']}]")
        print(f"  catalyst : {a['headline']}")
        print(f"  source   : {a['source']}"
              + (f"  published {a['published_at']}" if a.get("published_at") else ""))
        print(f"  window   : {a['catalyst_window']}")
        lv = a["key_levels"]
        print(f"  price    : {a['current_price']}  | support {lv.get('support_20d')}  "
              f"resistance {lv.get('resistance_20d')}  sma20 {lv.get('sma20')}  "
              f"sma50 {lv.get('sma50')}  52w-high {lv.get('high_52w')}")
        print(f"  risk     : stop {a['suggested_stop']}  target {a['profit_target'] or '—'}  "
              f"size {a['suggested_weight']:.1%} (${a['suggested_dollars']:,.0f}) — {a['exposure_note']}")
        for k, v in a["explanation"].items():
            print(f"    why    : {k}: {v}")
        for r in a["downside_risks"]:
            print(f"    risk   : {r}")
        for iv in a["invalidation"]:
            print(f"    invalid: {iv}")
        print(f"  expires  : {a['expires_at']}")

    ranked = [r for r in scan.get("table", []) if r.get("score") is not None]
    if ranked:
        print("\nFull scored universe (top 15):")
        print(pd.DataFrame(ranked[:15]).to_string(index=False))
    if scan.get("skipped_illiquid"):
        print(f"\nExcluded as illiquid (override with --include-illiquid): "
              f"{scan['skipped_illiquid']}")
    if scan.get("suppressed"):
        print(f"Suppressed duplicates: "
              f"{[s['ticker'] for s in scan['suppressed']]}")
    print("\nAlerts persist to opportunity_alerts.json (shared with the Strategy Desk).")
    print("Research signal only — flagged setups, not recommendations. Not investment advice.")
    return 0


# ---------------------------------------------------------------------------
# scan-backtest — honest evaluation of the scanner
# ---------------------------------------------------------------------------
def cmd_scan_backtest(args: argparse.Namespace) -> int:
    from .opportunity import backtest as opp_backtest

    line = "=" * 78
    print(f"{line}\n{config.SCANNER_BANNER}\n{line}")
    panel, bench = _load_panel(args)
    if len(panel) < 3:
        print("Not enough data (try --offline).")
        return 1
    bench_close = _bench_close(bench)
    if bench_close is None:
        print("Benchmark unavailable — excess returns need SPY.")
        return 1
    vcfg = config.VALIDATION_CFG

    print("\nIMPORTANT: this backtest scores TRAILING market features + point-in-time "
          "catalyst PROXIES\n(realized gap/volume events, earnings dates). The live "
          "scanner's headline/sentiment layer\ncannot be backtested honestly (no "
          "point-in-time news archive) — its value is unmeasured.")

    res = opp_backtest.run_scan_backtest(
        panel, bench_close, offline=args.offline,
        threshold=args.threshold, horizon=args.horizon)

    s = res["summary"]
    print(f"\nTriggers: {res['n_triggers']} alerts at threshold {res['threshold']:.0f} "
          f"(deduped {config.OPPORTUNITY_CFG.dedupe_days}d), entry lagged 1 bar.\n")
    if res["n_triggers"] == 0:
        print("No historical triggers at this threshold — try a lower --threshold.")
        return 0

    rows = []
    for h in config.OPPORTUNITY_CFG.horizons:
        rows.append({
            "horizon": f"{h}d",
            "win_rate": f"{s.get(f'win_rate_{h}d', float('nan')) * 100:.1f}%",
            "avg_excess": f"{s.get(f'avg_excess_{h}d', float('nan')) * 100:+.2f}%",
            "median_excess": f"{s.get(f'median_excess_{h}d', float('nan')) * 100:+.2f}%",
        })
    print("Forward SPY-excess returns per alert (gross):")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nAfter round-trip costs, avg 5d excess: {s['avg_net_excess_5d'] * 100:+.2f}%")
    print(f"FALSE-POSITIVE RATE: {s['false_positive_rate'] * 100:.1f}%  "
          "(definition: 5d excess <= 0 OR the 2.5-ATR stop hit first; "
          f"stop-hit rate {s['stop_hit_rate_5d'] * 100:.1f}%)")
    print(f"Split — event-driven alerts: n={s['event_driven_n']}, "
          f"avg 5d excess {s['event_driven_avg_excess_5d'] * 100:+.2f}%, "
          f"FP {s['event_driven_fp_rate'] * 100:.0f}% | market-only: n={s['market_only_n']}, "
          f"avg {s['market_only_avg_excess_5d'] * 100:+.2f}%, "
          f"FP {s['market_only_fp_rate'] * 100:.0f}%")

    base = res["baseline"]
    if base.get("n_boot"):
        scan_avg = s.get("avg_excess_5d", float("nan"))
        print(f"\nRandom-trigger baseline ({base['n_boot']} resamples, same alert count): "
              f"avg 5d excess {base['avg_excess_5d_mean'] * 100:+.2f}% "
              f"[p5 {base['avg_excess_5d_p05'] * 100:+.2f}%, p95 {base['avg_excess_5d_p95'] * 100:+.2f}%]")
        if np.isfinite(scan_avg) and scan_avg > base["avg_excess_5d_p95"]:
            print("The scanner's alerts beat the random baseline's 95th percentile in this sample.")
        else:
            print("HONEST RESULT: the scanner's alerts do NOT clear the random baseline's "
                  "95th percentile — indistinguishable from chance in this sample.")

    wf = res["walk_forward"]
    if len(wf):
        print("\nWalk-forward stability (no per-window fitting; OOS slices only):")
        print(wf.to_string(index=False))
        pos = wf["avg_excess_5d"].dropna()
        if len(pos):
            print(f"Windows with positive avg 5d excess: {(pos > 0).sum()}/{len(pos)}")

    print("\nTradable simulation (hold alerts "
          f"{res['horizon']}d, equal-weight, costs on) vs {config.BENCHMARK}:")
    print(_stats_table({"scan_portfolio": res["portfolio"], config.BENCHMARK: res["benchmark"]}))
    c_lo, c_hi = res["bootstrap_cagr_ci"]
    d_lo, d_hi = res["bootstrap_mdd_ci"]
    if np.isfinite(c_lo):
        print(f"Bootstrap 90% CI — CAGR: [{c_lo:.1%}, {c_hi:.1%}], "
              f"maxDD: [{d_lo:.1%}, {d_hi:.1%}]")

    dsr = res["portfolio"].get("deflated_sharpe", float("nan"))
    print("\n" + "-" * 78)
    if np.isfinite(dsr) and dsr > 0.5:
        print(f"Deflated Sharpe {dsr:.2f} (> 0.5) — some evidence beyond luck, but recall the "
              "prior weekly-horizon\nexperiment in this workspace measured NEGATIVE after "
              "costs. Walk-forward before trusting.")
    else:
        print(f"HONEST RESULT: deflated Sharpe {_fmt('deflated_sharpe', dsr)} (<= 0.5) — "
              "consistent with NO real short-horizon edge\nafter costs, matching the prior "
              "weekly-profile finding. Use the scanner as a research\nlens, not a strategy.")
    print(f"Deflated for ~{vcfg.n_trials} configurations tried. Alert != recommendation. "
          "Not investment advice.")
    if args.offline:
        print("NOTE: --offline uses SYNTHETIC data; numbers exercise the machinery only.")
    print("-" * 78)

    if args.plot:
        equity = (1.0 + res["portfolio_returns"]).cumprod()
        print("\n" + _ascii_chart(equity, "Scan-portfolio equity (after costs)"))
        print("\n" + _ascii_chart(metrics.drawdown_series(equity), "Drawdown"))
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="swing_harness",
        description="Research harness for swing-trading strategy ensembles. "
                    "Measures honestly; does not predict prices.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--offline", action="store_true",
                       help="Deterministic synthetic data (no network).")
        p.add_argument("--no-cache", action="store_true", help="Bypass the price cache.")
        p.add_argument("--period", default="8y", help="History window (yfinance period).")
        p.add_argument("--plot", action="store_true", help="ASCII equity/drawdown charts.")
        p.add_argument("--profile", choices=sorted(config.PROFILES),
                       default=config.DEFAULT_PROFILE,
                       help=f"Risk profile (default: {config.DEFAULT_PROFILE}). Higher "
                            "vol targets amplify losses as much as gains.")

    p = sub.add_parser("research", help="Full pipeline: backtest all, rank, build ensemble.")
    common(p)
    p.set_defaults(func=cmd_research)

    p = sub.add_parser("backtest", help="Single-strategy walk-forward run.")
    p.add_argument("--strategy", required=True, help=f"One of: {', '.join(REGISTRY)}")
    common(p)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("screen", help="Today's ensemble swing candidates with sizing+stops.")
    p.add_argument("--equity", type=float, default=100_000.0,
                   help="Account equity for $ sizing (default 100k).")
    common(p)
    p.set_defaults(func=cmd_screen)

    p = sub.add_parser("ensemble", help="Current weights and correlation matrix.")
    common(p)
    p.set_defaults(func=cmd_ensemble)

    p = sub.add_parser("scan", help="1-7 day opportunity alerts (market + news catalysts).")
    common(p)
    p.add_argument("--equity", type=float, default=100_000.0,
                   help="Account equity for suggested $ sizing (default 100k).")
    p.add_argument("--threshold", type=float, default=None,
                   help=f"Alert score threshold (default {config.OPPORTUNITY_CFG.alert_threshold:.0f}).")
    p.add_argument("--top", type=int, default=None,
                   help=f"Max alerts per scan (default {config.OPPORTUNITY_CFG.max_alerts}).")
    p.add_argument("--include-illiquid", action="store_true",
                   help="Disable the liquidity/manipulability gate (off by default on purpose).")
    p.add_argument("--stale-ok", action="store_true",
                   help="Reuse the never-expiring price cache instead of refetching fresh bars.")
    p.add_argument("--json", action="store_true", help="Machine-readable output.")
    p.set_defaults(func=cmd_scan, period="1y")

    p = sub.add_parser("scan-backtest",
                       help="Honest historical evaluation of the opportunity scanner.")
    common(p)
    p.add_argument("--threshold", type=float, default=None,
                   help=f"Alert score threshold (default {config.OPPORTUNITY_CFG.alert_threshold:.0f}).")
    p.add_argument("--horizon", type=int, default=5,
                   help="Holding period (trading days) for the tradable simulation (default 5).")
    p.set_defaults(func=cmd_scan_backtest, period="10y")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
