"""Command-line interface: ``screen`` | ``manage`` | ``backtest``.

Run as a module (recommended)::

    python -m quant_screener.run screen --offline
    python -m quant_screener.run manage --positions positions.csv --offline
    python -m quant_screener.run backtest --offline

A thin ``run.py`` shim at the repository root forwards to :func:`main`, so
``python run.py screen`` also works.

Every subcommand prints the non-goal banner: this tool screens, ranks, and enforces
exit discipline — it does **not** predict prices. Only ``backtest`` reports performance,
and even then with the deflated-Sharpe overfitting caveat attached.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from . import backtest, config, data, exits, factors, screener


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _banner() -> str:
    line = "=" * 78
    return f"{line}\n{config.NON_GOAL_BANNER}\n{line}"


_PCT_METRICS = {"cagr", "ann_vol", "max_drawdown", "hit_rate"}
_RATIO_METRICS = {"sharpe", "sortino", "deflated_sharpe"}
_METRIC_LABELS = [
    ("cagr", "CAGR"),
    ("ann_vol", "Ann. volatility"),
    ("sharpe", "Sharpe"),
    ("sortino", "Sortino"),
    ("max_drawdown", "Max drawdown"),
    ("hit_rate", "Hit rate (daily)"),
    ("turnover", "Turnover (ann., x)"),
    ("deflated_sharpe", "Deflated Sharpe"),
    ("n_days", "Trading days"),
]


def _fmt_metric(key: str, value: float) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    if key in _PCT_METRICS:
        return f"{value * 100:,.1f}%"
    if key in _RATIO_METRICS:
        return f"{value:,.2f}"
    if key == "turnover":
        return f"{value:,.2f}x"
    if key == "n_days":
        return f"{int(value):,d}"
    return f"{value:,.3f}"


def _format_stats_table(stats_table: dict[str, dict[str, float]]) -> str:
    cols = list(stats_table.keys())
    rows = {}
    for key, label in _METRIC_LABELS:
        rows[label] = {c: _fmt_metric(key, stats_table[c].get(key, float("nan"))) for c in cols}
    df = pd.DataFrame.from_dict(rows, orient="index")[cols]
    return df.to_string()


# ---------------------------------------------------------------------------
# screen
# ---------------------------------------------------------------------------
def cmd_screen(args: argparse.Namespace) -> int:
    print(_banner())
    ranked = screener.run_screen(
        config.UNIVERSE,
        period=args.period,
        offline=args.offline,
        cache=not args.no_cache,
    )
    if ranked.empty:
        print("\nNo usable data was returned (try --offline for a deterministic demo).")
        return 1

    z_cols = [c for c in ranked.columns if c.startswith("z_")]
    display_cols = ["composite", "rank_pct", "buy_candidate", "rsi"] + z_cols
    view = ranked[display_cols].head(args.top).copy()
    view["rank_pct"] = view["rank_pct"].round(3)
    view["composite"] = view["composite"].round(3)
    view["rsi"] = view["rsi"].round(1)
    for c in z_cols:
        view[c] = view[c].round(2)

    print(f"\nTop {args.top} of {len(ranked)} names — trailing cross-sectional rank "
          f"(period={args.period}{', offline/synthetic' if args.offline else ''})")
    print("Per-factor columns are winsorised cross-sectional z-scores (higher = better).\n")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(view.to_string())

    n_buy = int(ranked["buy_candidate"].sum())
    print(f"\nbuy_candidate = True for {n_buy}/{len(ranked)} names "
          f"(RSI <= {config.SCREEN_CFG.rsi_ceiling:g} and a valid composite).")
    print("Reminder: this is a ranking of trailing data, not a forecast or a backtest.")
    return 0


# ---------------------------------------------------------------------------
# manage
# ---------------------------------------------------------------------------
def _load_positions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"ticker", "entry_date", "entry_price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"positions file missing columns: {sorted(missing)}")
    if "shares" not in df.columns:
        df["shares"] = 0.0
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["entry_date"] = pd.to_datetime(df["entry_date"])
    return df


def cmd_manage(args: argparse.Namespace) -> int:
    print(_banner())
    positions = _load_positions(args.positions)
    held = list(dict.fromkeys(positions["ticker"]))

    # Screen the union so held names get a real universe-relative rank percentile.
    universe = list(dict.fromkeys(config.UNIVERSE + held))
    ranked = screener.run_screen(universe, period=args.period, offline=args.offline,
                                 cache=not args.no_cache, with_fundamentals=False)
    prices = screener.download_history(held, args.period, offline=args.offline,
                                       cache=not args.no_cache, min_rows=1)

    print(f"\nManaging {len(positions)} position(s) "
          f"(period={args.period}{', offline/synthetic' if args.offline else ''}):\n")
    rows = []
    for _, pos in positions.iterrows():
        ticker = pos["ticker"]
        if ticker not in prices or prices[ticker].empty:
            rows.append((ticker, "NO DATA", "-", "-", "could not fetch price history"))
            continue
        df = prices[ticker]
        close = df["Close"]
        last_price = float(close.iloc[-1])
        ma = float(close.iloc[-config.EXIT_CFG.trend_ma:].mean()) if len(close) >= config.EXIT_CFG.trend_ma else float("nan")
        cur_atr = factors.atr(df)
        entry_slice = df.loc[df.index >= pos["entry_date"]]
        peak_price = float(entry_slice["Close"].max()) if len(entry_slice) else last_price
        entry_hist = df.loc[df.index <= pos["entry_date"]]
        entry_atr = factors.atr(entry_hist) if len(entry_hist) >= factors.ATR_PERIOD + 1 else cur_atr
        rank_pct = float(ranked.loc[ticker, "rank_pct"]) if ticker in ranked.index else float("nan")

        position = exits.Position(
            ticker=ticker, entry_date=pos["entry_date"], entry_price=float(pos["entry_price"]),
            shares=float(pos["shares"]), entry_atr=entry_atr, peak_price=peak_price,
        )
        snap = exits.MarketSnapshot(
            price=last_price,
            ma=ma if np.isfinite(ma) else None,
            atr=cur_atr if np.isfinite(cur_atr) else None,
            rank_pct=rank_pct if np.isfinite(rank_pct) else None,
            as_of=close.index[-1],
        )
        signal = exits.evaluate_position(position, snap)
        pnl = (last_price / float(pos["entry_price"]) - 1.0) * 100.0
        rows.append((ticker, signal.action, signal.reason, f"{pnl:+.1f}%", signal.detail))

    table = pd.DataFrame(rows, columns=["ticker", "action", "reason", "P&L", "detail"])
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(table.to_string(index=False))
    print("\nAction key: SELL = exit, TRIM = reduce, HOLD = keep. "
          "Highest-urgency rule wins when several fire.")
    return 0


# ---------------------------------------------------------------------------
# backtest
# ---------------------------------------------------------------------------
def cmd_backtest(args: argparse.Namespace) -> int:
    print(_banner())
    cfg = config.BACKTEST_CFG
    if args.top_k is not None:
        cfg = _replace_cfg(cfg, top_k=args.top_k)
    if args.cost_bps is not None:
        cfg = _replace_cfg(cfg, cost_bps=args.cost_bps)

    period = args.period or cfg.history_period
    print(f"\nFetching {len(config.UNIVERSE)} names + {config.BENCHMARK} "
          f"(period={period}{', offline/synthetic' if args.offline else ''}) ...")
    prices = screener.download_history(config.UNIVERSE, period, offline=args.offline,
                                       cache=not args.no_cache, min_rows=cfg.trading_days)
    benchmark_prices = data.get_prices([config.BENCHMARK], period, offline=args.offline,
                                       cache=not args.no_cache)
    if len(prices) < 2:
        print("Not enough usable history to backtest (try --offline).")
        return 1

    result = backtest.run_backtest(prices, benchmark_prices, cfg=cfg)

    print(f"\nWalk-forward backtest — {result['n_rebalances']} rebalances, "
          f"avg {result['avg_positions']:.1f} positions, "
          f"top-K={cfg.top_k}, costs={cfg.cost_bps:g}+{cfg.slippage_bps:g} bps/trade, "
          f"weighting={cfg.weighting}.\n")
    print(_format_stats_table(result["stats"]))

    exits_fired = {k: v for k, v in result["exit_counts"].items() if v}
    print(f"\nIntra-period exits fired: {exits_fired or 'none'}")

    folds = result["cv_fold_sharpes"]
    if folds.size:
        print(f"Purged-CV fold Sharpes (n={folds.size}): "
              f"mean {np.mean(folds):.2f}, min {np.min(folds):.2f}, max {np.max(folds):.2f}")

    dsr = result["stats"]["strategy"].get("deflated_sharpe", float("nan"))
    print("\n" + "-" * 78)
    print(f"Deflated Sharpe = {_fmt_metric('deflated_sharpe', dsr)} "
          f"(discounted for ~{result['n_trials']} configurations tried and for "
          f"return skew/kurtosis).")
    print("Read it as the probability the Sharpe is genuinely positive rather than the")
    print("luckiest of many tries. Near 1.0 is convincing; <=0.5 is plausibly overfit.")
    if args.offline:
        print("NOTE: --offline uses SYNTHETIC random-walk data. These numbers illustrate")
        print("the machinery only; they are NOT a claim about any real strategy.")
    print("Not investment advice. This system does not predict prices.")
    print("-" * 78)
    return 0


def _replace_cfg(cfg: config.BacktestCfg, **changes) -> config.BacktestCfg:
    """Return a copy of a frozen BacktestCfg with overrides (CLI knobs)."""
    import dataclasses
    return dataclasses.replace(cfg, **changes)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quant_screener",
        description="Rule-based systematic stock screener with exit discipline and a "
                    "walk-forward backtester. Screens and ranks; does not predict prices.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--offline", action="store_true",
                       help="Use deterministic synthetic data (no network).")
        p.add_argument("--no-cache", action="store_true",
                       help="Bypass the on-disk price cache.")

    p_screen = sub.add_parser("screen", help="Rank the universe and list buy candidates.")
    p_screen.add_argument("--top", type=int, default=15, help="How many names to show.")
    p_screen.add_argument("--period", default="2y", help="History window (yfinance period).")
    add_common(p_screen)
    p_screen.set_defaults(func=cmd_screen)

    p_manage = sub.add_parser("manage", help="Evaluate SELL/TRIM/HOLD for held positions.")
    p_manage.add_argument("--positions", required=True, help="CSV: ticker,entry_date,entry_price[,shares].")
    p_manage.add_argument("--period", default="2y", help="History window (yfinance period).")
    add_common(p_manage)
    p_manage.set_defaults(func=cmd_manage)

    p_bt = sub.add_parser("backtest", help="Run the walk-forward backtest with benchmarks.")
    p_bt.add_argument("--period", default=None, help="History window (default from config).")
    p_bt.add_argument("--top-k", type=int, default=None, help="Override number of holdings.")
    p_bt.add_argument("--cost-bps", type=float, default=None, help="Override per-trade cost (bps).")
    add_common(p_bt)
    p_bt.set_defaults(func=cmd_backtest)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
