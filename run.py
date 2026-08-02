"""Repository-root entry point for the projects in this workspace.

Dispatch by subcommand:

* ``picks`` -> the combined shortlist: cross-references the factor screener's top
  buy candidates with the swing ensemble's current entries (defined below)
* ``research`` / ``ensemble`` / ``screen`` / ``backtest`` -> **swing_harness**
  (the swing-trading research harness; see swing_harness/README.md)
* ``scan`` / ``scan-backtest`` -> **swing_harness** opportunity scanner
  (1-7 day opportunity alerts from market features + news catalysts, and its
  honest historical evaluation)
* ``portfolio`` -> **portfolio_tracker** (local watchlist web app with live prices)
* ``manage`` -> **quant_screener** (positions SELL/TRIM/HOLD)
* ``quant-screen`` / ``quant-backtest`` -> quant_screener's screen/backtest
  (the older screener keeps its CLI under prefixed names to avoid ambiguity)

Prefer the module forms when scripting: ``python -m swing_harness.run ...``,
``python -m quant_screener.run ...``, ``python -m portfolio_tracker``.
"""

from __future__ import annotations

import sys

_QUANT = {"manage": "manage", "quant-screen": "screen", "quant-backtest": "backtest"}


def picks(argv: list[str]) -> int:
    """The combined shortlist: names both systems like, plus each system's own list.

    Two independent rule-based systems look at trailing data in different ways —
    the factor screener ranks quality/momentum cross-sectionally; the swing ensemble
    holds names its walk-forward-validated strategies currently signal. A name on
    BOTH lists has the strongest support either system can offer. This is still a
    ranking of trailing data, not a prediction.
    """
    offline = "--offline" in argv
    import numpy as np
    import pandas as pd

    from quant_screener import config as qcfg
    from quant_screener import screener as qscreen
    from swing_harness import config as scfg
    from swing_harness.data import prices as sprices
    from swing_harness.risk import exits as sexits
    from swing_harness.run import compute_current_book
    from swing_harness.signals import technicals as ta

    profile_name = scfg.DEFAULT_PROFILE
    if "--profile" in argv:
        candidate = argv[argv.index("--profile") + 1] if argv.index("--profile") + 1 < len(argv) else ""
        if candidate in scfg.PROFILES:
            profile_name = candidate
    profile = scfg.PROFILES[profile_name]

    line = "=" * 78
    print(line)
    print("PICKS — rule-based candidates from two independent systems on trailing data.")
    print("Not predictions, not financial advice. Performance claims come only from the")
    print("backtesters (`quant-backtest`, `research`), which model costs and deflation.")
    print(line)

    # ---- System 1: cross-sectional factor screen (quality + momentum) ----------
    print("\n[1/2] Factor screen (quant_screener, 2y trailing) ...")
    ranked = qscreen.run_screen(qcfg.UNIVERSE, period="2y", offline=offline)
    factor_top = ranked[ranked["buy_candidate"]].head(10)

    # ---- System 2: swing ensemble's current book -------------------------------
    print(f"[2/2] Swing ensemble book (swing_harness, profile={profile_name}, "
          "walk-forward weights) ...")
    panel = sprices.get_prices(scfg.UNIVERSE, "10y", offline=offline)
    bench = sprices.get_prices([scfg.BENCHMARK], "10y", offline=offline)
    bench_close = bench[scfg.BENCHMARK]["Close"] if scfg.BENCHMARK in bench else None
    book, contributors, ens = compute_current_book(panel, profile, bench_close)
    swing_longs = {t: w for t, w in book.items() if w > 0}

    # ---- Present ----------------------------------------------------------------
    print(f"\nA) Factor screen — top buy candidates (composite rank, RSI <= "
          f"{qcfg.SCREEN_CFG.rsi_ceiling:g} filter):\n")
    view = factor_top[["composite", "rank_pct", "rsi"]].round(3)
    print(view.to_string() if len(view) else "  (none)")

    print("\nB) Swing ensemble — current long entries (with initial ATR stop):\n")
    if swing_longs:
        rows = []
        for t, w in sorted(swing_longs.items(), key=lambda kv: -kv[1]):
            df = panel.get(t)
            last = float(df["Close"].iloc[-1]) if df is not None else float("nan")
            atr = float(ta.atr(df, profile.exit.atr_len).iloc[-1]) if df is not None else float("nan")
            stop = sexits.initial_stop_price(1.0, last, atr, profile.exit)
            rows.append({"ticker": t, "weight": round(w, 4), "last": round(last, 2),
                         "init_stop": round(stop, 2) if np.isfinite(stop) else None,
                         "strategies": ",".join(contributors[t])})
        print(pd.DataFrame(rows).to_string(index=False))
    else:
        print("  (ensemble is flat today)")

    overlap = sorted(set(factor_top.index) & set(swing_longs))
    print("\n" + "-" * 78)
    if overlap:
        print(f"CONFIRMED BY BOTH SYSTEMS: {', '.join(overlap)}")
        print("These names rank in the factor screen's buy list AND carry a live swing")
        print("entry — the strongest agreement this workspace can produce.")
    else:
        print("No overlap today: the factor screen's top names and the swing book differ.")
        print("That is common — the systems measure different horizons. Each list above")
        print("stands on its own rules.")
    print("Position sizing / stops: `python run.py screen`. Exit discipline on holdings")
    print("you own: `python run.py manage --positions positions.csv`.")
    print("-" * 78)
    return 0


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "picks":
        return picks(argv[1:])
    if argv and argv[0] == "desk":
        from strategy_desk.__main__ import main as desk_main
        return desk_main(argv[1:])
    if argv and argv[0] == "portfolio":
        from portfolio_tracker.__main__ import main as pf_main
        return pf_main(argv[1:])
    if argv and argv[0] in _QUANT:
        from quant_screener.run import main as quant_main
        return quant_main([_QUANT[argv[0]], *argv[1:]])
    from swing_harness.run import main as swing_main
    return swing_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
