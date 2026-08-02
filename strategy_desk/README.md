# Strategy Desk

The daily front-end of the backtested swing strategy. One local page that generates
the strategy's picks, tracks the ones you actually take, and rates them with the
strategy's own exit rules.

**Not financial advice.** Picks are rule-based rankings of trailing data; evidence
cards describe past behavior; a backtest is not a live result.

## Open it

Double-click **`Strategy Desk.command`** in the project folder, or:

```bash
python run.py desk        # or: python -m strategy_desk
```

## Daily flow

1. **Generate today's picks** — runs the full walk-forward-validated ensemble on
   fresh data (up to ~1 minute). The default profile is **aggressive** (20-day
   horizon) — the best-measured configuration. A **weekly** profile (hard 5-day
   time stop, shortened lookbacks) is selectable, but its own 10-year A/B measured
   materially worse (ensemble CAGR −6.2% vs +5–7%: turnover-driven cost drag), so
   judge it by its own tiles. Names rotate day to day; `NEW` marks additions and a
   line lists what dropped since the last run.
2. **▸ Why** on any pick — the evidence card: which trailing conditions fired, with
   their values vs thresholds, plus that strategy's measured history (hit rate, avg
   win/loss, avg holding days, OOS Sharpe, deflated Sharpe). *Evidence about the
   setup — never a prediction that the price will rise.*
3. **Add** the picks you take (records entry price/date/ATR and your share count).
4. **Refresh ratings** — the strategy's exit engine (2.5×ATR hard stop, chandelier
   trail, 50d trend break, 5-day time stop under weekly) rates every entry
   **SELL** (with the rule that fired) or **HOLD**, with the binding stop, days held
   vs the horizon, volatility bucket, and dollars-at-risk.

The backtest stat tiles at the top always show the exact configuration's
out-of-sample CAGR / Sharpe / max drawdown and the **deflated Sharpe** — ≤ 0.5 means
plausibly overfit. The weekly horizon multiplies turnover, so cost drag is higher by
construction; the tiles reflect that honestly.

Data stays on this machine in `strategy_desk/data.json` (git-ignored).
