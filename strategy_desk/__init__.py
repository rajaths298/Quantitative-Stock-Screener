"""strategy_desk — the daily front-end of the backtested swing strategy.

One local web app that, each day:

1. **Generates picks** by running the swing_harness ensemble (walk-forward validated,
   costs modelled, deflated-Sharpe reported) on live data.
2. Lets you **add the picks you actually take** to a desk watchlist, snapshotting the
   entry price/date/ATR.
3. Rates every watchlist entry **SELL / HOLD using the strategy's own exit engine**
   (ATR hard stop, chandelier trail, trend break, time stop) — the same rules the
   backtest was scored with, not hand-set thresholds.
4. Shows **risk everywhere**: volatility buckets, stop levels, dollars-at-risk, and
   the strategy's out-of-sample backtest stats with the deflated Sharpe front and
   center.

The picks are rule-based rankings of trailing data; the backtest stats are the only
performance evidence, and they are deflated for the configurations tried. Nothing
here predicts prices. Not investment advice.
"""

from __future__ import annotations

__version__ = "0.1.0"
