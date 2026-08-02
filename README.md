# quant_screener

A research-grade, rule-based **systematic stock screener** with mechanical **exit
discipline** and a **walk-forward backtester** to validate its ranking factors.

The emphasis is methodological honesty over feature count: correct point-in-time
handling, modelled trading costs, and explicit discounting for overfitting.

---

## ⚠️ What this is — and is NOT

**This system screens, ranks, and enforces exit discipline. It does NOT predict prices
or forward returns.**

- The **live screen** (`screen`) is a *relative, trailing* ranking of the universe. It
  answers "which names look strongest versus their peers right now?" — never "which
  names will go up?" It is **not** a backtest and carries no performance claim.
- The **only** place performance is measured is the **walk-forward backtester**
  (`backtest`), and even there the headline number is the **Deflated Sharpe Ratio**,
  which discounts the observed Sharpe for the number of configurations tried and for
  non-normal returns.
- **Not investment advice.** Nothing here is a recommendation to buy or sell any
  security.

There is no "beats the market" claim anywhere in this project. The backtest reports what
it measures, with the overfitting caveat attached.

---

## Installation

Python **3.9+** (3.11+ recommended). The code uses `from __future__ import annotations`
so modern type hints run on 3.9.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies: `pandas`, `numpy`, `scipy`, `yfinance`, `pytest`.

## Usage

Run as a module (recommended) or via the root shim `python run.py <command>`.

```bash
# Rank the universe and list buy candidates (with a per-factor z-score breakdown)
python -m quant_screener.run screen --top 15

# Evaluate SELL / TRIM / HOLD for your open positions
python -m quant_screener.run manage --positions positions.csv

# Walk-forward backtest with SPY and equal-weight benchmarks
python -m quant_screener.run backtest
```

**Offline / deterministic demo.** Yahoo Finance rate-limits anonymous access, and you
may have no network at all. Every command accepts `--offline`, which uses reproducible
**synthetic** geometric-Brownian-motion data so the whole system runs end-to-end with no
network. Synthetic output illustrates the machinery only — it is *not* a claim about any
real strategy.

```bash
python -m quant_screener.run screen   --offline
python -m quant_screener.run backtest --offline
python -m quant_screener.run manage   --positions positions.csv --offline
```

Live fetches are cached under `.cache/` and retried with exponential backoff; a single
bad or rate-limited ticker is dropped rather than crashing the run.

`positions.csv` schema (a sample is included):

```csv
ticker,entry_date,entry_price,shares
AAPL,2024-01-05,181.18,50
```

## Running the tests

```bash
pytest quant_screener/tests -q
```

The suite is fully offline and deterministic. It includes the two non-negotiable
correctness properties: a **no-look-ahead** test (mutating future data must not change
any past ranking) and a **cost-monotonicity** test (higher costs must not increase
returns).

---

## Factors

Every factor returns a single float under one convention: **higher = more attractive**
(signs are flipped where needed). Missing/short inputs return `NaN` rather than raising.

| Factor | Type | Definition | Rationale |
|---|---|---|---|
| `momentum_12_1` | price | ~12-month return skipping the most recent ~21 days | Medium-term trend persists; skipping the last month avoids short-term reversal. |
| `trend_strength` | price | % distance of price above its 200-day MA | Above-trend names are in established uptrends. |
| `low_volatility` | price | −(annualised realised vol of daily log returns) | The low-volatility anomaly; negated so calmer names rank higher. |
| `earnings_yield` | fundamental | `1 / trailingPE` | Cheaper (higher yield) names historically outperform; NaN if P/E ≤ 0. |
| `quality_roe` | fundamental | Return on equity | Profitability / quality proxy. |
| `quality_margin` | fundamental | Net profit margin | Quality proxy. |
| `low_leverage` | fundamental | −(debt / equity) | Lower leverage = lower financial risk; negated. |

Two technical measures are computed but are **not** ranking factors:

| Utility | Role |
|---|---|
| `rsi` | Wilder 14-period RSI, used purely as an **overbought filter** (`buy_candidate = False` above the ceiling). Momentum and mean-reversion disagree, so RSI is never mixed into the composite. |
| `atr` | Wilder 14-period Average True Range, the **volatility unit** the exit engine uses to size stops. |

**Composite scoring.** Each factor is turned into a **winsorised cross-sectional
z-score** (`z = (x − mean) / std`, clipped to ±3σ). The composite is the **weighted mean
of the z-scores a name actually has**, with the weights **renormalised per row** — so a
stock missing a fundamental field is scored on its remaining factors rather than dropped
or penalised. Weights live in [`config.py`](quant_screener/config.py).

---

## Exit rules

Given an open position and current market data, each rule returns SELL / TRIM / HOLD.
`evaluate_position` runs all enabled rules and returns the **highest-urgency** signal.

| Rule | Action | Urgency | Trigger |
|---|---|---|---|
| Hard stop | SELL | highest | Price ≤ the *tighter* of −X% or N×ATR below entry (capital preservation). |
| Chandelier / trailing stop | SELL | high | Price falls N×ATR below the peak since entry; **arms only once in profit**. |
| Trend break | SELL | medium | Close below the 200-day moving average. |
| Time stop | SELL | low | Held longer than N days and still underwater. |
| Signal decay | TRIM | lowest | Live-screen rank percentile falls below the floor. |
| Profit target | TRIM | lowest | Optional hard take-profit above +X% from entry. |

When several fire at once, capital preservation (hard stop) wins over trend/trailing
exits, which win over the time stop, which wins over a discretionary trim. All thresholds
are in [`config.py`](quant_screener/config.py) (`EXIT_CFG`), with per-rule enable flags.

---

## Backtest methodology

The backtester is a **walk-forward, point-in-time-honest** simulation. Its job is to make
the reported numbers trustworthy, which rests on four pillars:

1. **No look-ahead.** At each rebalance date the universe is ranked using **only** data up
   to that date (`rank_at` slices `panel.loc[:as_of]`). This is the single most important
   correctness property in the codebase and is guarded by a dedicated test that fails if
   future data ever leaks into a past ranking.

2. **Price factors only.** The backtest ranks on price factors alone, because yfinance
   fundamentals are **not point-in-time** — today's reported ROE was not knowable years
   ago. Using them would be look-ahead by the back door. (The live screen may use
   fundamentals; the backtest deliberately does not.)

3. **Realistic frictions.** The strategy holds an equal- (or rank-) weighted long
   portfolio of the top-K names, rebalanced monthly. Between rebalances the exit engine
   runs **daily**, so positions can be stopped out early. Transaction cost and slippage
   (configurable basis points) are charged on **every** dollar traded, at rebalances and
   at intra-period exits.

4. **Overfitting discounting.** Two controls, both from López de Prado's *Advances in
   Financial Machine Learning*:

   - **Purged & embargoed cross-validation** (`PurgedKFold`). In a trading backtest each
     observation's "label" is a forward return spanning several bars, so an observation
     just before a test fold has a label that overlaps the test window; training on it
     leaks information and inflates out-of-sample performance. The splitter therefore
     **purges** training observations whose label window overlaps the test fold and
     **embargoes** a band of observations immediately after it.

   - **Deflated Sharpe Ratio** (`deflated_sharpe_ratio`, Bailey & López de Prado). Even
     worthless strategies produce a *best* Sharpe when many are tried. The DSR measures
     the Probabilistic Sharpe Ratio against the **expected maximum Sharpe under the null**
     given the number of configurations tried, and it further penalises negative skew and
     fat tails. Read it as *the probability the Sharpe is genuinely positive rather than
     the luckiest of many tries*: near 1.0 is convincing; ≤ 0.5 is plausibly overfit. **Be
     honest with the trial count** (`BACKTEST_CFG.n_trials`) — every parameter you tuned
     counts.

**Reported metrics.** CAGR, annualised volatility, Sharpe, Sortino, max drawdown, hit
rate, annualised turnover, and the Deflated Sharpe — for the strategy and for two
benchmarks: **buy-and-hold SPY** and a **daily-rebalanced equal-weight** portfolio of the
same universe.

---

## Architecture

```
quant_screener/
  config.py     # universe, weights, screen/exit/backtest params (frozen dataclasses)
  data.py       # data-access layer: cached, retried fetch + synthetic generator
  factors.py    # factor functions + PRICE_FACTORS / FUNDAMENTAL_FACTORS registries
  screener.py   # download, winsorised z-scoring, composite ranking
  exits.py      # Position / ExitSignal / MarketSnapshot + rule engine
  backtest.py   # walk-forward simulation, PurgedKFold, Deflated Sharpe  <-- key module
  run.py        # CLI: screen | manage | backtest
  tests/        # offline, deterministic pytest suite
```

`data.py` is a deliberate addition to the original module list: it isolates all
data-access concerns (cache, retry, synthetic fallback) so `screener.py` stays focused on
scoring.

---

## Limitations (read this)

This is a research scaffold, and its honesty depends on understanding what it does **not**
handle:

- **Survivorship bias.** The universe is a *static, current* list of large-caps
  ([`config.UNIVERSE`](quant_screener/config.py)). Backtesting today's survivors over past
  data flatters results — names that were delisted or fell out of the index are absent. A
  rigorous study needs a point-in-time universe with delisted names included.
- **Non-point-in-time fundamentals.** yfinance `.info` returns *current* fundamentals with
  no as-of history. They are therefore used **only in the live screen**, never in the
  backtest. Do not add them to the backtest ranking.
- **Costs and slippage are modelled, not measured.** A flat basis-point charge per trade
  approximates commission, spread, and impact. Real execution — market impact for larger
  size, borrow costs, partial fills, gaps through stops — is not simulated. Intra-period
  exits fill at that day's close, which is optimistic versus an intraday stop.
- **Data quality.** Adjusted-close history from a free vendor contains errors, gaps, and
  splits/dividends handled imperfectly. Rate limiting can truncate a live run (mitigated
  by caching, retries, and the offline mode).
- **Synthetic mode is illustrative only.** `--offline` uses random-walk data with no real
  structure; its numbers demonstrate the pipeline, not a strategy.
- **In-sample parameters.** The factor weights and exit thresholds were chosen by
  judgement, not optimised out-of-sample. The Deflated Sharpe exists precisely to remind
  you to discount any single configuration's result.

**Bottom line:** treat the backtest as a *methodology demonstration and a factor-sanity
check*, not as evidence of a tradeable edge — and never as a forecast. This system does
not predict prices.
