# swing_harness

A research harness that implements, tests, and **combines** a library of classic
swing-trading strategies (holding period ~2 days to ~4 weeks, daily bars).

The objective is **not** to find one magic strategy. It is to maximise out-of-sample,
risk-adjusted return under an explicit risk budget by combining several low-correlation
edges into an ensemble — and to **measure everything honestly**: strict no-look-ahead,
modelled costs, and a Deflated Sharpe Ratio as the headline number.

---

## ⚠️ What this is — and is NOT

- **This system does not predict prices.** Strategies emit rule-based signals on trailing
  data; the `screen` output is a ranking of current setups, not a forecast.
- **A backtest is not a live result.** Slippage, borrow availability, fills, and regime
  change all differ live. The bootstrap CIs and deflated Sharpe exist to keep expectations
  calibrated, not to eliminate the gap.
- **Not investment advice.** Nothing here is a recommendation to buy or sell anything.

There is no "beats the market" claim in this project. When the ensemble fails to beat the
best single strategy out-of-sample, the report says exactly that.

---

## Install & run

Python **3.9+** (3.11+ recommended; the code uses `from __future__ import annotations`).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional, for Engle-Granger cointegration in the pairs strategy:
pip install statsmodels
```

```bash
# Full pipeline: backtest every strategy, rank OOS, build the ensemble, compare
python -m swing_harness.run research

# Single-strategy walk-forward run
python -m swing_harness.run backtest --strategy donchian_breakout

# Today's ensemble swing candidates with $ sizing and initial ATR stop
python -m swing_harness.run screen --equity 100000

# Current ensemble weights + strategy correlation matrix
python -m swing_harness.run ensemble

# 1-7 day opportunity alerts (market features + news catalysts, 0-100 score)
python -m swing_harness.run scan

# Honest historical evaluation of the scanner (event study + walk-forward)
python -m swing_harness.run scan-backtest
```

Every command accepts:

- `--profile moderate|aggressive|max` — the **risk profile** (default: `aggressive`).
  See the profiles table below. A higher vol target amplifies losses exactly as much as
  gains — drawdowns scale with the budget.
- `--offline` — deterministic **synthetic** data (sector-correlated GBM with one injected
  cointegrated pair and realistic overnight gaps). The whole harness, including the test
  suite, runs with **no network and no API keys**. Synthetic numbers exercise the
  machinery only.
- `--period 8y` — history window; `--no-cache` — bypass the on-disk price cache;
  `--plot` — ASCII equity/drawdown charts (deliberately dependency-free).

## Risk profiles

A profile bundles the vol budget, exit posture, and per-strategy overrides into one
named choice. `moderate` is the original v1 configuration, kept intact as the baseline.

| | moderate | aggressive (CLI default) | max | weekly |
|---|---|---|---|---|
| Portfolio vol target | 11% | 20% (≈SPY) | 25% | 20% |
| Per-name vol budget | 20% | 35% | 45% | 35% |
| Max name weight / gross | 20% / 2.0x | 30% / 2.5x | 35% / 3.0x | 30% / 2.5x |
| DD guardrail / de-risk floor | 15% / 40% | 20% / 45% | 25% / 40% | 20% / 45% |
| Time stop | 20d | 20d | 20d | **5d (hard)** |
| Chandelier trail | 3.5×ATR | 5×ATR (winners run) | 5×ATR | 3×ATR |
| Profit target | 6×ATR | **off** | **off** | 4×ATR (bank quick wins) |
| Hard stop | 2.5×ATR | 2.5×ATR (unchanged) | 2.5×ATR | 2.5×ATR |
| xs_momentum basket | top 20% | top 10% (concentrated) | top 10% | top 10%, 1-month RS |
| Strategy lookbacks | default | default | default | shortened (10d channel, 10/30 MAs, 3-mo momentum) |
| Ensemble vol-scale cap | 1.5x | 2.0x | 2.5x | 2.0x |

The **weekly** profile (the strategy desk's default) forces every position out within
5 trading days and shortens each strategy's lookbacks to match. **Cost caveat:** short
holds multiply turnover, so the friction drag is materially higher — judge this
profile only by its own backtest numbers, never by the longer profiles'.

Strategies also expose `explain()` — the current values of their entry conditions vs
thresholds — which powers the desk's per-pick evidence cards. Evidence describes what
the trailing data looked like; it is never a claim about future prices.

The ensemble is additionally **vol-targeted at the mix level**: diversified mixes land
well below their members' vol (measured: 6.6% realised against an 11% target in v1), so
the combined stream is scaled toward the profile's budget using train-window vol only
(causal), capped at the profile's scale cap. A scale above 1.0 is leverage; **financing
costs for that leverage are not modelled** (see limitations).

In this workspace the repo-root `run.py` dispatches `research | backtest | screen |
ensemble` to swing_harness (and `manage`, `quant-screen`, `quant-backtest` to the older
`quant_screener` project).

**Optional news/calendar layer.** Set `NEWSAPI_KEY` / `FINNHUB_KEY` / `ALPHAVANTAGE_KEY`
to enable the sentiment overlay and earnings blackout. With no key set, both are exact
no-ops (there is a test asserting the overlay is the identity function without data).

## Tests

```bash
pytest swing_harness/tests -q
```

Fully offline and deterministic. Includes the two non-negotiables — **no-look-ahead**
(corrupting future bars must leave all historical signals and engine returns
byte-identical, for every strategy) and **cost monotonicity** (higher friction can never
increase returns) — plus per-strategy scenario tests, deflation behaviour, the ensemble
decorrelation filter, and the news no-op.

---

## Strategy library

Each strategy is a `Strategy` subclass emitting signed target states on daily bars, sized
and risk-managed downstream. Parameters live in [config.py](config.py) (`STRATEGY_PARAMS`)
and were set by convention, **not** optimised.

| Key | Idea | Entry | Exit |
|---|---|---|---|
| `ts_momentum` | Time-series momentum | Price > 100d MA **and** 12-1 momentum > 0 | Condition breaks + engine ATR stops |
| `xs_momentum` | Cross-sectional relative strength | Top 20% of universe by 6-month return (skip last month) | Weekly re-rank |
| `rsi2_reversion` | Connors RSI(2) dip-buy | RSI(2) < 10 while price > 200d MA | RSI(2) > 60 or 10-day time stop |
| `bollinger_reversion` | Z-score reversion | Close ≤ −2σ of 20d mean, in uptrend | Reversion to mean or 15-day stop |
| `donchian_breakout` | Volatility breakout | Close > prior 20d high, ADX ≥ 20, volume z ≥ 0.5 | Close < prior 10d low |
| `high52_breakout` | 52-week-high momentum (George & Hwang 2004) | Close ≥ 98% of *prior* 252d high, ADX ≥ 20, volume z ≥ 0.3 | Close < prior 10d low |
| `ma_crossover` | Trend system | 20/50 golden cross with ADX ≥ 15 | Reverse cross |
| `gap` | Gap fade / gap-and-go | Fade >1 ATR gaps on quiet volume; ride volume-confirmed gaps that hold | 5-day time stop + engine stops |
| `pairs` | Cointegration stat-arb | Spread z ≥ 2 on Engle-Granger pairs (formation-window frozen params) | z ≤ 0.5, stop z ≥ 3.5, 20-day stop |
| `+news` overlay | Optional filter on any strategy | Suppress new longs on negative sentiment / earnings window; modest boost on strong catalysts | — (identity without data) |

Confirmation components (ADX, ATR, volume z-score, OBV, Bollinger, Donchian, MACD, RSI)
are reusable functions in [signals/technicals.py](signals/technicals.py) — all strictly
trailing, with Donchian channels shifted one bar so a "breakout" never sees its own bar.

## Risk framework (the "moderate risk" part)

Implemented in [risk/](risk/), applied by the engine in this order:

1. **Per-position sizing** — volatility targeting by default (each name scaled to a 20%
   annualised vol budget); optional **capped-fraction Kelly** (30% of the Kelly estimate,
   hard-capped — never full Kelly, because Kelly on an overestimated edge is ruin); hard
   per-name weight cap.
2. **Correlation-aware limits** — clusters of held names with pairwise return correlation
   > 0.8 (same direction) are shrunk by 1/√(cluster size): correlated bets are one bet and
   are sized like one.
3. **Portfolio vol targeting** — the whole book is scaled toward ~11% annualised vol
   (scale capped at 1.5x so quiet markets cannot silently lever it up), then gross
   exposure is capped.
4. **Drawdown guardrail** — beyond a 15% rolling drawdown the book de-risks linearly, down
   to 40% of normal gross at a 30% drawdown; it re-risks as equity recovers.
5. **Intra-trade exits** ([risk/exits.py](risk/exits.py)) — ATR hard stop (2.5×),
   chandelier trail (profile-dependent, armed only once in profit), 50d trend break,
   optional profit target, and a 20-day time stop that enforces the swing horizon.
   Market-neutral strategies (pairs) manage their own spread-based exits instead —
   directional stops applied per-leg would kill hedges on entry.
6. **Regime gate** — long trend strategies (`ts_momentum`, `xs_momentum`,
   `ma_crossover`, `donchian_breakout`, `high52_breakout`) run at 25% exposure while
   the benchmark closes below its 200d MA. Motivation is *measured*, not theoretical:
   the v1 live run showed trend Sharpe +1.17 in benchmark up-trends vs −2.47 in
   down-trends. The gate is causal (trailing MA only) and covered by its own
   no-look-ahead test. Mean-reversion keeps its per-name trend filter; market-neutral
   strategies are ungated.
6. **Event avoidance** — with calendar data available, new entries within ±2 days of
   earnings are suppressed by the overlay; without it, nothing is filtered (documented
   limitation, not a crash).

## Backtest engine

[backtest/engine.py](backtest/engine.py) is event-driven with strict causality:

- Signals dated *t* use data through *t* only; execution is lagged. Two fill models:
  `next_close` (classic one-bar lag, slippage bps as execution noise — the default) and
  `next_open` (overnight leg on old weights, intraday leg on new).
- Long and short, multi-asset, with the full risk stack above applied in order.
- **Costs inside the return stream**: commission + slippage bps on every weight change
  (including opening and closing the book) and an annualised borrow rate charged daily on
  short gross. Monotonicity is enforced by a test.
- Holding periods are tracked per trade and reported; a test asserts every strategy's
  average stays inside the swing band (1–21 trading days).

## Validation & ensemble methodology

[backtest/validation.py](backtest/validation.py) and
[backtest/ensemble.py](backtest/ensemble.py):

- **Walk-forward analysis** — rolling 504-day train → 126-day test windows. Strategy
  parameters are fixed by convention, so walk-forward is applied where selection actually
  happens: **the ensemble is built on each train window and graded only on the following
  test window.** Concatenated test windows form the OOS stream all reported numbers use.
- **Purged & embargoed K-fold** — swing trades span ~20 bars, so observations adjacent to
  a test fold leak label information; purging and a 2% embargo remove them.
- **Deflated Sharpe Ratio** (Bailey & López de Prado) — the headline metric. Discounts the
  observed Sharpe for the ~30 configurations tried (count in
  `VALIDATION_CFG.n_trials` — keep it honest) and for skew/fat tails. A DSR near 1.0 is
  convincing; ≤ 0.5 is plausibly overfit.
- **Block bootstrap** — 1,000 resamples of the OOS return sequence (10-day blocks preserve
  autocorrelation) produce **distributions** of CAGR and max drawdown, reported as 90% CIs.
- **Regime split** — performance reported separately in up/down-trend and high/low-vol
  regimes (trailing benchmark definitions, so the split is causal).
- **Ensemble construction** — rank strategies by OOS Sortino, require a train-window
  Sortino above the **eligibility bar** (0.5 — added in v4 after persistently-negative
  streams kept slipping into the mix on lucky train windows; measured effect: ensemble
  maxDD improved from −36.7% to −28.4% live), greedily accept while pairwise
  correlation ≤ 0.7 (a deliberately duplicated strategy is excluded — tested), weight
  by **score-over-vol** (`max(Sortino,0)/vol`, each member capped at 40%), cap at 5
  members, then vol-target the mix to the profile budget. Windows where nothing
  qualifies sit in cash. Score-over-vol replaced pure inverse-vol after the v1 live
  run handed the *largest* weight (0.478) to a low-vol stream with a negative OOS
  return. **If the ensemble's OOS deflated Sharpe does not beat the best single
  strategy, the report says so explicitly.**
- **v4 measured decisions** (same-panel 10y A/B): the regime gate stays at 25%
  down-trend exposure — a full cut (0%) tested marginally better on Sharpe/DSR but
  worse on Sortino (0.32 vs 0.35) and max drawdown (−34.8% vs −28.4%), so it was
  **not** adopted. Volatility-scaled xs ranking WAS adopted (ensemble +6.3%/DSR 0.07
  vs +4.7%/0.05 raw). `ts_momentum` owns its trend exit (`trend_exit_ma = 0`) after
  the engine's 50d exit was measured double-exiting under the strategy's 100d MA
  (5.3d holds/125x turnover → 7.1d/104x post-fix).

Benchmarks: buy-and-hold SPY and a daily-rebalanced equal-weight universe portfolio, over
the *same* OOS window.

## Opportunity scanner (1–7 trading days)

`scan` layers a **research screener** on top of the harness: every universe name gets a
**0–100 opportunity score** from seven components — catalyst strength, source
credibility, momentum/relative strength (incl. **sector-relative**, via
`config.SECTORS`), volume confirmation, news sentiment, technical setup (52-week-high
proximity, Donchian position, trend), and expected timing (scheduled earnings inside
the window, catalyst freshness). Weights renormalize over the components that have
data, so a no-news name competes on market features rather than being zero-filled.
Names above the threshold (default 70) become **alerts** carrying: the catalyst with
its publication time and source, a **confirmed / rumored / speculative** flag
(keyword heuristics; unattributed claims default speculative) and a source-credibility
tier (unknown sources default LOW), current price and key technical levels, the
expected catalyst window, a confidence tier, auto-generated **downside risks**, the
exact **invalidation conditions**, a suggested 2.5×ATR stop / vol-targeted size /
profit target from the existing risk stack, and an expiry date.

Risk controls: a **liquidity gate** (min price, min median dollar volume) is on by
default (`--include-illiquid` overrides); a **dedupe ledger** suppresses repeat
alerts for 5 trading days unless the score jumps ≥10 points; alerts **expire** after
3 trading days. Everything persists to `opportunity_alerts.json` (project root),
shared with the Strategy Desk's alerts card.

**Live vs backtest — read carefully.** The live scan enriches with real keyless
yfinance data (headlines, analyst grade changes, the earnings calendar).
`scan-backtest` cannot use any of that honestly: there is **no free point-in-time
news archive**, so historical headline text/sentiment/credibility would be
look-ahead. The backtest instead scores **PIT catalyst proxies** — realized
gap/volume events (strictly PIT) and earnings dates (best-effort PIT: yfinance
returns today's reconstruction, which the vendor can revise). Consequently the
backtest measures the market-feature + realized-event score only; the value of the
live news layer is **unmeasured**, and the report says so. `scan-backtest` reports
per-horizon (1/3/5/7d) win rate and SPY-excess returns gross and net of costs, an
explicit **false-positive rate** (5d excess ≤ 0 OR the 2.5-ATR stop hit first), a
seeded **random-trigger baseline** (same alert count, random placement — the score
must beat chance), per-window walk-forward stability, and an after-cost tradable
simulation with the **deflated Sharpe** as the headline. Sentiment coverage is
headlines-only: **no social-media or search-trend data** exists keyless, and none is
faked. Prior context: this workspace's weekly (5-day) profile measured *negative*
after costs — the scanner inherits that burden of proof and is a research lens, not
a strategy.

## Architecture

```
swing_harness/
  data/        prices.py (cache+retry+synthetic) · news.py · calendar.py (both optional/graceful)
  signals/     technicals.py — trailing indicators + confirmation filters
  strategies/  base.py (Strategy ABC + causal state machines) · momentum · mean_reversion
               breakout · ma_systems · gap · pairs · news_overlay
  risk/        sizing.py · portfolio.py · exits.py
  backtest/    engine.py (core) · costs.py · metrics.py · validation.py · ensemble.py
  opportunity/ catalysts.py (taxonomy/credibility/speculation + keyless yfinance fetch)
               events.py (PIT proxies) · features.py · scoring.py (0-100 + explanations)
               alerts.py (dedupe/staleness/risk fields) · backtest.py (event study + baselines)
  config.py    every tunable, incl. the honesty-critical n_trials
  run.py       CLI: research | backtest | screen | ensemble | scan | scan-backtest
  tests/       offline, deterministic pytest suite (incl. no-look-ahead)
```

---

## Limitations (read this)

- **Survivorship bias.** The universe is a static list of *current* large-caps; delisted
  losers are absent, which flatters every long strategy. A rigorous study needs
  point-in-time membership.
- **Non-point-in-time news/fundamentals.** The news APIs return current archives with
  imperfect historical coverage, and no fundamental data here is as-of-date. The overlay
  is therefore an *optional filter*, never a core signal, and the backtest runs on price
  data alone.
- **Cost assumptions.** Flat bps for commission/slippage and a flat borrow rate are
  approximations. Real costs are state-dependent: impact grows with size, borrow on
  hard-to-locate names can be 10–100× the assumption, and daily-bar fills cannot model
  intraday stop slippage or gaps through stops.
- **Regime dependence.** The regime table shows each edge working in some regimes and
  breaking in others; the walk-forward ensemble adapts slowly (126-day windows) and *will*
  lag regime shifts. Expect the live mix to be wrong at turning points.
- **Deflation is an estimate.** `n_trials=120` is our honest count of configurations
  explored (30 → 60 for v2, → 80 for v3's weekly profile, → 100 for v4's eligibility
  bar / trend-exit ownership / vol-scaled momentum / regime A/B, → 120 for v5's
  opportunity scanner); if you keep experimenting, raise it — every extra trial you
  run makes every historical Sharpe less meaningful.
- **The scanner's news layer is unmeasured.** `scan-backtest` evaluates market
  features + PIT event proxies only; live headline/sentiment/credibility scoring has
  no honest historical test. Earnings dates from yfinance are today's reconstruction
  (vendor-revision caveat), so even that proxy is best-effort PIT.
- **Leverage financing is not modelled.** The ensemble vol-target scale can exceed 1.0
  (levered book, capped per profile). Real margin costs SOFR-plus; at a 1.5–2x scale
  that is a material drag the backtest does not charge.
- **Higher vol is a budget, not an edge.** The aggressive/max profiles scale exposure;
  they amplify losses exactly as much as gains, and expected drawdowns grow
  proportionally. The v2 model changes target *measured* deficiencies (weighting,
  regime bleed) but do not guarantee higher returns — read the deflated Sharpe first.
- **Synthetic mode is illustrative.** `--offline` data is a structured random walk; its
  results demonstrate the pipeline, not any strategy.

**Bottom line:** treat the output as a methodology harness and a relative comparison of
edges under one honest yardstick — not as evidence of a deployable money machine. This
system does not predict prices; backtest ≠ live; not investment advice.
