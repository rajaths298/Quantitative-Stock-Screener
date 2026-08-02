"""Short-horizon (1-7 trading day) opportunity scanner: catalysts, scoring, alerts.

This subpackage layers a *research* screener on top of the harness:

* :mod:`catalysts`  — live yfinance news/analyst/earnings catalysts (keyless), a
  transparent taxonomy + source-credibility tiers + confirmed/rumored/speculative
  labels, and a deterministic synthetic feed for ``--offline`` runs and tests.
* :mod:`events`     — the point-in-time catalyst *proxies* the backtest is allowed to
  use (realized price/volume events, earnings dates). Live headline text is never
  backtested: no free point-in-time news archive exists, and pretending otherwise
  would be look-ahead.
* :mod:`features`   — strictly trailing market features (momentum, volume, volatility,
  gaps, breakouts, sector-relative strength).
* :mod:`scoring`    — the 0-100 opportunity score with a full per-component
  explanation. The score ranks setups; it does not predict prices.
* :mod:`alerts`     — threshold alerts with risk fields, invalidation conditions, a
  dedupe ledger, and staleness expiry.
* :mod:`backtest`   — event-study + walk-forward evaluation with an explicit
  false-positive-rate definition and a random-trigger baseline.
"""
