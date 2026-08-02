"""quant_screener — a research-grade, rule-based systematic stock screener.

This package screens and ranks a stock universe on trailing (cross-sectional)
factors, enforces rule-based exit discipline on open positions, and validates the
ranking factors with a walk-forward, point-in-time-honest backtester.

Design principle: **the system does not predict prices.** The live screen ranks on
trailing data and is *not* a backtest. Every performance claim comes only from the
walk-forward backtester in :mod:`quant_screener.backtest`, with transaction costs
modeled and overfitting explicitly discounted via the deflated Sharpe ratio.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "config",
    "data",
    "factors",
    "screener",
    "exits",
    "backtest",
]
