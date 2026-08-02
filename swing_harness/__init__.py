"""swing_harness — a research harness for building, testing, and combining a library of
proven swing-trading strategies (holding period ~2 days to ~4 weeks, daily bars).

The objective is not one magic strategy. It is to maximise out-of-sample, risk-adjusted
return under an explicit risk budget by combining several low-correlation edges into an
ensemble, and to measure everything honestly: no look-ahead, modelled costs, and a
Deflated Sharpe Ratio that discounts for the number of strategies and parameter sets
tried. **This system does not predict prices; a backtest is not a live result.**
"""

from __future__ import annotations

__version__ = "0.1.0"
