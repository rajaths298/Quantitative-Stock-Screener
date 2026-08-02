"""Moving-average crossover / trend systems.

The classic fast/slow MA crossover, gated by an ADX trend-strength floor. The ADX filter
is the important part: raw crossovers whipsaw badly in range-bound markets, and demanding
a minimum ADX means the system only trades when a directional trend measurably exists.
This gives a slower, longer-holding trend expression than Donchian breakout — related but
not identical, which is exactly what the ensemble's correlation filter is there to judge.
"""

from __future__ import annotations

import pandas as pd

from ..signals import technicals as ta
from .base import Strategy, hold_state


class MACrossover(Strategy):
    """Long while the fast MA is above the slow MA and ADX confirms a trend.

    Enter when the fast MA crosses above the slow MA with ADX at/above the floor; exit on
    the reverse cross. The ADX gate applies at *entry* only — once in a trend we let the
    crossover itself decide the exit, otherwise a mid-trend ADX lull would shake out good
    positions.
    """

    key = "ma_crossover"
    allow_short = False
    regime_gated = True  # long trend systems bleed in benchmark down-trends (measured)

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close = df["Close"]
        fast = ta.sma(close, p["fast"])
        slow = ta.sma(close, p["slow"])
        adx = ta.adx(df, p["adx_len"])

        cross_up = (fast > slow) & (fast.shift(1) <= slow.shift(1))
        entry = (cross_up & (adx >= p["adx_min"])).fillna(False).to_numpy()
        exit_ = (fast < slow).fillna(False).to_numpy()
        state = hold_state(entry, exit_)
        return self._frame(df.index, state)

    def explain(self, df: pd.DataFrame, panel=None) -> dict[str, str]:
        p = self.params
        close = df["Close"]
        fast = ta.sma(close, p["fast"]).iloc[-1]
        slow = ta.sma(close, p["slow"]).iloc[-1]
        adx = ta.adx(df, p["adx_len"]).iloc[-1]
        out = {}
        if pd.notna(fast) and pd.notna(slow):
            out[f"{p['fast']}d MA vs {p['slow']}d MA"] = (
                f"{fast:.2f} {'>' if fast > slow else '<'} {slow:.2f}")
        if pd.notna(adx):
            out["ADX trend strength"] = f"{adx:.1f} (entry min {p['adx_min']:g})"
        return out
