"""Gap plays: fade large unsupported gaps, ride volume-confirmed ones.

An overnight gap is information *and* overreaction in unknown proportion. The classical
split: a large gap **without** volume participation tends to fill (fade it), while a gap
**with** heavy volume signals genuine repricing that often continues (go with it). Volume
z-score is the discriminator; when news sentiment is available it can additionally veto or
boost (via the overlay) — but the strategy is fully functional on price/volume alone.

Timing note (no look-ahead): the gap occurs at the *open* of day t. By the close of day t
both the gap size and the day's volume are known, so the signal at close-of-t is causal;
the engine fills it at the next bar. This deliberately trades the multi-day continuation /
fill of the gap, not the intraday move — this is a daily-bar harness.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..signals import technicals as ta
from .base import Strategy, directional_state


class GapPlays(Strategy):
    """Fade unsupported gaps; ride volume-confirmed gaps. Long and short.

    * Gap size = |open - prior close| in ATR units; only gaps > ``gap_atr_mult`` matter.
    * **Fade** (unsupported): volume z < confirmation floor -> position against the gap.
    * **Go** (confirmed): volume z >= floor AND the close held the gap direction -> position
      with the gap.
    * All trades wear a short ``max_hold`` time stop — gap edges decay in days.
    """

    key = "gap"
    allow_short = True

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        open_, close = df["Open"], df["Close"]
        prev_close = close.shift(1)
        atr = ta.atr(df, p["atr_len"])
        vol_z = ta.volume_zscore(df["Volume"])

        gap = (open_ - prev_close) / atr.replace(0.0, np.nan)
        big_up = gap >= p["gap_atr_mult"]
        big_down = gap <= -p["gap_atr_mult"]
        confirmed = vol_z >= p["vol_z_confirm"]
        held_up = close >= open_       # gap direction held into the close
        held_down = close <= open_

        long_entry = (
            (big_down & ~confirmed)              # fade an unsupported gap down
            | (big_up & confirmed & held_up)     # ride a confirmed gap up
        ).fillna(False).to_numpy()
        short_entry = (
            (big_up & ~confirmed)                # fade an unsupported gap up
            | (big_down & confirmed & held_down) # ride a confirmed gap down
        ).fillna(False).to_numpy()

        # Exits are time-driven (max_hold) plus the engine's intra-trade stops; a fresh
        # opposite signal flips the position via the state machine.
        never = np.zeros(len(df), dtype=bool)
        state = directional_state(long_entry, never, short_entry, never,
                                  max_hold=p["max_hold"])
        return self._frame(df.index, state)

    def explain(self, df: pd.DataFrame, panel=None) -> dict[str, str]:
        p = self.params
        open_, close = df["Open"], df["Close"]
        atr = ta.atr(df, p["atr_len"]).iloc[-1]
        vol_z = ta.volume_zscore(df["Volume"]).iloc[-1]
        prev_close = close.shift(1).iloc[-1]
        out = {}
        if pd.notna(atr) and atr > 0 and pd.notna(prev_close):
            gap = (float(open_.iloc[-1]) - float(prev_close)) / float(atr)
            out["latest opening gap"] = f"{gap:+.2f} ATRs (trigger ±{p['gap_atr_mult']:g})"
        if pd.notna(vol_z):
            confirmed = float(vol_z) >= p["vol_z_confirm"]
            out["volume z-score"] = (
                f"{vol_z:.2f} ({'confirmed -> ride' if confirmed else 'unconfirmed -> fade'}"
                f", threshold {p['vol_z_confirm']:g})")
        return out
