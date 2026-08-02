"""Donchian channel breakout with volatility (ATR/ADX) and volume confirmation.

Buying a new N-day high sounds naive, but the edge (to the extent one exists) lives in the
*filters*: an ADX floor so the breakout happens in a trending regime, and a volume z-score
floor so the move is participated in rather than a thin drift through the level. Exits use
the opposite (shorter) Donchian channel — the classic Turtle-style asymmetric exit that
gives winners room while cutting failed breakouts quickly.
"""

from __future__ import annotations

import pandas as pd

from ..signals import technicals as ta
from .base import Strategy, hold_state


class DonchianBreakout(Strategy):
    """Long on a confirmed break of the prior N-day high; exit on the M-day low.

    Both channels come from :func:`technicals.donchian`, which shifts by one bar so today's
    close is compared to the *prior* channel — a same-bar channel would make every new high
    a self-fulfilling "breakout" (look-ahead).
    """

    key = "donchian_breakout"
    allow_short = False
    regime_gated = True  # long breakouts bleed in benchmark down-trends (measured)

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close = df["Close"]
        entry_ch = ta.donchian(df, p["channel"])
        exit_ch = ta.donchian(df, p["exit_channel"])
        adx = ta.adx(df, p["adx_len"])
        vol_z = ta.volume_zscore(df["Volume"])

        entry = (
            (close > entry_ch["upper"])
            & (adx >= p["adx_min"])
            & (vol_z >= p["vol_z_min"])
        ).fillna(False).to_numpy()
        exit_ = (close < exit_ch["lower"]).fillna(False).to_numpy()
        state = hold_state(entry, exit_)
        return self._frame(df.index, state)

    def explain(self, df: pd.DataFrame, panel=None) -> dict[str, str]:
        p = self.params
        close = float(df["Close"].iloc[-1])
        upper = ta.donchian(df, p["channel"])["upper"].iloc[-1]
        adx = ta.adx(df, p["adx_len"]).iloc[-1]
        vol_z = ta.volume_zscore(df["Volume"]).iloc[-1]
        out = {}
        if pd.notna(upper):
            out[f"close vs prior {p['channel']}d high"] = f"{close:.2f} vs {upper:.2f}"
        if pd.notna(adx):
            out["ADX trend strength"] = f"{adx:.1f} (min {p['adx_min']:g})"
        if pd.notna(vol_z):
            out["volume z-score"] = f"{vol_z:.2f} (min {p['vol_z_min']:g})"
        return out
