"""Mean-reversion strategies: Connors RSI(2) and Bollinger / z-score reversion.

Both buy short-term weakness *inside a longer-term uptrend* — the 200-day filter is the
crucial guardrail that stops them from catching falling knives in a genuine downtrend. They
exit fast (on a bounce or a time stop), which keeps holding periods in the swing band and
makes their return stream nearly uncorrelated with the trend/momentum strategies.
"""

from __future__ import annotations

from ..signals import technicals as ta
from .base import Strategy, hold_state
import pandas as pd


class RSI2Reversion(Strategy):
    """Connors-style RSI(2): buy deep short-term oversold within an uptrend.

    Enter long when RSI(2) is below the (low) entry threshold and price is above its
    200-day MA; exit when RSI(2) recovers past the exit threshold, or after ``max_hold``
    bars. RSI(2) is extremely fast, so this fires on 1-3 day dips and holds only days.
    """

    key = "rsi2_reversion"
    allow_short = False

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close = df["Close"]
        rsi2 = ta.rsi(close, p["rsi_len"])
        trend = ta.sma(close, p["trend_ma"])

        entry = ((rsi2 < p["entry"]) & (close > trend)).fillna(False).to_numpy()
        exit_ = (rsi2 > p["exit"]).fillna(False).to_numpy()
        state = hold_state(entry, exit_, max_hold=p["max_hold"])
        return self._frame(df.index, state)

    def explain(self, df: pd.DataFrame, panel=None) -> dict[str, str]:
        p = self.params
        close = df["Close"]
        rsi2 = ta.rsi(close, p["rsi_len"]).iloc[-1]
        trend = ta.sma(close, p["trend_ma"]).iloc[-1]
        last = float(close.iloc[-1])
        out = {}
        if pd.notna(rsi2):
            out[f"RSI({p['rsi_len']}) oversold"] = f"{rsi2:.1f} (entry < {p['entry']:g})"
        if pd.notna(trend):
            out[f"above {p['trend_ma']}d MA (uptrend filter)"] = (
                f"{last:.2f} {'>' if last > trend else '<'} {trend:.2f}")
        return out


class BollingerReversion(Strategy):
    """Buy N sigma below the rolling mean (in an uptrend), exit back at the mean.

    The z-score of price versus its Bollinger mean is the signal: enter when it drops below
    ``-n_sigma`` and price is above its long trend MA; exit when price reverts to the mean
    (z >= 0) or after ``max_hold`` bars.
    """

    key = "bollinger_reversion"
    allow_short = False

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close = df["Close"]
        bands = ta.bollinger(close, p["length"], p["n_sigma"])
        trend = ta.sma(close, p["trend_ma"])

        entry = ((bands["zscore"] <= -p["n_sigma"]) & (close > trend)).fillna(False).to_numpy()
        exit_ = (bands["zscore"] >= 0.0).fillna(False).to_numpy()
        state = hold_state(entry, exit_, max_hold=p["max_hold"])
        return self._frame(df.index, state)

    def explain(self, df: pd.DataFrame, panel=None) -> dict[str, str]:
        p = self.params
        close = df["Close"]
        z = ta.bollinger(close, p["length"], p["n_sigma"])["zscore"].iloc[-1]
        trend = ta.sma(close, p["trend_ma"]).iloc[-1]
        last = float(close.iloc[-1])
        out = {}
        if pd.notna(z):
            out[f"{p['length']}d z-score"] = f"{z:+.2f} (entry <= -{p['n_sigma']:g})"
        if pd.notna(trend):
            out[f"above {p['trend_ma']}d MA (uptrend filter)"] = (
                f"{last:.2f} {'>' if last > trend else '<'} {trend:.2f}")
        return out
