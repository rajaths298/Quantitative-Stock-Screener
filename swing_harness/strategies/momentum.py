"""Momentum strategies: time-series (trend) and cross-sectional (relative strength).

Both exploit the well-documented tendency of recent relative winners to keep winning over
horizons of weeks to months. The time-series version is single-name (trend-following); the
cross-sectional version ranks the whole universe and holds the leaders. They are kept
separate because they express different, only-partly-correlated versions of the same edge —
useful diversifiers for the ensemble.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.prices import close_panel
from ..signals import technicals as ta
from .base import Strategy, hold_state, rebalance_dates


class TimeSeriesMomentum(Strategy):
    """Long when price is above its trend MA *and* 12-1 momentum is positive.

    12-1 momentum (12-month return skipping the last month) filters out short-term
    reversal. The position is held while both conditions hold; the engine's ATR trailing
    stop provides the volatility-aware exit on top of the trend-break exit here.
    """

    key = "ts_momentum"
    allow_short = False
    regime_gated = True  # long trend exposure bleeds in benchmark down-trends (measured)
    # The strategy's own exit IS a trend break (close < its 100d MA). The engine's
    # shorter 50d trend-break was double-exiting on top of it — measured churn of
    # 5.3d holds / 125x turnover on a trend strategy — so it is disabled here.
    trend_exit_ma = 0

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close = df["Close"]
        ma = ta.sma(close, p["ma_len"])
        # 12-1 momentum: return from t-lookback to t-skip, all trailing.
        mom = close.shift(p["mom_skip"]) / close.shift(p["mom_lookback"]) - 1.0

        long_ok = (close > ma) & (mom > 0)
        exit_ = (close < ma) | (mom <= 0)
        entry = long_ok.fillna(False).to_numpy()
        state = hold_state(entry, exit_.fillna(False).to_numpy())
        return self._frame(df.index, state)

    def explain(self, df: pd.DataFrame, panel=None) -> dict[str, str]:
        p = self.params
        close = df["Close"]
        ma = ta.sma(close, p["ma_len"]).iloc[-1]
        last = float(close.iloc[-1])
        mom = (close.shift(p["mom_skip"]) / close.shift(p["mom_lookback"]) - 1.0).iloc[-1]
        out = {}
        if pd.notna(mom):
            months = round((p["mom_lookback"] - p["mom_skip"]) / 21)
            out[f"~{months}-month momentum (skip {p['mom_skip']}d)"] = f"{mom:+.1%} (entry > 0)"
        if pd.notna(ma):
            out[f"price vs {p['ma_len']}d MA"] = (
                f"{last:.2f} {'>' if last > ma else '<'} {ma:.2f} "
                f"({(last / ma - 1.0):+.1%})")
        return out


class High52Breakout(Strategy):
    """Long a confirmed push into the 52-week-high zone; exit on a 10-day low.

    George & Hwang (2004) document that proximity to the 52-week high carries momentum
    information beyond past returns: anchoring makes traders under-react near a salient
    high, so names pressing into that zone tend to continue. As a swing entry: go long
    when the close reaches ``proximity`` (e.g. 98%) of the *prior* 252-day high with
    ADX and volume confirmation; exit on a close below the prior 10-day low (the same
    asymmetric Turtle-style exit as the Donchian system).

    Causality: the reference high is ``rolling_max(close, 252).shift(1)`` — today's own
    bar can never be the high it "breaks", which would be look-ahead.
    """

    key = "high52_breakout"
    allow_short = False
    regime_gated = True  # a 52w-high push against a falling market is a poor bet (measured)

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close = df["Close"]
        prior_high = close.rolling(p["lookback"], min_periods=p["lookback"]).max().shift(1)
        adx = ta.adx(df, p["adx_len"])
        vol_z = ta.volume_zscore(df["Volume"])
        exit_ch = ta.donchian(df, p["exit_channel"])

        entry = (
            (close >= prior_high * p["proximity"])
            & (adx >= p["adx_min"])
            & (vol_z >= p["vol_z_min"])
        ).fillna(False).to_numpy()
        exit_ = (close < exit_ch["lower"]).fillna(False).to_numpy()
        state = hold_state(entry, exit_)
        return self._frame(df.index, state)

    def explain(self, df: pd.DataFrame, panel=None) -> dict[str, str]:
        p = self.params
        close = df["Close"]
        prior_high = close.rolling(p["lookback"], min_periods=p["lookback"]).max().shift(1).iloc[-1]
        adx = ta.adx(df, p["adx_len"]).iloc[-1]
        vol_z = ta.volume_zscore(df["Volume"]).iloc[-1]
        last = float(close.iloc[-1])
        out = {}
        if pd.notna(prior_high) and prior_high > 0:
            out["% of prior 52-week high"] = (
                f"{last / prior_high:.1%} (entry >= {p['proximity']:.0%})")
        if pd.notna(adx):
            out["ADX trend strength"] = f"{adx:.1f} (min {p['adx_min']:g})"
        if pd.notna(vol_z):
            out["volume z-score"] = f"{vol_z:.2f} (min {p['vol_z_min']:g})"
        return out


class CrossSectionalMomentum(Strategy):
    """Rank the universe by relative strength and hold the top decile, rebalanced weekly.

    Relative strength: capital rotates to the strongest names. With ``vol_adjust``
    (default), the ranking score is **return / realised vol** over the same window —
    volatility-scaled momentum (Barroso & Santa-Clara 2015). Raw-return ranking
    measured *negative* live under concentration because it crowns the most extreme
    movers, not the most reliable ones; scaling by vol prefers steady strength and is
    the documented mitigation for momentum's crash-prone tail. Weights are equal
    across the selected leaders and held constant between weekly rebalances.
    """

    key = "xs_momentum"
    allow_short = False
    regime_gated = True  # relative strength is still net-long the market

    def _score_panel(self, close: pd.DataFrame) -> pd.DataFrame:
        """Trailing ranking score per name: return/vol (or raw return).

        Degenerate inputs (zero-vol synthetic series) fall back to the raw return so
        ranking never divides by zero — on real data vol is always positive.
        """
        p = self.params
        mom = close.shift(p["skip"]) / close.shift(p["skip"] + p["lookback"]) - 1.0
        if not p.get("vol_adjust", True):
            return mom
        vol = close.pct_change(fill_method=None).rolling(
            p["lookback"], min_periods=max(p["lookback"] // 2, 10)).std(ddof=1)
        return (mom / vol.replace(0.0, np.nan)).fillna(mom)

    def target_positions(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        p = self.params
        close = close_panel(panel)
        if close.empty:
            return pd.DataFrame()
        score = self._score_panel(close)

        weights = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        for d in rebalance_dates(close.index, p["rebalance"]):
            row = score.loc[d].dropna()
            if len(row) < 5:
                continue
            k = max(1, int(round(len(row) * p["top_decile"])))
            winners = row.sort_values(ascending=False).head(k).index
            w = pd.Series(0.0, index=close.columns)
            w[winners] = 1.0 / k
            weights.loc[d] = w
        # Persist each rebalance's full weight vector until the next rebalance.
        return weights.ffill().fillna(0.0)

    def explain(self, df: pd.DataFrame, panel=None) -> dict[str, str]:
        """Cross-sectional evidence: return, vol, the ranking score, and panel rank."""
        p = self.params
        close = df["Close"]
        ret = (close.shift(p["skip"]) / close.shift(p["skip"] + p["lookback"]) - 1.0).iloc[-1]
        out = {}
        months = max(round(p["lookback"] / 21), 1)
        if pd.notna(ret):
            out[f"{months}-month return (skip {p['skip']}d)"] = f"{ret:+.1%}"
        if p.get("vol_adjust", True):
            vol = close.pct_change(fill_method=None).rolling(
                p["lookback"], min_periods=max(p["lookback"] // 2, 10)).std(ddof=1).iloc[-1]
            if pd.notna(vol) and vol > 0 and pd.notna(ret):
                out["window volatility (ann.)"] = f"{vol * (252 ** 0.5):.0%}"
                out["vol-adjusted score"] = f"{float(ret) / float(vol):.1f} (return / vol)"
        if panel:
            score_last = self._score_panel(close_panel(panel)).iloc[-1].dropna()
            # Locate this name in the panel by series identity (explain receives the
            # frame, not the ticker).
            mine = next((t for t, other in panel.items()
                         if other is df or other["Close"].equals(close)), None)
            if mine is not None and mine in score_last.index:
                rank = 1 + int((score_last > score_last[mine]).sum())
                out["relative-strength rank"] = (
                    f"{rank} of {len(score_last)} (top {p['top_decile']:.0%} held, "
                    f"{'vol-adjusted' if p.get('vol_adjust', True) else 'raw return'})")
        return out
