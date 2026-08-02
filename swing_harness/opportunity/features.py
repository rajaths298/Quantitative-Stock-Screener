"""Strictly trailing market features for the opportunity scanner.

Every feature at day *t* depends only on data through day *t* (the breakout reference
high is shifted one bar, exactly like ``High52Breakout``), so the score built on them
passes the same future-perturbation test as the strategies. Features come in panel
form (``date x ticker``) for the backtest and as a last-row snapshot for live scans.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import pandas as pd

from .. import config
from ..signals import technicals as ta

FEATURE_NAMES: tuple = (
    "mom_5d", "mom_20d", "rel_20d", "sector_rel_20d",
    "volume_z", "dollar_vol_med",
    "atr_pct", "vol_ratio", "gap_atr",
    "pct_52w_high", "donchian_pos", "above_sma20", "above_sma50",
    "rsi14",
)


def feature_panels(
    panel: Mapping[str, pd.DataFrame],
    benchmark_close: Optional[pd.Series] = None,
    sectors: Mapping[str, str] = config.SECTORS,
) -> dict:
    """``{feature_name: date x ticker DataFrame}`` of trailing features.

    * momentum: 5d/20d returns; ``rel_20d`` = 20d return minus the benchmark's;
      ``sector_rel_20d`` = 20d return minus the mean of same-sector peers (self
      excluded; NaN when a name has no labelled peers).
    * volume: 20d volume z-score; 60d median dollar volume (the liquidity gate).
    * volatility: ATR as % of price; 5d/60d realised-vol expansion ratio.
    * gap: today's overnight gap in prior-ATR units.
    * breakout: close vs the *prior* 252d high; position in the 20d Donchian channel;
      above/below SMA20/50 flags.
    * overextension: RSI(14).
    """
    close = pd.DataFrame({t: df["Close"] for t, df in panel.items()}).sort_index()
    volume = pd.DataFrame({t: df["Volume"] for t, df in panel.items()}).reindex(close.index)

    out: dict = {}
    out["mom_5d"] = close.pct_change(5, fill_method=None)
    out["mom_20d"] = close.pct_change(20, fill_method=None)

    if benchmark_close is not None and len(benchmark_close):
        bench_ret = benchmark_close.sort_index().pct_change(20, fill_method=None)
        bench_ret = bench_ret.reindex(close.index).ffill()
        out["rel_20d"] = out["mom_20d"].sub(bench_ret, axis=0)
    else:
        out["rel_20d"] = pd.DataFrame(np.nan, index=close.index, columns=close.columns)

    # Sector-relative: subtract the mean 20d return of labelled same-sector peers.
    sector_rel = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    by_sector: dict = {}
    for t in close.columns:
        label = sectors.get(t)
        if label is not None:
            by_sector.setdefault(label, []).append(t)
    for label, members in by_sector.items():
        if len(members) < 2:
            continue
        block = out["mom_20d"][members]
        total, n = block.sum(axis=1), block.notna().sum(axis=1)
        for t in members:
            peers_mean = (total - block[t].fillna(0.0)) / (n - block[t].notna()).replace(0, np.nan)
            sector_rel[t] = block[t] - peers_mean
    out["sector_rel_20d"] = sector_rel

    out["volume_z"] = volume.apply(ta.volume_zscore)
    out["dollar_vol_med"] = (close * volume).rolling(60, min_periods=20).median()

    atr = pd.DataFrame({t: ta.atr(df) for t, df in panel.items()}).reindex(close.index)
    out["atr_pct"] = atr / close
    vol_5 = close.apply(lambda s: ta.realized_vol(s, 5))
    vol_60 = close.apply(lambda s: ta.realized_vol(s, 60))
    out["vol_ratio"] = vol_5 / vol_60.replace(0.0, np.nan)

    open_ = pd.DataFrame({t: df["Open"] for t, df in panel.items()}).reindex(close.index)
    out["gap_atr"] = (open_ - close.shift(1)) / atr.shift(1).replace(0.0, np.nan)

    prior_high = close.rolling(252, min_periods=252).max().shift(1)
    out["pct_52w_high"] = close / prior_high
    don_pos = {}
    for t, df in panel.items():
        ch = ta.donchian(df, 20)
        width = (ch["upper"] - ch["lower"]).replace(0.0, np.nan)
        don_pos[t] = (df["Close"] - ch["lower"]) / width
    out["donchian_pos"] = pd.DataFrame(don_pos).reindex(close.index)
    sma20 = close.rolling(20, min_periods=20).mean()
    sma50 = close.rolling(50, min_periods=50).mean()
    out["above_sma20"] = (close > sma20).astype(float).where(sma20.notna())
    out["above_sma50"] = (close > sma50).astype(float).where(sma50.notna())

    out["rsi14"] = close.apply(ta.rsi)
    return out


def latest_features(
    panel: Mapping[str, pd.DataFrame],
    benchmark_close: Optional[pd.Series] = None,
    sectors: Mapping[str, str] = config.SECTORS,
) -> pd.DataFrame:
    """Last-row snapshot: one row per ticker, one column per feature (live scans)."""
    panels = feature_panels(panel, benchmark_close, sectors)
    return pd.DataFrame({name: frame.iloc[-1] for name, frame in panels.items()})


def latest_levels(df: pd.DataFrame) -> dict:
    """Key technical levels for one name's alert payload (all trailing).

    Support/resistance are the *prior* 20-day extremes (today's bar excluded), the
    same construction as the Donchian exits.
    """
    close = df["Close"]
    ch = ta.donchian(df, 20)
    high_52w = close.rolling(252, min_periods=100).max().shift(1)
    sma20 = close.rolling(20, min_periods=20).mean()
    sma50 = close.rolling(50, min_periods=50).mean()

    def _last(series: pd.Series) -> Optional[float]:
        v = series.iloc[-1]
        return round(float(v), 2) if pd.notna(v) else None

    return {
        "support_20d": _last(ch["lower"]),
        "resistance_20d": _last(ch["upper"]),
        "sma20": _last(sma20),
        "sma50": _last(sma50),
        "high_52w": _last(high_52w),
        "trigger_day_low": _last(df["Low"]),
    }
