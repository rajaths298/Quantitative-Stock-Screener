"""Reusable technical indicators and confirmation filters.

Every function here is **strictly trailing**: the value at day *t* depends only on data
through day *t*. There are no centred windows, no back-fills, and Donchian channels are
shifted so a "breakout" compares today's close to the *prior* channel. This discipline is
what lets the no-look-ahead test pass — indicators can never see the future.

Wilder-smoothed indicators (RSI, ATR, ADX) use the recursive moving average
``ewm(alpha=1/n, adjust=False)``, which matches standard charting-package values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Moving averages / returns / volatility
# ---------------------------------------------------------------------------
def sma(series: pd.Series, length: int) -> pd.Series:
    """Simple moving average over a trailing window."""
    return series.rolling(length, min_periods=length).mean()


def ema(series: pd.Series, length: int) -> pd.Series:
    """Exponential moving average (adjust=False so it is a causal recursion)."""
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def roc(series: pd.Series, length: int) -> pd.Series:
    """Rate of change (total return) over ``length`` bars."""
    return series.pct_change(length, fill_method=None)


def realized_vol(close: pd.Series, length: int = 20, annualize: bool = True) -> pd.Series:
    """Trailing realised volatility of daily log returns."""
    log_ret = np.log(close).diff()
    vol = log_ret.rolling(length, min_periods=length).std(ddof=1)
    return vol * np.sqrt(252.0) if annualize else vol


def rolling_zscore(series: pd.Series, length: int) -> pd.Series:
    """Trailing z-score: (x - rolling mean) / rolling std."""
    mean = series.rolling(length, min_periods=length).mean()
    std = series.rolling(length, min_periods=length).std(ddof=1)
    return (series - mean) / std.replace(0.0, np.nan)


# ---------------------------------------------------------------------------
# Oscillators
# ---------------------------------------------------------------------------
def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """Wilder's RSI (0-100). Low = oversold, high = overbought."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    # When there are no losses in the window RSI is defined as 100.
    out = out.where(avg_loss != 0, 100.0)
    return out


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """MACD line, signal line, and histogram."""
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "hist": macd_line - signal_line}
    )


# ---------------------------------------------------------------------------
# Volatility / trend strength
# ---------------------------------------------------------------------------
def true_range(df: pd.DataFrame) -> pd.Series:
    """True range = max(H-L, |H-prevC|, |L-prevC|)."""
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Wilder's Average True Range — the volatility unit for stops and sizing."""
    tr = true_range(df)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def adx(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Wilder's Average Directional Index (0-100): higher = stronger trend, either way.

    Used as a trend-strength confirmation filter (e.g. only take breakouts when ADX is
    above a floor, so range-bound noise is skipped).
    """
    high, low = df["High"], df["Low"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm = pd.Series(plus_dm, index=df.index)
    minus_dm = pd.Series(minus_dm, index=df.index)

    atr_ = true_range(df).ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean() / atr_
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean() / atr_
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


# ---------------------------------------------------------------------------
# Bands / channels
# ---------------------------------------------------------------------------
def bollinger(close: pd.Series, length: int = 20, n_sigma: float = 2.0) -> pd.DataFrame:
    """Bollinger bands with %B and the standardized distance from the mean.

    ``zscore`` is how many rolling sigmas the close sits from its mean — the signal the
    z-score reversion strategy trades on.
    """
    mid = close.rolling(length, min_periods=length).mean()
    std = close.rolling(length, min_periods=length).std(ddof=1)
    upper = mid + n_sigma * std
    lower = mid - n_sigma * std
    z = (close - mid) / std.replace(0.0, np.nan)
    pct_b = (close - lower) / (upper - lower).replace(0.0, np.nan)
    return pd.DataFrame(
        {"mid": mid, "upper": upper, "lower": lower, "pct_b": pct_b, "zscore": z}
    )


def donchian(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    """Donchian channel from the *prior* ``length`` bars.

    The high/low bands are shifted by one bar so a breakout test (``close > upper``)
    compares today's close to the highest high of the days *before* today — never
    including today's own bar, which would be look-ahead.
    """
    upper = df["High"].rolling(length, min_periods=length).max().shift(1)
    lower = df["Low"].rolling(length, min_periods=length).min().shift(1)
    mid = (upper + lower) / 2.0
    return pd.DataFrame({"upper": upper, "lower": lower, "mid": mid})


# ---------------------------------------------------------------------------
# Volume
# ---------------------------------------------------------------------------
def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-balance volume: cumulative volume signed by daily price direction."""
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def volume_zscore(volume: pd.Series, length: int = 20) -> pd.Series:
    """Trailing z-score of volume — a confirmation filter for breakouts and gaps."""
    return rolling_zscore(volume, length)
