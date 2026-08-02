"""Factor definitions — price (technical) and fundamental.

Every factor returns a single ``float`` under one firm convention: **higher is more
attractive.** Where the natural quantity runs the other way (volatility, leverage) the
sign is flipped so the composite can always be a plain weighted mean. When the input is
too short or a field is missing, a factor returns ``float('nan')`` rather than raising,
so a single bad name never derails a cross-sectional run.

Two of the technical functions — :func:`rsi` and :func:`atr` — are deliberately *not*
ranking factors. RSI is an overbought filter (momentum and mean-reversion disagree, so
mixing them into one score is incoherent); ATR is the volatility unit the exit engine
uses to size stops. They are exposed as standalone functions, not placed in
``PRICE_FACTORS``.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd

NAN = float("nan")

# Default look-back windows (trading days).
MOMENTUM_LOOKBACK = 252   # ~12 months
MOMENTUM_SKIP = 21        # ~1 month, skipped to avoid short-term reversal
TREND_MA = 200
VOL_WINDOW = 252
RSI_PERIOD = 14
ATR_PERIOD = 14


# ---------------------------------------------------------------------------
# Price / technical factors (operate on a Series of adjusted closes)
# ---------------------------------------------------------------------------
def momentum_12_1(
    close: pd.Series,
    lookback: int = MOMENTUM_LOOKBACK,
    skip: int = MOMENTUM_SKIP,
) -> float:
    """12-1 momentum: total return over ~12 months, skipping the most recent ~21 days.

    The most recent month is skipped because very short-term returns tend to *reverse*
    (bid-ask bounce, liquidity effects); excluding them isolates the persistent
    medium-term trend that the momentum literature documents. Higher = stronger
    trailing trend = more attractive.

    Returns NaN unless at least ``lookback + 1`` observations are present.
    """
    if close is None or len(close) < lookback + 1:
        return NAN
    recent = float(close.iloc[-(skip + 1)])   # price ~`skip` days before the last bar
    past = float(close.iloc[-(lookback + 1)])  # price ~`lookback` days before the last bar
    if past == 0 or not np.isfinite(past) or not np.isfinite(recent):
        return NAN
    return recent / past - 1.0


def trend_strength(close: pd.Series, ma: int = TREND_MA) -> float:
    """Percentage distance of the latest price above its ``ma``-day moving average.

    A positive value means the name trades above its long-term trend line. Expressed
    in percent so it is human-readable in the CLI breakdown. Higher = more attractive.

    Returns NaN unless at least ``ma`` observations are present.
    """
    if close is None or len(close) < ma:
        return NAN
    sma = float(close.iloc[-ma:].mean())
    last = float(close.iloc[-1])
    if sma == 0 or not np.isfinite(sma) or not np.isfinite(last):
        return NAN
    return (last / sma - 1.0) * 100.0


def low_volatility(close: pd.Series, window: int = VOL_WINDOW, min_obs: int = 20) -> float:
    """Negated annualised realised volatility of daily log returns.

    The low-volatility anomaly says lower-risk names have historically earned
    competitive risk-adjusted returns, so *lower* volatility should rank *higher*; the
    value is negated to preserve the "higher is better" convention. Uses up to the last
    ``window`` returns.

    Returns NaN if fewer than ``min_obs`` returns are available.
    """
    if close is None or len(close) < min_obs + 1:
        return NAN
    rets = np.log(close.astype(float)).diff().dropna()
    rets = rets.iloc[-window:]
    if len(rets) < min_obs:
        return NAN
    vol = float(rets.std(ddof=1)) * math.sqrt(252.0)
    if not np.isfinite(vol):
        return NAN
    return -vol


def rsi(close: pd.Series, period: int = RSI_PERIOD) -> float:
    """Wilder's ``period``-day RSI (0-100). Overbought **filter**, not a ranking factor.

    Uses Wilder's smoothing: the first average gain/loss is a simple mean of the first
    ``period`` deltas, then each subsequent value is ``(prev*(period-1) + new)/period``.
    This is the canonical definition, so values match standard charting references.

    Returns NaN unless at least ``period + 1`` observations are present. Returns 100.0
    when there are no down-moves in the window (RSI's limit).
    """
    if close is None or len(close) < period + 1:
        return NAN
    delta = close.astype(float).diff().dropna()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = float(gain.iloc[:period].mean())
    avg_loss = float(loss.iloc[:period].mean())
    for g, l in zip(gain.iloc[period:].to_numpy(), loss.iloc[period:].to_numpy()):
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def atr(ohlc: pd.DataFrame, period: int = ATR_PERIOD) -> float:
    """Wilder's Average True Range — the volatility unit used to size exit stops.

    True range is ``max(high-low, |high-prev_close|, |low-prev_close|)``; ATR is its
    Wilder-smoothed average, so it accounts for gaps. Returns the *latest* ATR value.

    Requires ``High``/``Low``/``Close`` columns and at least ``period + 1`` rows;
    otherwise NaN.
    """
    if ohlc is None or len(ohlc) < period + 1:
        return NAN
    if not {"High", "Low", "Close"}.issubset(ohlc.columns):
        return NAN
    high = ohlc["High"].astype(float)
    low = ohlc["Low"].astype(float)
    close = ohlc["Close"].astype(float)
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1).dropna()
    if len(true_range) < period:
        return NAN

    atr_val = float(true_range.iloc[:period].mean())
    for tr in true_range.iloc[period:].to_numpy():
        atr_val = (atr_val * (period - 1) + tr) / period
    return atr_val


# ---------------------------------------------------------------------------
# Fundamental factors (operate on a yfinance ``.info``-style mapping)
# ---------------------------------------------------------------------------
def _num(value: object) -> float:
    """Coerce a fundamental field to float, mapping missing/invalid values to NaN."""
    if value is None or isinstance(value, bool):
        return NAN
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return NAN
    return f if np.isfinite(f) else NAN


def earnings_yield(info: dict) -> float:
    """Trailing earnings yield ``1 / trailingPE``. Higher (cheaper) = more attractive.

    Returns NaN if the P/E is missing or non-positive (a negative P/E means negative
    earnings, for which an earnings yield is not meaningful).
    """
    pe = _num(info.get("trailingPE"))
    if not np.isfinite(pe) or pe <= 0:
        return NAN
    return 1.0 / pe


def quality_roe(info: dict) -> float:
    """Return on equity — a profitability/quality proxy. Higher = more attractive."""
    return _num(info.get("returnOnEquity"))


def quality_margin(info: dict) -> float:
    """Net profit margin — a quality proxy. Higher = more attractive."""
    return _num(info.get("profitMargins"))


def low_leverage(info: dict) -> float:
    """Negated debt-to-equity. Lower leverage ranks higher, so the value is negated."""
    d2e = _num(info.get("debtToEquity"))
    if not np.isfinite(d2e):
        return NAN
    return -d2e


# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------
# Only these price factors enter the composite score (RSI/ATR are excluded on purpose).
PRICE_FACTORS: dict[str, Callable[[pd.Series], float]] = {
    "momentum_12_1": momentum_12_1,
    "trend_strength": trend_strength,
    "low_volatility": low_volatility,
}

FUNDAMENTAL_FACTORS: dict[str, Callable[[dict], float]] = {
    "earnings_yield": earnings_yield,
    "quality_roe": quality_roe,
    "quality_margin": quality_margin,
    "low_leverage": low_leverage,
}
