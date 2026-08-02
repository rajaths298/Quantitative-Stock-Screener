"""Cross-sectional screener: fetch, score, and rank a universe.

The screen is purely *relative* and *trailing*. It answers "which names look strongest
right now versus their peers?" — never "which names will go up?". Each factor is turned
into a cross-sectional z-score so heterogeneous units (a percent, a ratio, a volatility)
become comparable, outliers are winsorised, and the composite is a weighted mean of the
z-scores a name actually has.

Why z-score at all? Because raw factor values live on wildly different scales; averaging
a P/E-derived yield with a 200-day trend percentage directly would let whichever factor
has the larger numeric spread dominate. Standardising each factor cross-sectionally puts
them on equal footing before weighting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, data, factors


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def download_history(
    tickers: list[str],
    period: str,
    *,
    offline: bool = False,
    cache: bool = True,
    min_rows: int = config.SCREEN_CFG.min_rows,
) -> dict[str, pd.DataFrame]:
    """Fetch OHLC history and drop names with fewer than ``min_rows`` bars.

    Delegates the messy fetch/cache/retry logic to :mod:`quant_screener.data`. Names
    with too little history to support the price factors are removed here so downstream
    scoring never has to special-case them.
    """
    raw = data.get_prices(tickers, period, offline=offline, cache=cache)
    return {t: df for t, df in raw.items() if len(df) >= min_rows}


# ---------------------------------------------------------------------------
# Scoring primitives
# ---------------------------------------------------------------------------
def winsorized_zscore(series: pd.Series, sigma: float = config.SCREEN_CFG.winsor_sigma) -> pd.Series:
    """Cross-sectional z-score of ``series``, clipped to +/- ``sigma`` standard devs.

    Standardising makes factors comparable; clipping (winsorising) stops a single
    extreme name from dominating the composite. NaNs are preserved so a missing factor
    stays missing (the composite handles that via weight renormalisation). If the
    cross-section has no dispersion, every present value maps to a neutral 0.
    """
    s = series.astype(float)
    mean = s.mean(skipna=True)
    std = s.std(ddof=0, skipna=True)  # population std: a true z-score across the universe
    if not np.isfinite(std) or std == 0:
        z = pd.Series(np.where(s.isna(), np.nan, 0.0), index=s.index)
        return z
    z = (s - mean) / std
    return z.clip(-sigma, sigma)


def composite_score(zframe: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Per-row weighted mean of available z-scores, with weight renormalisation.

    For each name the composite is ``sum(w_i * z_i) / sum(w_i)`` taken only over the
    factors that name actually has. This renormalisation is the key fairness property:
    a stock missing, say, ``debtToEquity`` is scored on its remaining factors rather
    than being penalised with a zero or dropped entirely. A name with *no* available
    factors gets NaN.
    """
    cols = [c for c in weights if c in zframe.columns]
    if not cols:
        return pd.Series(np.nan, index=zframe.index)
    w = np.array([weights[c] for c in cols], dtype=float)
    z = zframe[cols].to_numpy(dtype=float)
    present = np.isfinite(z)
    weighted = np.where(present, z, 0.0) * np.where(present, w[None, :], 0.0)
    denom = (present * w[None, :]).sum(axis=1)
    numer = weighted.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        comp = np.where(denom > 0, numer / denom, np.nan)
    return pd.Series(comp, index=zframe.index)


# ---------------------------------------------------------------------------
# Factor assembly
# ---------------------------------------------------------------------------
def compute_factor_frame(
    prices: dict[str, pd.DataFrame],
    infos: dict[str, dict] | None = None,
) -> pd.DataFrame:
    """Build a raw ``ticker x factor`` frame plus an ``rsi`` column.

    Price factors are evaluated on each name's adjusted-close series; fundamental
    factors on its ``.info`` mapping (missing → NaN). RSI is included as a column but
    used only as a filter, never scored.
    """
    infos = infos or {}
    rows: dict[str, dict[str, float]] = {}
    for ticker, df in prices.items():
        close = df["Close"]
        row: dict[str, float] = {}
        for name, fn in factors.PRICE_FACTORS.items():
            row[name] = fn(close)
        info = infos.get(ticker, {})
        for name, fn in factors.FUNDAMENTAL_FACTORS.items():
            row[name] = fn(info)
        row["rsi"] = factors.rsi(close)
        rows[ticker] = row
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame.from_dict(rows, orient="index")


# ---------------------------------------------------------------------------
# The screen
# ---------------------------------------------------------------------------
def rank_frame(
    factor_frame: pd.DataFrame,
    weights: dict[str, float] = config.FACTOR_WEIGHTS,
    screen_cfg: config.ScreenCfg = config.SCREEN_CFG,
) -> pd.DataFrame:
    """Turn a raw factor frame into a ranked screen.

    Produces, for each name: winsorised z-scores per factor (``z_*`` columns), the
    ``composite`` weighted-mean score, ``rank_pct`` in ``[0, 1]`` with ``1`` = best,
    and a ``buy_candidate`` flag that excludes overbought names (RSI above the ceiling).
    Raw factor columns and ``rsi`` are retained for the CLI breakdown.
    """
    factor_names = [c for c in weights if c in factor_frame.columns]
    zcols = {f"z_{name}": winsorized_zscore(factor_frame[name], screen_cfg.winsor_sigma)
             for name in factor_names}
    zframe = pd.DataFrame(zcols)
    # composite_score keys off the un-prefixed factor names.
    zframe_for_composite = zframe.rename(columns=lambda c: c[2:])
    composite = composite_score(zframe_for_composite, weights)

    out = factor_frame.copy()
    out = out.join(zframe)
    out["composite"] = composite
    # rank_pct: 1 = best. Names with NaN composite get NaN rank.
    out["rank_pct"] = out["composite"].rank(pct=True, ascending=True)
    rsi = out["rsi"] if "rsi" in out.columns else pd.Series(np.nan, index=out.index)
    out["buy_candidate"] = out["composite"].notna() & ~(rsi > screen_cfg.rsi_ceiling)

    ordered_front = ["composite", "rank_pct", "buy_candidate", "rsi"]
    rest = [c for c in out.columns if c not in ordered_front]
    out = out[ordered_front + rest]
    return out.sort_values("composite", ascending=False)


def run_screen(
    tickers: list[str] = config.UNIVERSE,
    period: str = "2y",
    *,
    offline: bool = False,
    cache: bool = True,
    weights: dict[str, float] = config.FACTOR_WEIGHTS,
    screen_cfg: config.ScreenCfg = config.SCREEN_CFG,
    with_fundamentals: bool = True,
) -> pd.DataFrame:
    """End-to-end live screen: fetch → factors → cross-sectional rank.

    This is a trailing, relative ranking — explicitly **not** a return forecast and not
    a backtest. Returns an empty frame (never raises) if no usable data was obtained.
    """
    prices = download_history(tickers, period, offline=offline, cache=cache,
                              min_rows=screen_cfg.min_rows)
    if not prices:
        return pd.DataFrame()
    infos = data.get_info(list(prices), offline=offline) if with_fundamentals else {}
    factor_frame = compute_factor_frame(prices, infos)
    return rank_frame(factor_frame, weights=weights, screen_cfg=screen_cfg)
