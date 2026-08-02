"""Point-in-time catalyst *proxies* — the only catalyst data the backtest may use.

There is no free point-in-time news archive, so backtesting on today's headline feed
would be look-ahead by construction. Instead the backtest conditions on two things a
trader standing at day *t* genuinely knew:

* **Realized events** (primary, strictly PIT): a large overnight gap or an extreme
  volume spike *is* the market reacting to some catalyst, whatever it was. Both are
  computed from trailing OHLCV only.
* **Earnings dates** (secondary, PIT with a caveat): report schedules are public weeks
  ahead, so knowing "earnings within N days" at day *t* is realistic. CAVEAT: yfinance
  returns *today's reconstruction* of historical earnings dates — the vendor can
  revise them — so this panel is best-effort PIT, not archival PIT. It is therefore
  blended in at reduced weight and the offline/synthetic path never depends on it.

Live headline text, sources, and sentiment never enter the backtest.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from .. import config
from ..data import calendar as cal
from ..signals import technicals as ta


def realized_event_panel(
    panel: Mapping[str, pd.DataFrame],
    *,
    gap_atr_min: float = config.OPPORTUNITY_CFG.event_gap_atr,
    vol_z_min: float = config.OPPORTUNITY_CFG.event_vol_z,
    index: Optional[pd.DatetimeIndex] = None,
) -> pd.DataFrame:
    """Signed event intensity per ``date x ticker`` in [-1, 1]; 0 = no event.

    A day is an event when the overnight gap reaches ``gap_atr_min`` ATRs (ATR through
    the *prior* close — strictly trailing) or the volume z-score reaches ``vol_z_min``.
    Intensity grows past the threshold and saturates at 3x it; the sign follows the
    gap (or the day's close-to-close move for pure volume events), so downside shocks
    read as negative events.
    """
    cols = {}
    for ticker, df in panel.items():
        close, open_, vol = df["Close"], df["Open"], df["Volume"]
        atr_prev = ta.atr(df).shift(1)
        gap_atr = (open_ - close.shift(1)) / atr_prev.replace(0.0, np.nan)
        vol_z = ta.volume_zscore(vol)
        day_ret = close.pct_change(fill_method=None)

        gap_mag = (gap_atr.abs() / gap_atr_min).where(gap_atr.abs() >= gap_atr_min)
        vol_mag = (vol_z / vol_z_min).where(vol_z >= vol_z_min)
        mag = pd.concat([gap_mag, vol_mag], axis=1).max(axis=1)
        intensity = (mag / 3.0).clip(upper=1.0).fillna(0.0)

        sign = np.sign(gap_atr.where(gap_atr.abs() >= gap_atr_min, day_ret))
        cols[ticker] = intensity * sign.fillna(0.0)
    out = pd.DataFrame(cols).sort_index()
    if index is not None:
        out = out.reindex(index).fillna(0.0)
    return out


def earnings_event_panel(
    tickers: Iterable[str],
    index: pd.DatetimeIndex,
    *,
    window: int = 1,
    offline: bool = False,
) -> pd.DataFrame:
    """``date x ticker`` in [0, 1]: 1 within ``window`` trading days *before or on* an
    earnings date (the anticipation window a scanner could genuinely act in).

    PIT caveat (see module docstring): dates come from yfinance's current view of
    history, which the vendor may revise. All-zeros offline.
    """
    tickers = list(dict.fromkeys(tickers))
    out = pd.DataFrame(0.0, index=index, columns=tickers)
    if offline:
        return out
    for ticker in tickers:  # pragma: no cover - network path
        for d in cal.earnings_dates(ticker, offline=offline):
            if d < index[0] or d > index[-1]:
                continue
            pos = int(index.searchsorted(d))
            lo = max(0, pos - window)
            out.iloc[lo:pos + 1, out.columns.get_loc(ticker)] = 1.0
    return out


def catalyst_proxy_panel(
    panel: Mapping[str, pd.DataFrame],
    *,
    offline: bool = False,
    cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG,
) -> pd.DataFrame:
    """The combined PIT catalyst-intensity panel the backtest scorer consumes.

    ``max(positive realized-event intensity, 0.6 * earnings-window flag)`` — realized
    events dominate because they are strictly PIT; the earnings calendar contributes
    at reduced weight because of the vendor-revision caveat. Range [0, 1]. Only
    *positive* realized events count: this is a long-only opportunity screener.
    """
    realized = realized_event_panel(
        panel, gap_atr_min=cfg.event_gap_atr, vol_z_min=cfg.event_vol_z)
    earnings = earnings_event_panel(
        list(panel), realized.index, offline=offline)
    earnings = earnings.reindex(index=realized.index, columns=realized.columns).fillna(0.0)
    return np.maximum(realized.clip(lower=0.0), 0.6 * earnings)
