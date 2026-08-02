"""Optional news/sentiment + earnings overlay, applicable to any strategy.

The overlay is a *decorator*: it wraps any Strategy, takes its target weights, and adjusts
them with event information when — and only when — that information exists:

* suppress **new longs** in names with strongly negative sentiment,
* suppress new entries within the earnings blackout window (a swing setup into an earnings
  print is a gap lottery, not an edge),
* modestly boost longs on strong positive catalysts (capped, never a fresh signal).

Honesty constraints: sentiment NaN (no data / no key) means *leave the weight untouched*,
and the boost can only scale an existing signal, never create one. With no news and no
calendar the overlay is exactly the identity — verified by a dedicated test.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .. import config
from ..data import calendar as cal
from ..data import news
from .base import Strategy, sorted_union_index


class NewsOverlay(Strategy):
    """Wrap a strategy and modulate its weights with sentiment/earnings data.

    Args:
        inner: The strategy whose signals are filtered.
        neg_threshold: Sentiment at/below this suppresses *new* long entries.
        pos_threshold: Sentiment at/above this boosts longs by ``boost``.
        boost: Multiplier applied to boosted long weights (capped effect).
        earnings_window: Trading days around earnings in which new entries are blocked.
        offline: Force the no-data path (used by --offline and tests).
    """

    allow_short = True

    def __init__(
        self,
        inner: Strategy,
        *,
        neg_threshold: float = -0.3,
        pos_threshold: float = 0.5,
        boost: float = 1.25,
        earnings_window: int = 2,
        offline: bool = False,
        keys: config.ApiKeys = config.API_KEYS,
    ) -> None:
        super().__init__(params={})
        self.inner = inner
        self.key = f"{inner.key}+news"
        self.allow_short = inner.allow_short
        self.neg_threshold = neg_threshold
        self.pos_threshold = pos_threshold
        self.boost = boost
        self.earnings_window = earnings_window
        self.offline = offline
        self.keys = keys

    def target_positions(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        base = self.inner.target_positions(panel)
        if base.empty:
            return base
        idx = base.index
        tickers = list(base.columns)

        sent = news.sentiment_panel(tickers, idx, keys=self.keys, offline=self.offline)
        blackout = cal.earnings_blackout_panel(
            tickers, idx, window=self.earnings_window, offline=self.offline
        )
        # Fast path: nothing known -> exact identity (the graceful no-op).
        if sent.isna().all().all() and not blackout.any().any():
            return base

        out = base.copy()
        sent = sent.reindex(index=idx, columns=tickers)
        blackout = blackout.reindex(index=idx, columns=tickers).fillna(False)

        # New entries = weight appears where yesterday was flat. Only these are gated;
        # existing positions are managed by the strategy/engine exits, not yanked by news.
        was_flat = base.shift(1).fillna(0.0) == 0.0
        new_entry = (base != 0.0) & was_flat

        suppress = new_entry & (
            blackout | ((base > 0.0) & (sent <= self.neg_threshold))
        )
        out = out.mask(suppress, 0.0)

        boost_mask = (out > 0.0) & (sent >= self.pos_threshold)
        out = out.where(~boost_mask, out * self.boost)
        return out
