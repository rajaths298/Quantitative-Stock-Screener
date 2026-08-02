"""Optional news headlines + lightweight sentiment, per ticker/date.

This layer is an *enhancement, never a dependency*. With no API key set (and/or no
network), every public function returns empty/NaN structures, and the news overlay that
consumes them becomes a clean identity — the harness runs exactly as it would on price
data alone. When a key is present, headlines are pulled best-effort and scored with a
small, transparent lexicon (no heavy NLP dependency).
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

from .. import config

# A tiny, transparent finance sentiment lexicon. Intentionally small: the point is a
# graceful, dependency-free scorer, not a state-of-the-art model.
_POSITIVE = {
    "beat", "beats", "surge", "surges", "record", "upgrade", "upgraded", "growth",
    "profit", "strong", "gain", "gains", "rally", "outperform", "raised", "bullish",
    "wins", "approval", "breakthrough", "jumps", "soars", "tops",
}
_NEGATIVE = {
    "miss", "misses", "plunge", "plunges", "downgrade", "downgraded", "loss", "losses",
    "weak", "cut", "cuts", "lawsuit", "probe", "recall", "warning", "bearish", "slump",
    "falls", "drops", "fraud", "bankruptcy", "halts", "investigation",
}
_TOKEN = re.compile(r"[a-zA-Z']+")


def score_text(text: str) -> float:
    """Score a headline in [-1, 1] by net positive/negative lexicon hits.

    Returns 0.0 for empty or neutral text — so a missing headline reads as neutral, not
    bullish or bearish.
    """
    if not text:
        return 0.0
    tokens = [t.lower() for t in _TOKEN.findall(text)]
    if not tokens:
        return 0.0
    pos = sum(t in _POSITIVE for t in tokens)
    neg = sum(t in _NEGATIVE for t in tokens)
    if pos == 0 and neg == 0:
        return 0.0
    return float(np.clip((pos - neg) / (pos + neg), -1.0, 1.0))


def fetch_headlines(ticker: str, keys: config.ApiKeys = config.API_KEYS) -> list[tuple[pd.Timestamp, str]]:
    """Best-effort headline fetch; returns ``[]`` when no key/network is available.

    A real deployment would branch by provider here. We keep the network path defensive
    and short: any failure (no key, no library, HTTP error) yields an empty list, which
    the overlay treats as "no news signal" rather than an error.
    """
    if not keys.any_available():
        return []
    try:  # pragma: no cover - network path, exercised only with a real key
        import json
        import urllib.request

        if keys.finnhub:
            url = (
                "https://finnhub.io/api/v1/company-news?symbol="
                f"{ticker}&from=2020-01-01&to=2100-01-01&token={keys.finnhub}"
            )
            with urllib.request.urlopen(url, timeout=10) as resp:
                items = json.loads(resp.read().decode())
            out = []
            for it in items:
                ts = pd.to_datetime(it.get("datetime", 0), unit="s")
                out.append((ts.normalize(), str(it.get("headline", ""))))
            return out
    except Exception:
        return []
    return []


def sentiment_panel(
    tickers: Iterable[str],
    index: pd.DatetimeIndex,
    *,
    keys: config.ApiKeys = config.API_KEYS,
    offline: bool = False,
) -> pd.DataFrame:
    """Return a ``date x ticker`` sentiment panel in [-1, 1], or all-NaN when unavailable.

    NaN means "no information" and the overlay leaves such names untouched. When keys are
    absent or ``offline`` is set, the entire panel is NaN — the deliberate no-op path.
    """
    tickers = list(dict.fromkeys(tickers))
    empty = pd.DataFrame(np.nan, index=index, columns=tickers)
    if offline or not keys.any_available():
        return empty

    for ticker in tickers:  # pragma: no cover - only runs with a real key
        headlines = fetch_headlines(ticker, keys)
        if not headlines:
            continue
        daily: dict[pd.Timestamp, list[float]] = {}
        for ts, text in headlines:
            daily.setdefault(pd.Timestamp(ts).normalize(), []).append(score_text(text))
        scores = pd.Series({d: float(np.mean(v)) for d, v in daily.items()})
        empty[ticker] = scores.reindex(index)
    return empty
