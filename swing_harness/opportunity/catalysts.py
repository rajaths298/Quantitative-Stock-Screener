"""News/event catalysts: keyless yfinance fetch, taxonomy, credibility, speculation.

Live scans pull best-effort catalysts from yfinance (headlines, analyst grade changes,
the earnings calendar) with retry + a short-TTL JSON cache — unlike the price cache,
news that is an hour old is a different signal from news that is a week old, so this
cache *expires*. Every failure degrades to "no catalyst data", never an error.

Classification is deliberately transparent: keyword regexes for the catalyst type, a
small fixed table for source credibility, and modal-verb heuristics for the
confirmed/rumored/speculative label. Unknown sources default to the LOWEST credibility
tier and unattributed claims default to "speculative" — the conservative direction.

``synthetic_catalysts`` fabricates a deterministic feed co-located with the synthetic
price generator's big-gap days so the entire pipeline runs offline.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, asdict
from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from .. import config
from ..data import calendar as cal
from ..data.news import score_text

CONFIRMED, RUMORED, SPECULATIVE = "confirmed", "rumored", "speculative"


@dataclass(frozen=True)
class Catalyst:
    """One dated, sourced, classified catalyst for one ticker."""

    ticker: str
    when: pd.Timestamp          # publication (or scheduled-event) date, normalized
    headline: str
    source: str
    url: str
    ctype: str                  # one of CATALYST_TYPES
    speculation: str            # confirmed | rumored | speculative
    sentiment: float            # [-1, 1] lexicon score of the headline
    credibility: float          # [0, 1] source tier
    upcoming: bool = False      # True for scheduled future events (e.g. earnings date)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["when"] = self.when.isoformat()
        return d

    @staticmethod
    def from_dict(d: Mapping) -> "Catalyst":
        return Catalyst(
            ticker=str(d["ticker"]), when=pd.Timestamp(d["when"]),
            headline=str(d["headline"]), source=str(d["source"]), url=str(d.get("url", "")),
            ctype=str(d["ctype"]), speculation=str(d["speculation"]),
            sentiment=float(d["sentiment"]), credibility=float(d["credibility"]),
            upcoming=bool(d.get("upcoming", False)),
        )


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------
CATALYST_TYPES: tuple = (
    "ma", "earnings", "guidance", "analyst", "regulatory",
    "legal", "contract", "product", "executive", "other",
)

# Base strength per type in [0, 1]: how price-relevant this kind of catalyst tends to
# be over a 1-7 day window. Convention, not fitted (counted in n_trials).
TYPE_BASE_WEIGHT: dict = {
    "ma": 1.0, "earnings": 0.9, "guidance": 0.9, "regulatory": 0.8,
    "analyst": 0.7, "contract": 0.7, "legal": 0.6, "product": 0.6,
    "executive": 0.5, "other": 0.3,
}

# First match wins — ordered from most to least specific.
_TYPE_PATTERNS: tuple = (
    ("ma", re.compile(r"\b(merger|acquisition|acquire[sd]?|takeover|buyout|"
                      r"tender offer|combination|deal talks?)\b", re.I)),
    ("guidance", re.compile(r"\b(guidance|outlook|forecast[s]?|raises? (its )?(full[- ]year|fy)|"
                            r"lowers? (its )?(full[- ]year|fy))\b", re.I)),
    ("earnings", re.compile(r"\b(earnings|quarterly results|q[1-4]\b|eps|revenue|"
                            r"profit report|beats? estimates|miss(es)? estimates)\b", re.I)),
    ("analyst", re.compile(r"\b(upgrade[sd]?|downgrade[sd]?|price target|initiat(es|ed) coverage|"
                           r"overweight|underweight|outperform|underperform|buy rating|sell rating)\b", re.I)),
    ("regulatory", re.compile(r"\b(fda|sec\b|ftc|doj|antitrust|approval|approve[sd]?|regulator[sy]?|"
                              r"tariff[s]?|sanction[s]?|license[sd]?)\b", re.I)),
    ("legal", re.compile(r"\b(lawsuit|litigation|settle(s|d|ment)?|court|probe|investigation|"
                         r"subpoena|fraud|recall[s]?)\b", re.I)),
    ("contract", re.compile(r"\b(contract|order[s]? (worth|valued)|awarded|partnership|"
                            r"agreement|supply deal|wins? .{0,30}(deal|contract))\b", re.I)),
    ("product", re.compile(r"\b(launch(es|ed)?|unveil(s|ed)?|new product|breakthrough|"
                           r"chip[s]?|drug|device|platform|release[sd]?)\b", re.I)),
    ("executive", re.compile(r"\b(ceo|cfo|coo|chairman|executive|resign(s|ed)?|appoint(s|ed)?|"
                             r"steps? down|names? .{0,30}(chief|president))\b", re.I)),
)


def classify_catalyst(text: str) -> str:
    """Map a headline to a catalyst type; unmatched text is 'other'."""
    if text:
        for ctype, pat in _TYPE_PATTERNS:
            if pat.search(text):
                return ctype
    return "other"


# ---------------------------------------------------------------------------
# Confirmed / rumored / speculative
# ---------------------------------------------------------------------------
_RUMOR = re.compile(r"\b(rumor(s|ed)?|reportedly|sources? (say|said|familiar)|in talks|"
                    r"weigh(s|ing)?|mull(s|ing)?|consider(s|ing)?|explor(es|ing)|"
                    r"close to a deal|according to (people|sources))\b", re.I)
_SPEC = re.compile(r"\b(could|may|might|would|speculat(es|ion|ive)|potential(ly)?|"
                   r"possibl[ye]|expected to|likely to|analysts? (think|believe|expect)|"
                   r"here's why|is it time to|should you)\b", re.I)
_FACT = re.compile(r"\b(announce[sd]?|report(s|ed)?|confirm(s|ed)?|complet(es|ed)|"
                   r"sign(s|ed)?|approve[sd]?|win(s)?|won|beat(s)?|miss(es|ed)?|"
                   r"post(s|ed)?|top(s|ped)?|rais(es|ed)|cut(s)?|declar(es|ed)|"
                   r"launch(es|ed)|unveil(s|ed)|file[sd]?|award(s|ed)?|settle[sd]?)\b", re.I)


def speculation_level(text: str) -> str:
    """Label a headline confirmed / rumored / speculative.

    Rumor markers dominate (a "reportedly announced" deal is still a rumor), then
    speculative modal language, then factual event verbs. Text with none of the
    markers defaults to *speculative* — an unattributed claim earns no benefit of
    the doubt.
    """
    if not text:
        return SPECULATIVE
    if _RUMOR.search(text):
        return RUMORED
    if _SPEC.search(text):
        return SPECULATIVE
    if _FACT.search(text):
        return CONFIRMED
    return SPECULATIVE


SPECULATION_MULT: dict = {CONFIRMED: 1.0, RUMORED: 0.6, SPECULATIVE: 0.3}


# ---------------------------------------------------------------------------
# Source credibility
# ---------------------------------------------------------------------------
# Substring match on the lowercased provider name. Tier 1 = wire services / papers of
# record; tier 2 = mainstream financial media and official wires; tier 3 = aggregators,
# blogs, and anything unknown. Unknown NEVER defaults high.
_TIER1 = ("reuters", "bloomberg", "wall street journal", "dow jones",
          "associated press", "financial times")
_TIER2 = ("cnbc", "barron", "marketwatch", "investor's business daily",
          "investors business daily", "yahoo finance", "business wire",
          "pr newswire", "globenewswire", "forbes")
TIER_CREDIBILITY: dict = {1: 1.0, 2: 0.7, 3: 0.4}


def source_tier(source: str) -> int:
    s = (source or "").lower()
    if any(name in s for name in _TIER1):
        return 1
    if any(name in s for name in _TIER2):
        return 2
    return 3


def credibility(source: str) -> float:
    """Source credibility in [0, 1]; unknown sources score the lowest tier."""
    return TIER_CREDIBILITY[source_tier(source)]


def make_catalyst(ticker: str, when: pd.Timestamp, headline: str, source: str,
                  url: str = "", *, upcoming: bool = False,
                  ctype: Optional[str] = None, speculation: Optional[str] = None) -> Catalyst:
    """Classify + score one headline into a :class:`Catalyst`."""
    return Catalyst(
        ticker=ticker, when=pd.Timestamp(when).normalize(), headline=headline,
        source=source, url=url,
        ctype=ctype if ctype is not None else classify_catalyst(headline),
        speculation=speculation if speculation is not None else speculation_level(headline),
        sentiment=score_text(headline), credibility=credibility(source),
        upcoming=upcoming,
    )


# ---------------------------------------------------------------------------
# Live fetch (keyless yfinance) with short-TTL cache
# ---------------------------------------------------------------------------
def _news_cache_path(cache_dir: str, ticker: str) -> str:
    safe = ticker.replace("/", "_").replace("\\", "_")
    return os.path.join(cache_dir, f"news__{safe}.json")


def _read_news_cache(path: str, max_age_s: float) -> Optional[list]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as fh:
            doc = json.load(fh)
        if time.time() - float(doc.get("fetched_at", 0.0)) > max_age_s:
            return None  # stale news is worse than no news — refetch
        return [Catalyst.from_dict(d) for d in doc.get("items", [])]
    except Exception:
        return None


def _write_news_cache(path: str, items: Iterable[Catalyst]) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        doc = {"fetched_at": time.time(), "items": [c.to_dict() for c in items]}
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(doc, fh)
        os.replace(tmp, path)
    except Exception:
        pass


def _naive(ts: pd.Timestamp) -> pd.Timestamp:
    """Drop tz info if present (tz_localize(None) raises on already-naive stamps)."""
    ts = pd.Timestamp(ts)
    return ts.tz_localize(None) if ts.tzinfo is not None else ts


def parse_news_items(ticker: str, items: Iterable[Mapping]) -> list:
    """Parse yfinance news payloads defensively (handles nested + legacy shapes).

    yfinance >= 0.2.5x nests fields under ``content`` (title / pubDate / provider /
    canonicalUrl); older versions were flat (title / publisher / link /
    providerPublishTime). Missing fields skip the item, never raise.
    """
    out: list = []
    for it in items or []:
        try:
            content = it.get("content", it) if isinstance(it, Mapping) else {}
            title = content.get("title") or ""
            if not title:
                continue
            provider = content.get("provider") or {}
            source = (provider.get("displayName") if isinstance(provider, Mapping) else None) \
                or content.get("publisher") or ""
            url_obj = content.get("canonicalUrl") or {}
            url = (url_obj.get("url") if isinstance(url_obj, Mapping) else None) \
                or content.get("link") or ""
            when_raw = content.get("pubDate") or content.get("displayTime")
            if when_raw is not None:
                when = _naive(when_raw)
            elif content.get("providerPublishTime") is not None:
                when = pd.to_datetime(int(content["providerPublishTime"]), unit="s")
            else:
                continue
            out.append(make_catalyst(ticker, when, str(title), str(source), str(url)))
        except Exception:
            continue
    return out


def _with_retry(fn, cfg: config.DataCfg, attempts: int = 2):
    """Two polite attempts with backoff — news endpoints rate-limit hard."""
    for attempt in range(attempts):
        try:
            return fn()
        except Exception:
            if attempt < attempts - 1:
                time.sleep(cfg.backoff_base_s ** (attempt + 1))
    return None


def fetch_catalysts(
    ticker: str,
    *,
    offline: bool = False,
    cache: bool = True,
    now: Optional[pd.Timestamp] = None,
    opp_cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG,
    data_cfg: config.DataCfg = config.DATA_CFG,
) -> list:
    """Best-effort live catalysts for one ticker; ``[]`` offline or on any failure.

    Combines: recent headlines (``Ticker.get_news``), recent analyst grade changes
    (``get_upgrades_downgrades``), and the next scheduled earnings date (an
    ``upcoming=True`` catalyst). Offline callers get their events from
    :func:`synthetic_catalysts` at the panel level instead.
    """
    if offline:
        return []
    path = _news_cache_path(data_cfg.cache_dir, ticker)
    if cache:
        cached = _read_news_cache(path, opp_cfg.news_max_age_s)
        if cached is not None:
            return cached

    now = pd.Timestamp.now().normalize() if now is None else pd.Timestamp(now).normalize()
    out: list = []
    try:  # pragma: no cover - network path
        import yfinance as yf

        tk = yf.Ticker(ticker)
        raw = _with_retry(lambda: tk.get_news(count=20), data_cfg)
        out.extend(parse_news_items(ticker, raw or []))

        grades = _with_retry(tk.get_upgrades_downgrades, data_cfg)
        if grades is not None and len(grades):
            idx = pd.to_datetime(grades.index)
            idx = idx.tz_localize(None) if idx.tz is not None else idx
            recent = grades[idx >= now - pd.Timedelta(days=7)]
            for when, row in recent.iterrows():
                firm = str(row.get("Firm", "analyst"))
                action = str(row.get("Action", "")).lower()
                to_grade, from_grade = str(row.get("ToGrade", "")), str(row.get("FromGrade", ""))
                verb = {"up": "upgraded", "down": "downgraded"}.get(action, "rated")
                headline = f"{firm} {verb} {ticker}" + (
                    f" to {to_grade}" + (f" from {from_grade}" if from_grade else "") if to_grade else "")
                out.append(make_catalyst(
                    ticker, _naive(when), headline, firm,
                    ctype="analyst", speculation=CONFIRMED))

        for d in cal.earnings_dates(ticker, offline=False):
            if now <= d <= now + pd.Timedelta(days=14):
                out.append(make_catalyst(
                    ticker, d, f"{ticker} earnings scheduled for {d.date()}",
                    "Yahoo Finance calendar", ctype="earnings",
                    speculation=CONFIRMED, upcoming=True))
                break
    except Exception:
        pass

    if cache and out:
        _write_news_cache(path, out)
    return out


def fetch_catalyst_map(
    tickers: Iterable[str],
    *,
    offline: bool = False,
    cache: bool = True,
    now: Optional[pd.Timestamp] = None,
    opp_cfg: config.OpportunityCfg = config.OPPORTUNITY_CFG,
    data_cfg: config.DataCfg = config.DATA_CFG,
) -> dict:
    """``{ticker: [Catalyst, ...]}`` for many names; failures yield empty lists."""
    out: dict = {}
    for t in dict.fromkeys(tickers):
        out[t] = fetch_catalysts(t, offline=offline, cache=cache, now=now,
                                 opp_cfg=opp_cfg, data_cfg=data_cfg)
    return out


# ---------------------------------------------------------------------------
# Synthetic (deterministic, offline) catalysts
# ---------------------------------------------------------------------------
# Templates use lexicon words so score_text() sees real sentiment; each tuple is
# (headline template, source, intended speculation level).
_SYNTH_POS = (
    ("{t} beats estimates as profit surges to record", "Reuters", CONFIRMED),
    ("{t} reportedly in talks over acquisition, sources say", "Bloomberg", RUMORED),
    ("Analyst upgrade: {t} raised to outperform on strong growth", "MarketWatch", CONFIRMED),
    ("{t} wins approval for breakthrough product launch", "PR Newswire", CONFIRMED),
    ("{t} could gain on potential contract wins, analysts think", "Seeking Alpha", SPECULATIVE),
)
_SYNTH_NEG = (
    ("{t} misses estimates, cuts guidance on weak demand", "Reuters", CONFIRMED),
    ("{t} faces probe as investigation into losses widens", "Bloomberg", CONFIRMED),
    ("Analyst downgrade: {t} cut to underperform, bearish outlook", "CNBC", CONFIRMED),
    ("{t} reportedly weighing recall after warning, sources say", "MarketWatch", RUMORED),
    ("{t} may slump on possible lawsuit, speculation grows", "Motley Fool", SPECULATIVE),
)


def synthetic_catalysts(
    panel: Mapping[str, pd.DataFrame],
    seed: int = config.DATA_CFG.synthetic_seed,
) -> dict:
    """Deterministic offline catalyst feed co-located with the synthetic gap days.

    The synthetic price generator injects large overnight gaps on ~3% of days; this
    fabricates a typed, sourced, signed headline on each such day (sign matching the
    gap), cycling through the taxonomy, all three speculation levels, and all
    credibility tiers. Every ticker also gets one upcoming synthetic earnings date
    just after the panel end so the "expected catalyst window" path is exercised.
    """
    out: dict = {}
    for ticker, df in panel.items():
        rng = np.random.default_rng(seed + sum(ord(c) for c in ticker))
        close, open_ = df["Close"], df["Open"]
        gap = (open_ / close.shift(1) - 1.0).fillna(0.0)
        cats: list = []
        for when, g in gap[gap.abs() > 0.012].items():
            templates = _SYNTH_POS if g > 0 else _SYNTH_NEG
            headline, source, spec = templates[int(rng.integers(len(templates)))]
            cats.append(make_catalyst(ticker, when, headline.format(t=ticker), source,
                                      speculation=spec))
        last = df.index[-1]
        cats.append(make_catalyst(
            ticker, last + pd.Timedelta(days=3),
            f"{ticker} earnings scheduled for {(last + pd.Timedelta(days=3)).date()}",
            "Yahoo Finance calendar", ctype="earnings", speculation=CONFIRMED,
            upcoming=True))
        out[ticker] = cats
    return out
