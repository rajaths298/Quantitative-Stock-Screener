"""Each strategy fires on a constructed scenario — and stays flat when it shouldn't.
Plus: the news overlay must be a clean no-op when news data is unavailable."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from swing_harness.strategies import (
    BollingerReversion,
    DonchianBreakout,
    GapPlays,
    MACrossover,
    NewsOverlay,
    PairsTrading,
    RSI2Reversion,
    TimeSeriesMomentum,
    CrossSectionalMomentum,
)
from swing_harness.data import prices as dprices


def test_ts_momentum_long_in_uptrend_flat_in_downtrend(make_ohlc):
    up = make_ohlc(100.0 * (1.0015) ** np.arange(400))
    down = make_ohlc(100.0 * (0.9985) ** np.arange(400))
    s_up = TimeSeriesMomentum().generate_signals(up)
    s_down = TimeSeriesMomentum().generate_signals(down)
    assert s_up["target"].iloc[-1] == 1.0
    assert (s_down["target"] == 0.0).all()


def test_xs_momentum_holds_the_leaders(make_ohlc):
    # Ten names with clearly ordered drifts: the top-20% basket must be the strongest.
    drifts = np.linspace(-0.002, 0.003, 10)
    panel = {f"S{i}": make_ohlc(100.0 * (1.0 + d) ** np.arange(400)) for i, d in enumerate(drifts)}
    w = CrossSectionalMomentum().target_positions(panel)
    last = w.iloc[-1]
    held = set(last[last > 0].index)
    assert held == {"S8", "S9"}  # 10 names * 20% decile = top 2


def test_rsi2_buys_sharp_dip_in_uptrend(make_ohlc, trend_series):
    sig = RSI2Reversion().generate_signals(make_ohlc(trend_series))
    dip_window = sig["target"].iloc[400:415]
    assert dip_window.max() == 1.0          # entered on the dip
    assert sig["target"].iloc[300:395].max() == 0.0  # silent in the smooth stretch


def test_bollinger_buys_z_break_and_exits_at_mean(make_ohlc, trend_series):
    sig = BollingerReversion().generate_signals(make_ohlc(trend_series))
    assert sig["target"].iloc[400:420].max() == 1.0
    assert sig["target"].iloc[440:].max() == 0.0  # exited after mean reversion


def test_donchian_fires_only_with_volume_confirmation(make_ohlc):
    n = 300
    close = np.full(n, 100.0) + np.sin(np.arange(n)) * 0.5   # tight range
    close[250:] = np.linspace(101.0, 130.0, 50)               # decisive breakout
    volume = np.full(n, 1e6)
    volume[250:] = 5e6                                        # confirmed by volume
    quiet = make_ohlc(close)                                  # flat volume version
    confirmed = make_ohlc(close, volume=volume)
    assert DonchianBreakout().generate_signals(confirmed)["target"].iloc[255:265].max() == 1.0
    assert DonchianBreakout().generate_signals(quiet)["target"].iloc[255:265].max() == 0.0


def test_ma_crossover_goes_long_after_golden_cross(make_ohlc):
    n = 400
    close = np.concatenate([
        100.0 * (0.999) ** np.arange(200),                    # drift down
        100.0 * (0.999) ** 199 * (1.004) ** np.arange(200),   # strong recovery
    ])
    sig = MACrossover().generate_signals(make_ohlc(close))
    assert sig["target"].iloc[-50:].max() == 1.0
    assert sig["target"].iloc[:200].max() == 0.0


def test_gap_fade_shorts_unsupported_gap_up(make_ohlc):
    n = 120
    close = np.full(n, 100.0)
    open_ = close.copy()
    open_[100] = 106.0   # huge gap up...
    close = close.copy()
    close[100] = 105.5
    df = make_ohlc(close, open_=open_)          # ...on ordinary volume -> fade
    sig = GapPlays().generate_signals(df)
    assert sig["target"].iloc[100] == -1.0


def test_gap_and_go_rides_confirmed_gap(make_ohlc):
    n = 120
    close = np.full(n, 100.0)
    open_ = close.copy()
    open_[100] = 106.0
    close = close.copy()
    close[100:] = 107.0                          # gap held into the close
    volume = np.full(n, 1e6)
    volume[100] = 8e6                            # heavy participation
    sig = GapPlays().generate_signals(make_ohlc(close, open_=open_, volume=volume))
    assert sig["target"].iloc[100] == 1.0


def test_pairs_finds_the_injected_cointegrated_pair(panel):
    w = PairsTrading().target_positions(panel)
    tickers = list(panel)
    a, b = tickers[0], tickers[1]          # the generator injects cointegration here
    traded = (w != 0.0).any()
    assert traded[a] and traded[b]
    # Market-neutral by construction: each pair holds +x / -x, so the whole book's net
    # exposure is zero on every single day.
    assert float(w.sum(axis=1).abs().max()) == pytest.approx(0.0, abs=1e-12)
    # And the book is genuinely active (some day carries an open spread position).
    assert (w != 0).any(axis=1).sum() > 50


def test_news_overlay_is_identity_without_news_data(panel):
    inner = TimeSeriesMomentum()
    wrapped = NewsOverlay(TimeSeriesMomentum(), offline=True)
    base = inner.target_positions(panel)
    overlaid = wrapped.target_positions(panel)
    pd.testing.assert_frame_equal(base, overlaid, check_exact=True)


def test_news_overlay_suppresses_new_longs_on_negative_sentiment(panel, monkeypatch):
    from swing_harness.data import calendar as calmod
    from swing_harness.data import news as newsmod
    from swing_harness import config as cfgmod

    inner = TimeSeriesMomentum()
    base = inner.target_positions(panel)
    assert (base != 0).any().any()

    def fake_sentiment(tickers, index, **kwargs):
        return pd.DataFrame(-1.0, index=index, columns=list(tickers))  # doom everywhere

    def fake_blackout(tickers, index, **kwargs):
        return pd.DataFrame(False, index=index, columns=list(tickers))  # no earnings, no network

    monkeypatch.setattr(newsmod, "sentiment_panel", fake_sentiment)
    monkeypatch.setattr(calmod, "earnings_blackout_panel", fake_blackout)
    wrapped = NewsOverlay(TimeSeriesMomentum(), offline=False,
                          keys=cfgmod.ApiKeys(newsapi="fake"))
    out = wrapped.target_positions(panel)
    # Every NEW long entry must be suppressed under uniformly negative sentiment.
    was_flat = base.shift(1).fillna(0.0) == 0.0
    new_longs = ((base > 0) & was_flat).to_numpy()
    assert new_longs.any()
    assert (out.to_numpy()[new_longs] == 0.0).all()


def test_sentiment_scorer_maps_tone_and_handles_empty():
    from swing_harness.data.news import score_text
    assert score_text("Company beats estimates, shares surge on record profit") > 0
    assert score_text("Company misses badly, lawsuit and downgrade follow") < 0
    assert score_text("") == 0.0
    assert score_text("the quarterly report was published") == 0.0
