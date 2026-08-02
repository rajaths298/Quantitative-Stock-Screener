"""Walk-forward, point-in-time-honest backtester — the module that makes this
system *research-grade* rather than a demo.

The whole point of this file is to produce performance numbers you can trust. That
rests on four pillars, each implemented below:

1. **No look-ahead.** Every ranking decision at a rebalance date uses only data up to
   that date (:func:`rank_at` slices ``panel.loc[:as_of]``). This is the single most
   important correctness property in the codebase; the test suite has a test that fails
   if future data ever leaks into a past ranking.
2. **Realistic frictions.** Transaction cost and slippage (configurable basis points)
   are charged on every dollar traded, at rebalances *and* at intra-period exits, so the
   exit engine genuinely affects the equity curve.
3. **Honest ranking inputs.** Only price factors drive the backtest, because yfinance
   fundamentals are not point-in-time (today's reported ROE was not knowable in 2015).
   Mixing them in would be look-ahead by the back door.
4. **Overfitting discounting.** A single backtested Sharpe is nearly meaningless after a
   search over parameters. :func:`deflated_sharpe_ratio` discounts the observed Sharpe
   for the number of configurations tried and for non-normal returns, and
   :class:`PurgedKFold` provides leakage-free cross-validation folds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np
import pandas as pd
from scipy import stats

from . import config, exits, factors, screener

EULER_MASCHERONI = 0.5772156649015329
TRIM_FRACTION = 0.5  # fraction sold when the exit engine returns TRIM


# ---------------------------------------------------------------------------
# Point-in-time ranking (no look-ahead)
# ---------------------------------------------------------------------------
def rank_at(
    as_of: pd.Timestamp,
    close_panel: pd.DataFrame,
    weights: dict[str, float],
    screen_cfg: config.ScreenCfg = config.SCREEN_CFG,
) -> pd.Series:
    """Composite score for every name using **only** data up to ``as_of``.

    The ``close_panel.loc[:as_of]`` slice is the guardrail against look-ahead: no factor
    can see a price dated after the rebalance. Returns a Series (index = ticker) of
    composite scores; names with insufficient history score NaN and are simply not
    selectable that period.
    """
    history = close_panel.loc[:as_of]
    rows: dict[str, dict[str, float]] = {}
    for ticker in history.columns:
        series = history[ticker].dropna()
        rows[ticker] = {name: factors.PRICE_FACTORS[name](series)
                        for name in weights if name in factors.PRICE_FACTORS}
    factor_frame = pd.DataFrame.from_dict(rows, orient="index")
    zframe = pd.DataFrame({
        name: screener.winsorized_zscore(factor_frame[name], screen_cfg.winsor_sigma)
        for name in factor_frame.columns
    })
    return screener.composite_score(zframe, weights)


def rebalance_dates(index: pd.DatetimeIndex, freq: str = "M") -> list[pd.Timestamp]:
    """Return the last trading day within each calendar period of ``index``.

    Uses period grouping (``to_period``) rather than ``resample``/date_range with the
    deprecated ``"M"`` offset alias, so it is stable across pandas versions and always
    lands on a real trading day that exists in ``index``.
    """
    period_alias = {"M": "M", "W": "W", "Q": "Q", "2W": "2W"}.get(freq, freq)
    grouper = index.to_period(period_alias)
    ser = pd.Series(index, index=index)
    return list(ser.groupby(grouper).last().values)


# ---------------------------------------------------------------------------
# ATR / MA panels for the intra-period exit checks
# ---------------------------------------------------------------------------
def _atr_series(ohlc: pd.DataFrame, period: int = factors.ATR_PERIOD) -> pd.Series:
    """Full Wilder-ATR series (via RMA/ewm) for intra-period exit checks."""
    high, low, close = ohlc["High"], ohlc["Low"], ohlc["Close"]
    prev_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _build_panels(
    prices: dict[str, pd.DataFrame],
    trend_ma: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assemble aligned close / moving-average / ATR panels over the common calendar."""
    close_panel = pd.DataFrame({t: df["Close"] for t, df in prices.items()}).sort_index()
    ma_panel = close_panel.rolling(trend_ma, min_periods=trend_ma).mean()
    atr_panel = pd.DataFrame(
        {t: _atr_series(df) for t, df in prices.items()}
    ).reindex(close_panel.index)
    return close_panel, ma_panel, atr_panel


# ---------------------------------------------------------------------------
# Walk-forward simulation
# ---------------------------------------------------------------------------
@dataclass
class WalkForwardResult:
    """Output of a walk-forward run."""

    returns: pd.Series          # daily portfolio returns, net of costs
    equity: pd.Series           # cumulative equity curve (starts at 1.0)
    turnover_annual: float      # annualised two-way turnover (x)
    n_rebalances: int
    avg_positions: float
    exit_counts: dict[str, int] = field(default_factory=dict)


def walk_forward(
    prices: dict[str, pd.DataFrame],
    cfg: config.BacktestCfg = config.BACKTEST_CFG,
    weights: Optional[dict[str, float]] = None,
    exit_cfg: config.ExitCfg = config.EXIT_CFG,
    warmup: int = factors.MOMENTUM_LOOKBACK + 1,
) -> WalkForwardResult:
    """Simulate the long-only, top-K, exit-disciplined strategy day by day.

    At each rebalance the universe is ranked point-in-time and the top-K names are held
    (equal- or rank-weighted). Between rebalances every open position is checked daily by
    the exit engine, so a name can be stopped out before the next rebalance. Costs are
    charged on all trades. Returns a :class:`WalkForwardResult`.
    """
    weights = weights or {k: config.FACTOR_WEIGHTS[k] for k in config.BACKTEST_FACTORS}
    close_panel, ma_panel, atr_panel = _build_panels(prices, exit_cfg.trend_ma)
    dates = close_panel.index
    tickers = list(close_panel.columns)
    n_t, n_k = len(dates), len(tickers)
    col = {t: i for i, t in enumerate(tickers)}

    close = close_panel.to_numpy(dtype=float)
    ret = np.nan_to_num(close_panel.pct_change(fill_method=None).to_numpy(dtype=float), nan=0.0)
    ma = ma_panel.to_numpy(dtype=float)
    atr = atr_panel.to_numpy(dtype=float)

    reb_set = {pd.Timestamp(d) for d in rebalance_dates(dates, cfg.rebalance)}
    reb_positions = sorted(i for i, d in enumerate(dates)
                           if pd.Timestamp(d) in reb_set and i >= warmup)
    if not reb_positions:
        empty = pd.Series(dtype=float)
        return WalkForwardResult(empty, empty, 0.0, 0, 0.0, {})
    start = reb_positions[0]
    bps = (cfg.cost_bps + cfg.slippage_bps) / 1e4

    # Portfolio state (dollar values).
    holdings = np.zeros(n_k)
    cash = 1.0
    # Per-name lot state for the exit engine.
    active = np.zeros(n_k, dtype=bool)
    entry_price = np.zeros(n_k)
    entry_atr = np.full(n_k, np.nan)
    entry_pos = np.zeros(n_k, dtype=int)
    peak = np.zeros(n_k)
    trimmed = np.zeros(n_k, dtype=bool)  # a lot is trimmed at most once (then held)
    blacklist: set[int] = set()
    rank_pct_now = np.full(n_k, np.nan)

    values = np.empty(n_t - start)
    total_traded = 0.0
    n_positions_hist: list[int] = []
    exit_counts = {"hard_stop": 0, "chandelier_stop": 0, "trend_break": 0,
                   "time_stop": 0, "signal_decay": 0, "profit_target": 0}

    for step, t in enumerate(range(start, n_t)):
        today = dates[t]
        # 1) Mark holdings to today's prices; refresh peaks.
        holdings *= (1.0 + ret[t])
        for k in np.nonzero(active)[0]:
            peak[k] = max(peak[k], close[t, k])

        # 2) Rebalance, or run the intra-period exit checks.
        if t in reb_positions:
            blacklist.clear()
            scores = rank_at(today, close_panel, weights)
            scores = scores.reindex(tickers)
            valid = scores.dropna().sort_values(ascending=False)
            selected = list(valid.index[: cfg.top_k])
            sel_idx = [col[s] for s in selected]

            # Rank percentile snapshot for signal-decay checks this period.
            rp = scores.rank(pct=True)
            rank_pct_now = rp.reindex(tickers).to_numpy(dtype=float)

            if sel_idx:
                if cfg.weighting == "rank":
                    raw = np.arange(len(sel_idx), 0, -1, dtype=float)
                    w = raw / raw.sum()
                else:  # equal weight
                    w = np.full(len(sel_idx), 1.0 / len(sel_idx))
                v_total = holdings.sum() + cash
                target = np.zeros(n_k)
                for wi, k in zip(w, sel_idx):
                    target[k] = wi * v_total
                traded = np.abs(target - holdings).sum()
                total_traded += traded
                drag = bps * (traded / v_total) if v_total > 0 else 0.0
                holdings = target * (1.0 - drag)
                cash = 0.0

                # Refresh lots: open new, keep continuing, close dropped.
                sel_set = set(sel_idx)
                for k in np.nonzero(active)[0]:
                    if k not in sel_set:
                        active[k] = False
                for k in sel_idx:
                    if not active[k]:
                        active[k] = True
                        entry_price[k] = close[t, k]
                        entry_atr[k] = atr[t, k]
                        entry_pos[k] = t
                        peak[k] = close[t, k]
                        trimmed[k] = False
            n_positions_hist.append(int(active.sum()))
        else:
            for k in np.nonzero(active)[0]:
                pos = exits.Position(
                    ticker=tickers[k],
                    entry_date=dates[entry_pos[k]],
                    entry_price=float(entry_price[k]),
                    entry_atr=float(entry_atr[k]),
                    peak_price=float(peak[k]),
                )
                snap = exits.MarketSnapshot(
                    price=float(close[t, k]),
                    ma=float(ma[t, k]) if np.isfinite(ma[t, k]) else None,
                    atr=float(atr[t, k]) if np.isfinite(atr[t, k]) else None,
                    rank_pct=float(rank_pct_now[k]) if np.isfinite(rank_pct_now[k]) else None,
                    as_of=today,
                )
                signal = exits.evaluate_position(position=pos, market=snap, cfg=exit_cfg)
                if signal.action == "SELL":
                    sold = holdings[k]
                    total_traded += sold
                    cash += sold * (1.0 - bps)
                    holdings[k] = 0.0
                    active[k] = False
                    blacklist.add(k)
                    exit_counts[signal.reason] = exit_counts.get(signal.reason, 0) + 1
                elif signal.action == "TRIM" and not trimmed[k]:
                    sold = holdings[k] * TRIM_FRACTION
                    total_traded += sold
                    cash += sold * (1.0 - bps)
                    holdings[k] -= sold
                    trimmed[k] = True  # trim a lot only once, then hold the remainder
                    exit_counts[signal.reason] = exit_counts.get(signal.reason, 0) + 1

        values[step] = holdings.sum() + cash

    equity = pd.Series(values, index=dates[start:], name="strategy")
    returns = equity.pct_change(fill_method=None).fillna(0.0)
    years = max((len(equity) - 1) / cfg.trading_days, 1e-9)
    avg_value = float(np.mean(values)) if len(values) else 1.0
    turnover_annual = (total_traded / avg_value / years) if avg_value > 0 else 0.0
    avg_positions = float(np.mean(n_positions_hist)) if n_positions_hist else 0.0
    return WalkForwardResult(returns, equity, turnover_annual, len(reb_positions),
                             avg_positions, exit_counts)


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
def equal_weight_returns(prices: dict[str, pd.DataFrame]) -> pd.Series:
    """Daily-rebalanced equal-weight return across the universe (a naive benchmark)."""
    close_panel = pd.DataFrame({t: df["Close"] for t, df in prices.items()}).sort_index()
    daily = close_panel.pct_change(fill_method=None)
    return daily.mean(axis=1).fillna(0.0).rename("equal_weight")


def buy_and_hold_returns(bench_prices: dict[str, pd.DataFrame], ticker: str) -> pd.Series:
    """Daily returns of a buy-and-hold benchmark position (e.g. SPY)."""
    if ticker not in bench_prices:
        return pd.Series(dtype=float, name=ticker)
    close = bench_prices[ticker]["Close"].sort_index()
    return close.pct_change(fill_method=None).fillna(0.0).rename(ticker)


# ---------------------------------------------------------------------------
# Performance statistics
# ---------------------------------------------------------------------------
def _max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough decline of an equity curve (a negative number)."""
    if len(equity) == 0:
        return float("nan")
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def performance_stats(
    returns: pd.Series,
    cfg: config.BacktestCfg = config.BACKTEST_CFG,
    *,
    turnover: Optional[float] = None,
    n_trials: Optional[int] = None,
    sr_variance: Optional[float] = None,
) -> dict[str, float]:
    """Compute the standard performance panel for a daily-return series.

    Returns CAGR, annualised volatility, Sharpe, Sortino, max drawdown, hit rate,
    (optional) turnover, and the deflated Sharpe ratio. Sharpe/Sortino use the
    configured annual risk-free rate; the deflated Sharpe discounts for multiple testing
    (see :func:`deflated_sharpe_ratio`).
    """
    r = returns.dropna().astype(float)
    n = len(r)
    ann = cfg.trading_days
    rf_daily = cfg.rf_annual / ann
    out: dict[str, float] = {}

    if n < 2:
        keys = ["cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "hit_rate",
                "turnover", "deflated_sharpe", "n_days"]
        return {k: float("nan") for k in keys}

    equity = (1.0 + r).cumprod()
    total_growth = float(equity.iloc[-1])
    years = n / ann
    out["cagr"] = total_growth ** (1.0 / years) - 1.0 if total_growth > 0 else float("nan")
    std = float(r.std(ddof=1))
    out["ann_vol"] = std * math.sqrt(ann)
    excess = r - rf_daily
    out["sharpe"] = (excess.mean() / std * math.sqrt(ann)) if std > 0 else float("nan")
    downside = excess[excess < 0]
    dd_std = math.sqrt(float((downside ** 2).mean())) if len(downside) else 0.0
    out["sortino"] = (excess.mean() / dd_std * math.sqrt(ann)) if dd_std > 0 else float("nan")
    out["max_drawdown"] = _max_drawdown(equity)
    out["hit_rate"] = float((r > 0).mean())
    out["turnover"] = float(turnover) if turnover is not None else float("nan")
    out["deflated_sharpe"] = deflated_sharpe_ratio(
        r, n_trials=n_trials if n_trials is not None else cfg.n_trials,
        sr_variance=sr_variance,
    )
    out["n_days"] = float(n)
    return out


# ---------------------------------------------------------------------------
# Probabilistic / Deflated Sharpe (Bailey & Lopez de Prado)
# ---------------------------------------------------------------------------
def probabilistic_sharpe_ratio(returns: pd.Series, sr_benchmark: float = 0.0) -> float:
    """Probability that the true (per-period) Sharpe exceeds ``sr_benchmark``.

    PSR accounts for track-record length and for skew/kurtosis: fat-tailed, negatively
    skewed returns make a given Sharpe less trustworthy, which lowers the probability.
    """
    r = returns.dropna().astype(float)
    n = len(r)
    if n < 3:
        return float("nan")
    sr = float(r.mean() / r.std(ddof=1)) if r.std(ddof=1) > 0 else 0.0
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))  # normal -> 3
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2))
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum (per-period) Sharpe from ``n_trials`` independent tries.

    Even worthless strategies produce a *best* Sharpe when many are tried; this is the
    null benchmark the observed Sharpe must beat. Uses the Bailey-Lopez de Prado
    extreme-value expression with the Euler-Mascheroni correction.
    """
    if n_trials < 2 or sr_variance <= 0:
        return 0.0
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(sr_variance) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)


def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    sr_variance: Optional[float] = None,
) -> float:
    """Deflated Sharpe ratio: PSR measured against the expected-max-Sharpe null.

    This is the headline honesty metric. It answers: given that ``n_trials``
    configurations were effectively tried, and given the return distribution's skew and
    kurtosis, how likely is it that this strategy's Sharpe is *genuinely* positive rather
    than the luckiest draw of the search? Values near 1 are convincing; values near or
    below 0.5 mean the result is plausibly overfit.

    Args:
        returns: Daily strategy returns.
        n_trials: Number of configurations effectively tried (be honest — count every
            knob). More trials => higher null => lower DSR.
        sr_variance: Variance of the (per-period) Sharpe across those trials. If omitted,
            it is estimated from this track record's own Sharpe-estimator variance, which
            is a conservative stand-in when the full trial distribution is unavailable.
    """
    r = returns.dropna().astype(float)
    n = len(r)
    if n < 3 or r.std(ddof=1) == 0:
        return float("nan")
    sr = float(r.mean() / r.std(ddof=1))
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))
    if sr_variance is None:
        # Lo's Sharpe-estimator variance as a fallback proxy for cross-trial variance.
        sr_variance = (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2) / (n - 1)
        sr_variance = max(sr_variance, 1e-12)
    sr0 = expected_max_sharpe(n_trials, sr_variance)
    return probabilistic_sharpe_ratio(r, sr_benchmark=sr0)


# ---------------------------------------------------------------------------
# Purged & embargoed cross-validation (Lopez de Prado, Ch. 7)
# ---------------------------------------------------------------------------
class PurgedKFold:
    """K-fold splitter that purges leaked labels and embargoes serial correlation.

    In a trading backtest each observation's "label" is a forward return spanning
    ``horizon`` bars, so an observation just before a test fold has a label that overlaps
    the test window. Training on it leaks test information and inflates out-of-sample
    performance. This splitter therefore:

    * **purges** any training observation whose label window ``[i, i+horizon]`` overlaps
      the test fold, and
    * **embargoes** a band of observations immediately after the test fold, to kill
      residual serial-correlation leakage.

    Yields ``(train_idx, test_idx)`` integer arrays. This is what turns a naive CV score
    into a trustworthy one.
    """

    def __init__(self, n_splits: int = 6, embargo_pct: float = 0.02) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(self, n_samples: int, horizon: int = 1) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Generate purged, embargoed train/test index pairs.

        Args:
            n_samples: Number of observations.
            horizon: Label span in bars (e.g. the holding period). Larger horizons purge
                more aggressively because labels overlap further.
        """
        indices = np.arange(n_samples)
        fold_bounds = np.array_split(indices, self.n_splits)
        embargo = int(n_samples * self.embargo_pct)
        for fold in fold_bounds:
            if len(fold) == 0:
                continue
            test_start, test_end = int(fold[0]), int(fold[-1])
            test_idx = indices[test_start : test_end + 1]
            train_mask = np.ones(n_samples, dtype=bool)
            # Drop the test block itself.
            train_mask[test_start : test_end + 1] = False
            # Purge: training labels that spill into the test window.
            purge_lo = max(0, test_start - horizon)
            train_mask[purge_lo : test_start] = False
            # Embargo: a band immediately after the test window.
            embargo_hi = min(n_samples, test_end + 1 + embargo)
            train_mask[test_end + 1 : embargo_hi] = False
            train_idx = indices[train_mask]
            yield train_idx, test_idx


def cv_sharpe_distribution(
    returns: pd.Series,
    cfg: config.BacktestCfg = config.BACKTEST_CFG,
    horizon: int = 21,
) -> np.ndarray:
    """Annualised Sharpe on each purged, embargoed test fold — a robustness spread.

    A strategy whose edge is real should post positive Sharpes across most folds; a wide,
    sign-flipping spread is a red flag. The per-period variance of these fold Sharpes also
    feeds the deflated Sharpe's null (:func:`deflated_sharpe_ratio`).
    """
    r = returns.dropna().astype(float).to_numpy()
    n = len(r)
    if n < cfg.cv_folds * 3:
        return np.array([])
    kf = PurgedKFold(cfg.cv_folds, cfg.embargo_pct)
    sharpes = []
    for _, test_idx in kf.split(n, horizon=horizon):
        seg = r[test_idx]
        sd = seg.std(ddof=1)
        if len(seg) > 2 and sd > 0:
            sharpes.append(seg.mean() / sd * math.sqrt(cfg.trading_days))
    return np.array(sharpes)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_backtest(
    prices: dict[str, pd.DataFrame],
    benchmark_prices: Optional[dict[str, pd.DataFrame]] = None,
    cfg: config.BacktestCfg = config.BACKTEST_CFG,
    exit_cfg: config.ExitCfg = config.EXIT_CFG,
) -> dict:
    """Run the walk-forward strategy plus benchmarks and assemble the results.

    Returns a dict with a per-strategy stats table (``stats``), the strategy equity curve
    and returns, the CV Sharpe distribution, and metadata. All performance claims the CLI
    prints come from here — never from the live screen.
    """
    weights = {k: config.FACTOR_WEIGHTS[k] for k in config.BACKTEST_FACTORS}
    wf = walk_forward(prices, cfg=cfg, weights=weights, exit_cfg=exit_cfg)

    # Align benchmarks to the strategy's evaluation window for a fair comparison.
    window = wf.returns.index
    eq_returns = equal_weight_returns(prices).reindex(window).fillna(0.0)
    bench_returns = None
    if benchmark_prices and config.BENCHMARK in benchmark_prices:
        bench_returns = buy_and_hold_returns(benchmark_prices, config.BENCHMARK)
        bench_returns = bench_returns.reindex(window).fillna(0.0)

    # Deflated Sharpe uses the spread of purged-CV fold Sharpes as its trial variance.
    fold_sharpes = cv_sharpe_distribution(wf.returns, cfg)
    sr_var = None
    if fold_sharpes.size >= 2:
        # Convert annualised fold-Sharpe variance to per-period units for the DSR formula.
        sr_var = float(np.var(fold_sharpes, ddof=1)) / cfg.trading_days

    stats_table = {
        "strategy": performance_stats(
            wf.returns, cfg, turnover=wf.turnover_annual, sr_variance=sr_var
        ),
        "equal_weight": performance_stats(eq_returns, cfg),
    }
    if bench_returns is not None and bench_returns.abs().sum() > 0:
        stats_table[config.BENCHMARK] = performance_stats(bench_returns, cfg)

    return {
        "stats": stats_table,
        "equity": wf.equity,
        "returns": wf.returns,
        "turnover_annual": wf.turnover_annual,
        "n_rebalances": wf.n_rebalances,
        "avg_positions": wf.avg_positions,
        "exit_counts": wf.exit_counts,
        "cv_fold_sharpes": fold_sharpes,
        "n_trials": cfg.n_trials,
    }
