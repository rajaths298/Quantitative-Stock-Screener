"""Central configuration for quant_screener.

All tunables live here so that experiments change one file, never the logic
modules. Configuration is expressed as *frozen* dataclasses: they are immutable
(so a run cannot accidentally mutate shared state) and they document the meaning
and default of every knob in one place.

Why keep weights, exit thresholds, and backtest parameters together? Because the
honesty of the backtest depends on knowing exactly how many parameter choices were
made. ``BacktestCfg.n_trials`` feeds the deflated Sharpe ratio, which discounts the
observed performance for the number of configurations effectively tried. Centralising
the knobs makes that count auditable rather than hand-wavy.
"""

from __future__ import annotations

from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------
# ~30 liquid, sector-diversified US large-caps. This is a *static, current*
# membership list, which means the backtester inherits survivorship bias (see the
# README limitations section). It is intentionally small so demos fetch quickly and
# are less exposed to data-vendor rate limiting.
UNIVERSE: list[str] = [
    # Technology
    "AAPL", "MSFT", "NVDA", "ORCL", "CSCO", "INTC", "IBM",
    # Communication services
    "DIS", "VZ", "T",
    # Financials
    "JPM", "BAC", "GS", "MS",
    # Energy
    "XOM", "CVX",
    # Health care
    "JNJ", "UNH", "PFE", "MRK",
    # Consumer staples
    "PG", "KO", "PEP", "WMT", "COST",
    # Consumer discretionary / industrials
    "HD", "CAT", "BA", "GE", "MMM",
]

# The benchmark ticker used for buy-and-hold comparison in the backtester.
BENCHMARK: str = "SPY"


# ---------------------------------------------------------------------------
# Factor weights
# ---------------------------------------------------------------------------
# Composite weights per factor. Names need not sum to one: the screener
# renormalises per row over the factors that are actually available for each name,
# so a stock missing a fundamental field still receives a fair composite score.
FACTOR_WEIGHTS: dict[str, float] = {
    # Price factors (also the only factors used by the backtester, because
    # yfinance fundamentals are not point-in-time).
    "momentum_12_1": 0.30,
    "trend_strength": 0.20,
    "low_volatility": 0.15,
    # Fundamental factors (live screen only).
    "earnings_yield": 0.15,
    "quality_roe": 0.10,
    "quality_margin": 0.05,
    "low_leverage": 0.05,
}

# The subset of weights the *backtester* is allowed to use (price only, point-in-time
# honest). Kept as a tuple of names so the backtest cannot silently pull in
# non-PIT fundamentals.
BACKTEST_FACTORS: tuple[str, ...] = ("momentum_12_1", "trend_strength", "low_volatility")


# ---------------------------------------------------------------------------
# Screen settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScreenCfg:
    """Cross-sectional screening parameters.

    Attributes:
        rsi_ceiling: A name with a 14-period Wilder RSI above this level is flagged
            *not* a buy candidate. RSI is used purely as an overbought filter here,
            never as a ranking factor, because momentum and mean-reversion pull in
            opposite directions and mixing them into one score is incoherent.
        winsor_sigma: Cross-sectional z-scores are clipped to +/- this many standard
            deviations so a single outlier cannot dominate the composite.
        min_rows: Names with fewer than this many daily bars are dropped; most price
            factors need ~200-252 rows to be well defined.
    """

    rsi_ceiling: float = 75.0
    winsor_sigma: float = 3.0
    min_rows: int = 200


SCREEN_CFG = ScreenCfg()


# ---------------------------------------------------------------------------
# Exit engine settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExitCfg:
    """Rule-based exit-discipline parameters.

    The exit engine is deliberately mechanical: given a position and current market
    data it returns SELL / TRIM / HOLD with a reason. Thresholds are expressed both
    in percent and in ATR (average true range) units so stops adapt to each name's
    own volatility rather than a one-size-fits-all percentage.
    """

    # Hard stop: the *tighter* of a fixed percentage loss or an ATR-based loss.
    hard_stop_pct: float = 0.15          # 15% below entry
    hard_stop_atr: float = 3.0           # or 3x ATR below entry, whichever is tighter

    # Chandelier / trailing stop: exit if price falls this many ATRs below the peak
    # reached since entry. Only arms once the position has been in profit, so a stock
    # that never rises is handled by the hard/time stops instead.
    chandelier_atr: float = 4.0

    # Trend break: exit on a close below this moving average.
    trend_ma: int = 200

    # Signal decay: TRIM if the name's live-screen rank percentile falls below this
    # floor (it is no longer among the stronger names in the universe).
    rank_floor_pct: float = 0.40

    # Time stop: exit if held longer than this many calendar days and still underwater.
    time_stop_days: int = 180
    time_stop_underwater: bool = True

    # Optional hard take-profit: TRIM when up this fraction from entry. ``None``
    # disables the rule.
    profit_target_pct: float | None = 0.50

    # Per-rule enable flags, so ablations are a config change not a code change.
    enable_hard_stop: bool = True
    enable_chandelier: bool = True
    enable_trend_break: bool = True
    enable_signal_decay: bool = True
    enable_time_stop: bool = True
    enable_profit_target: bool = True


EXIT_CFG = ExitCfg()


# ---------------------------------------------------------------------------
# Backtest settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BacktestCfg:
    """Walk-forward backtest parameters.

    Attributes:
        rebalance: Pandas offset alias for the rebalance schedule (``"M"`` monthly).
        top_k: Number of names held in the long portfolio each period.
        weighting: ``"equal"`` or ``"rank"`` (rank-weighted by composite rank).
        cost_bps: Commission/spread cost charged on every buy and sell, in basis
            points of traded notional.
        slippage_bps: Additional execution slippage per trade, in basis points.
        cv_folds: Number of purged K-folds used by the overfitting diagnostics.
        embargo_pct: Fraction of the sample embargoed after each test fold to stop
            serially-correlated leakage across the split boundary.
        n_trials: Number of configurations effectively tried, used to deflate the
            Sharpe ratio. Be honest here: every knob you tuned counts.
        history_period: yfinance period string for the price history to backtest on.
        rf_annual: Annual risk-free rate assumed for Sharpe/Sortino.
        trading_days: Trading days per year used to annualise.
    """

    rebalance: str = "M"
    top_k: int = 10
    weighting: str = "equal"
    cost_bps: float = 10.0
    slippage_bps: float = 5.0
    cv_folds: int = 6
    embargo_pct: float = 0.02
    n_trials: int = 20
    history_period: str = "10y"
    rf_annual: float = 0.0
    trading_days: int = 252


BACKTEST_CFG = BacktestCfg()


# ---------------------------------------------------------------------------
# Data / caching
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DataCfg:
    """Data-access parameters (see :mod:`quant_screener.data`)."""

    cache_dir: str = ".cache"
    max_retries: int = 4
    backoff_base_s: float = 1.5   # exponential backoff base between retries
    synthetic_seed: int = 7       # deterministic offline/synthetic data
    synthetic_days: int = 252 * 6  # ~6 years of synthetic history


DATA_CFG = DataCfg()


# A single mutable-free banner reused by the CLI to keep the non-goal front and centre.
NON_GOAL_BANNER: str = (
    "quant_screener screens, ranks, and enforces exit discipline. It does NOT "
    "predict prices or forward returns. The live screen ranks trailing data and is "
    "not a backtest; all performance claims come only from `backtest`."
)
