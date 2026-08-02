"""Central configuration for swing_harness.

Every tunable lives here as a frozen dataclass so experiments change one file, never
the logic, and so the *number of parameter sets tried* stays auditable — that count
feeds the Deflated Sharpe Ratio, which is the harness's headline anti-overfitting
metric. Optional API keys are read from the environment; absence is handled gracefully
by the news/calendar layers, never fatally.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------
# A static, current, liquid, sector-diversified large-cap set. Being static means the
# backtest inherits survivorship bias (documented in the README). Kept modest so demos
# fetch quickly and are less exposed to data-vendor rate limiting.
UNIVERSE: list[str] = [
    "AAPL", "MSFT", "NVDA", "ORCL", "CSCO", "INTC", "IBM", "AMD", "QCOM", "TXN",
    "JPM", "BAC", "GS", "MS", "WFC",
    "XOM", "CVX", "COP",
    "JNJ", "UNH", "PFE", "MRK", "ABBV",
    "PG", "KO", "PEP", "WMT", "COST", "MCD",
    "HD", "CAT", "BA", "GE", "MMM", "HON",
    "DIS", "VZ", "T",
]

BENCHMARK: str = "SPY"

# Ticker -> sector label for the universe above. Used by the opportunity scanner to
# compare a name against its own sector peers (sector-relative strength). Labels are
# coarse on purpose — peer-group means need several members to be meaningful.
SECTORS: dict[str, str] = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "ORCL": "Technology", "CSCO": "Technology", "INTC": "Technology",
    "IBM": "Technology", "AMD": "Technology", "QCOM": "Technology", "TXN": "Technology",
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials",
    "MS": "Financials", "WFC": "Financials",
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy",
    "JNJ": "Health care", "UNH": "Health care", "PFE": "Health care",
    "MRK": "Health care", "ABBV": "Health care",
    "PG": "Consumer staples", "KO": "Consumer staples", "PEP": "Consumer staples",
    "WMT": "Consumer staples", "COST": "Consumer staples", "MCD": "Consumer staples",
    "HD": "Industrials/Discretionary", "CAT": "Industrials/Discretionary",
    "BA": "Industrials/Discretionary", "GE": "Industrials/Discretionary",
    "MMM": "Industrials/Discretionary", "HON": "Industrials/Discretionary",
    "DIS": "Communication", "VZ": "Communication", "T": "Communication",
}


# ---------------------------------------------------------------------------
# Per-strategy parameters
# ---------------------------------------------------------------------------
# Each strategy reads its own sub-dict. Parameters were chosen by convention/judgement,
# NOT optimised out-of-sample — the deflated Sharpe exists precisely to discount that.
STRATEGY_PARAMS: dict[str, dict] = {
    "ts_momentum": {"ma_len": 100, "mom_lookback": 252, "mom_skip": 21, "atr_len": 14, "atr_mult": 3.0},
    # vol_adjust (v4): rank by return/vol rather than raw return (Barroso &
    # Santa-Clara 2015) — raw top-decile ranking measured negative live (-2.5%
    # CAGR) because it selects the most EXTREME movers, not the most reliable.
    "xs_momentum": {"lookback": 126, "skip": 21, "top_decile": 0.20, "rebalance": "W",
                    "vol_adjust": True},
    "rsi2_reversion": {"rsi_len": 2, "entry": 10.0, "exit": 60.0, "trend_ma": 200, "max_hold": 10},
    "bollinger_reversion": {"length": 20, "n_sigma": 2.0, "trend_ma": 200, "max_hold": 15},
    "donchian_breakout": {"channel": 20, "exit_channel": 10, "atr_len": 14, "adx_len": 14,
                          "adx_min": 20.0, "vol_z_min": 0.5},
    "ma_crossover": {"fast": 20, "slow": 50, "adx_len": 14, "adx_min": 15.0},
    "high52_breakout": {"lookback": 252, "proximity": 0.98, "adx_len": 14,
                        "adx_min": 20.0, "vol_z_min": 0.3, "exit_channel": 10},
    "gap": {"gap_atr_mult": 1.0, "atr_len": 14, "vol_z_confirm": 1.0, "max_hold": 5},
    "pairs": {"formation": 252, "entry_z": 2.0, "exit_z": 0.5, "stop_z": 3.5, "max_pairs": 5,
              "max_hold": 20, "coint_pvalue": 0.05},
}


# ---------------------------------------------------------------------------
# Risk management
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskCfg:
    """Position- and portfolio-level risk controls — what makes this 'moderate risk'.

    Attributes:
        sizing: "vol_target" (inverse-vol per position) or "kelly" (capped-fraction).
        per_name_target_vol: Annualised vol budget per position before portfolio scaling.
        portfolio_target_vol: Annualised portfolio vol the book is scaled toward.
        vol_lookback: Trailing window (days) for vol/covariance estimation.
        max_name_weight: Hard cap on gross weight of any single name.
        max_gross: Cap on total gross exposure (sum of |weights|).
        kelly_cap: Maximum fraction of full Kelly ever used (never full Kelly).
        dd_guardrail: Rolling drawdown beyond this de-risks the book.
        dd_derisk_floor: Gross-exposure multiplier at/after the worst drawdown.
        corr_lookback: Window for the correlation-aware limiter.
        max_pair_corr: Above this pairwise return correlation, correlated names are throttled.
    """

    sizing: str = "vol_target"
    per_name_target_vol: float = 0.20
    portfolio_target_vol: float = 0.11
    vol_lookback: int = 20
    max_name_weight: float = 0.20
    max_gross: float = 2.0
    kelly_cap: float = 0.30
    dd_guardrail: float = 0.15
    dd_derisk_floor: float = 0.40
    corr_lookback: int = 60
    max_pair_corr: float = 0.80
    # Cap on the portfolio vol-targeting multiplier: how much a quiet market may lever
    # the book up toward the target. Higher-vol profiles need more headroom.
    vol_scale_cap: float = 1.5
    # Regime gate: gated (long trend) strategies run at this fraction of exposure while
    # the benchmark trades below its 200d MA. Motivated by measured regime bleed
    # (trend Sharpe +1.17 in up-trends vs -2.47 in down-trends on the live 10y run).
    regime_down_exposure: float = 0.25


RISK_CFG = RiskCfg()


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CostCfg:
    """Trading-friction model. Costs must reduce returns monotonically (there is a test).

    Attributes:
        commission_bps: Commission per side, in basis points of traded notional.
        slippage_bps: Slippage/impact per side, in basis points (stands in for open-fill).
        borrow_bps_annual: Annual borrow cost charged on short exposure.
        trading_days: Days per year used to convert the annual borrow to a daily rate.
    """

    commission_bps: float = 1.0
    slippage_bps: float = 5.0
    borrow_bps_annual: float = 50.0
    trading_days: int = 252


COST_CFG = CostCfg()


# ---------------------------------------------------------------------------
# Exits (intra-trade risk exits, applied by the engine on top of strategy logic)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExitCfg:
    """ATR/chandelier stops, trend break, time and profit stops."""

    atr_len: int = 14
    hard_stop_atr: float = 2.5      # initial stop, ATRs from entry
    chandelier_atr: float = 3.5     # trailing stop, ATRs from peak (armed once in profit)
    trend_ma: int = 50              # exit longs on close below this MA (0 disables)
    time_stop_days: int = 20        # swing horizon ceiling
    profit_target_atr: float = 6.0  # optional take-profit in ATRs (0 disables)


EXIT_CFG = ExitCfg()


# ---------------------------------------------------------------------------
# Risk profiles
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Profile:
    """A named bundle of risk budget + exit posture + per-strategy overrides.

    "How aggressive is this run" becomes one choice (``--profile``) instead of a
    scatter of flags.

    HONESTY NOTE: a higher vol target mechanically amplifies losses exactly as much
    as gains — expected drawdowns scale with the budget. Profiles change the risk
    *budget*; they do not create edge. Performance claims still come only from the
    walk-forward backtester, deflated for the number of configurations tried.
    """

    name: str
    risk: RiskCfg
    exit: ExitCfg
    strategy_overrides: dict = field(default_factory=dict)


PROFILES: dict[str, Profile] = {
    # The original ~11%-vol posture, kept intact as the comparison baseline.
    "moderate": Profile(name="moderate", risk=RiskCfg(), exit=ExitCfg()),

    # ~20% vol (SPY-like). Winners run: wider chandelier, profit target disabled,
    # concentrated relative-strength book. Hard stop unchanged — capital
    # preservation is not the knob that buys volatility.
    "aggressive": Profile(
        name="aggressive",
        risk=RiskCfg(
            portfolio_target_vol=0.20, per_name_target_vol=0.35,
            max_name_weight=0.30, max_gross=2.5, kelly_cap=0.40,
            dd_guardrail=0.20, dd_derisk_floor=0.45, vol_scale_cap=2.0,
        ),
        exit=ExitCfg(chandelier_atr=5.0, profit_target_atr=0.0),
        strategy_overrides={"xs_momentum": {"top_decile": 0.10}},
    ),

    # Weekly horizon: aggressive risk budget, but every position exits within 5
    # trading days (hard time stop) and the strategy lookbacks are shortened to
    # match (10d breakout channel, 1-month relative strength, 10/30 crossover).
    # Profit target ON at 4xATR — banking quick wins is the weekly style. NOTE:
    # short holds multiply turnover, so cost drag is materially higher; judge this
    # profile only by its own backtest numbers.
    "weekly": Profile(
        name="weekly",
        risk=RiskCfg(
            portfolio_target_vol=0.20, per_name_target_vol=0.35,
            max_name_weight=0.30, max_gross=2.5, kelly_cap=0.40,
            dd_guardrail=0.20, dd_derisk_floor=0.45, vol_scale_cap=2.0,
        ),
        exit=ExitCfg(time_stop_days=5, chandelier_atr=3.0, profit_target_atr=4.0),
        strategy_overrides={
            "donchian_breakout": {"channel": 10, "exit_channel": 5},
            "ma_crossover": {"fast": 10, "slow": 30},
            "ts_momentum": {"ma_len": 50, "mom_lookback": 63, "mom_skip": 5},
            "xs_momentum": {"lookback": 21, "skip": 5, "top_decile": 0.10},
            "high52_breakout": {"exit_channel": 5},
            "rsi2_reversion": {"max_hold": 5},
            "bollinger_reversion": {"max_hold": 5},
            "gap": {"max_hold": 3},
            "pairs": {"max_hold": 5},
        },
    ),

    # ~25% vol — above-market volatility via ensemble-level scaling. Drawdowns of
    # 35-50% are realistic at this budget; the guardrail is looser by design.
    "max": Profile(
        name="max",
        risk=RiskCfg(
            portfolio_target_vol=0.25, per_name_target_vol=0.45,
            max_name_weight=0.35, max_gross=3.0, kelly_cap=0.40,
            dd_guardrail=0.25, dd_derisk_floor=0.40, vol_scale_cap=2.5,
        ),
        exit=ExitCfg(chandelier_atr=5.0, profit_target_atr=0.0),
        strategy_overrides={"xs_momentum": {"top_decile": 0.10}},
    ),
}

DEFAULT_PROFILE = "aggressive"


# ---------------------------------------------------------------------------
# Validation / anti-overfitting
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ValidationCfg:
    """Walk-forward, purged CV, deflation, and bootstrap settings.

    Attributes:
        train_days / test_days: Walk-forward window lengths.
        cv_folds: Purged K-fold count.
        embargo_pct: Fraction embargoed after each test fold to stop label leakage.
        label_horizon: Trade/label span (days) driving the purge width.
        n_trials: Configurations effectively tried, used to deflate the Sharpe. Be honest.
        n_bootstrap: Resamples for the CAGR/maxDD distributions.
        high_vol_quantile: Benchmark-vol quantile splitting high- vs low-vol regimes.
    """

    train_days: int = 504
    test_days: int = 126
    cv_folds: int = 6
    embargo_pct: float = 0.02
    label_horizon: int = 20
    # Raised 30 -> 60 for v2 (profiles, regime gate, weighting change, 52w-high
    # strategy), 60 -> 80 for v3 (weekly profile + parameter sets), 80 -> 100 for v4
    # (eligibility bar, strategy-owned trend exits, vol-scaled momentum, regime A/B),
    # 100 -> 120 for v5 (opportunity scanner: score weights, event thresholds, alert
    # threshold — a whole new configuration surface tried against the same history).
    # Every iteration against the same data makes every historical Sharpe less
    # meaningful; count them honestly.
    n_trials: int = 120
    n_bootstrap: int = 1000
    high_vol_quantile: float = 0.66


VALIDATION_CFG = ValidationCfg()


# ---------------------------------------------------------------------------
# Ensemble construction
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EnsembleCfg:
    """How single strategies are ranked and combined.

    Attributes:
        rank_metric: OOS metric strategies are ranked by ("sortino" or "calmar").
        max_pairwise_corr: A candidate is skipped if its return correlation with an
            already-selected strategy exceeds this — the low-correlation filter.
        max_members: Cap on ensemble size.
        weighting: "score_over_vol" (default), "inverse_vol", or "risk_parity".
            score_over_vol weights by reward-per-unit-risk — pure inverse-vol was
            measured handing its largest weight (0.478) to a low-vol *negative-edge*
            stream, which is exactly backwards.
        max_member_weight: Hard cap on any single member's weight, so one stream can
            never dominate the mix regardless of the weighting scheme.
        min_oos_metric: Minimum rank-metric value to be eligible at all.
    """

    rank_metric: str = "sortino"
    max_pairwise_corr: float = 0.70
    max_members: int = 5
    weighting: str = "score_over_vol"
    max_member_weight: float = 0.40
    # Eligibility bar (v4): a strategy must post a train-window Sortino above this to
    # be selectable at all. At 0.0, persistently-negative streams (rsi2, bollinger,
    # gap, pairs were negative in every live run) slipped into the mix on lucky train
    # windows and dragged the ensemble (DSR 0.08) far below the best single (0.46).
    # Windows where nothing qualifies sit in cash — an honest outcome.
    min_oos_metric: float = 0.5


ENSEMBLE_CFG = EnsembleCfg()


# ---------------------------------------------------------------------------
# Data / caching
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DataCfg:
    cache_dir: str = ".cache"
    max_retries: int = 4
    backoff_base_s: float = 1.5
    synthetic_seed: int = 11
    synthetic_days: int = 252 * 8


DATA_CFG = DataCfg()


# ---------------------------------------------------------------------------
# Opportunity scanner (1-7 trading-day screening + alerts)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OpportunityCfg:
    """Every knob of the short-horizon opportunity scanner, in one auditable place.

    The scanner produces a 0-100 *research* score per name from market features plus
    (live only) news catalysts. Weights below are convention, not fitted — they are
    counted in ``ValidationCfg.n_trials`` and the score is never presented as a return
    forecast. Components with no data for a name are renormalised away, never
    zero-filled, so a quiet-news name competes on its market components alone.
    """

    # Component weights (renormalised per name over available components).
    w_catalyst: float = 0.25       # catalyst strength (type x speculation x recency)
    w_credibility: float = 0.10    # source tier of the best catalyst
    w_momentum: float = 0.15       # short momentum + relative/sector strength
    w_volume: float = 0.15         # volume-spike confirmation
    w_sentiment: float = 0.10      # headline lexicon sentiment + direction
    w_technical: float = 0.15      # breakout proximity, channel position, trend
    w_timing: float = 0.10         # scheduled event inside / catalyst freshness

    # Alerting.
    alert_threshold: float = 70.0  # score needed to fire an alert
    max_alerts: int = 10           # cap per scan, best-first

    # Liquidity / manipulability gate (default ON; --include-illiquid overrides).
    min_price: float = 5.0                  # sub-$5 names are excluded
    min_median_dollar_volume: float = 5e6   # 60d median close*volume floor

    # Risk penalties subtracted from the 0-100 score (capped at penalty_cap).
    rsi_overheat: float = 75.0     # overextension penalty starts here
    chase_gap_atr: float = 3.0     # gap already this many ATRs = chasing penalty
    vol_blowout_ratio: float = 2.0 # 5d/60d realised-vol ratio above this = unstable
    penalty_cap: float = 25.0

    # Duplicate / stale alert protection.
    dedupe_days: int = 5           # same ticker+catalyst-type suppressed this long...
    realert_score_gain: float = 10.0  # ...unless the score improved by this much
    stale_after_days: int = 3      # alerts expire after this many trading days

    # Point-in-time catalyst proxies used by the backtest (realized events).
    event_gap_atr: float = 1.0     # |overnight gap| >= this many ATRs is an event
    event_vol_z: float = 2.0       # volume z-score >= this is an event
    catalyst_halflife_days: float = 2.0  # recency decay of catalyst strength

    # Forward-return horizons studied by the backtest (trading days).
    horizons: tuple = (1, 3, 5, 7)

    # News fetch behaviour (live scans only).
    news_max_age_s: float = 3600.0  # JSON news cache TTL — news must not be stale
    news_top_n: int = 15            # fetch news only for the best pre-scored names


OPPORTUNITY_CFG = OpportunityCfg()

SCANNER_BANNER: str = (
    "The opportunity scanner ranks trailing signals and news catalysts on a 0-100 "
    "research score. It does NOT predict prices, does not guarantee any stock will "
    "rise, and is not investment advice. Alert != recommendation."
)


# ---------------------------------------------------------------------------
# Optional API keys (absent -> graceful no-op)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ApiKeys:
    newsapi: str | None = field(default_factory=lambda: os.environ.get("NEWSAPI_KEY"))
    finnhub: str | None = field(default_factory=lambda: os.environ.get("FINNHUB_KEY"))
    alphavantage: str | None = field(default_factory=lambda: os.environ.get("ALPHAVANTAGE_KEY"))

    def any_available(self) -> bool:
        return any([self.newsapi, self.finnhub, self.alphavantage])


API_KEYS = ApiKeys()


NON_GOAL_BANNER: str = (
    "swing_harness researches and combines swing-trading edges under a risk budget. It "
    "does NOT predict prices. Backtest results are not live results. The `screen` output "
    "ranks trailing signals and is not a forecast. Not investment advice."
)
