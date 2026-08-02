"""Validation & anti-overfitting: walk-forward windows, purged CV, deflated Sharpe,
bootstrap distributions, and regime splits.

A backtest number without these is a marketing number. The tools here exist to answer one
question honestly: *is the measured edge likely to be real, or is it the residue of
searching?*

* **Walk-forward windows** — rolling train→test splits. Strategy parameters in this
  harness are fixed by convention (not re-fit per window), so the walk-forward machinery
  is used where it genuinely matters: the *ensemble* is built on each train window and
  evaluated on the following test window, making strategy selection/weighting decisions
  out-of-sample.
* **Purged & embargoed K-fold** (López de Prado Ch.7) — swing trades span ~
  ``label_horizon`` bars, so observations near a test fold share information with it;
  purging drops them from training and the embargo kills residual serial correlation.
* **Deflated Sharpe Ratio** (Bailey & López de Prado) — discounts the observed Sharpe for
  the number of configurations tried and for skew/fat tails. This is the headline metric.
* **Block bootstrap** — resamples the return sequence in blocks (preserving short-range
  autocorrelation) to produce *distributions* of CAGR and max drawdown, not point
  estimates.
* **Regime split** — up/down trend and high/low vol regimes measured on the benchmark, so
  you can see where each edge works and where it breaks.
"""

from __future__ import annotations

import math
from typing import Iterator, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .. import config

EULER_MASCHERONI = 0.5772156649015329


# ---------------------------------------------------------------------------
# Walk-forward windows
# ---------------------------------------------------------------------------
def walk_forward_windows(
    index: pd.DatetimeIndex,
    cfg: config.ValidationCfg = config.VALIDATION_CFG,
) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Rolling (train, test) index pairs: train ``train_days``, test the next ``test_days``.

    Windows advance by ``test_days`` so test segments tile the sample without overlap —
    concatenated test segments form one continuous out-of-sample stream.
    """
    out = []
    start = 0
    n = len(index)
    while start + cfg.train_days + cfg.test_days <= n:
        train = index[start : start + cfg.train_days]
        test = index[start + cfg.train_days : start + cfg.train_days + cfg.test_days]
        out.append((train, test))
        start += cfg.test_days
    return out


# ---------------------------------------------------------------------------
# Purged & embargoed K-fold
# ---------------------------------------------------------------------------
class PurgedKFold:
    """K-fold splitter that purges overlapping label windows and embargoes the aftermath.

    A swing trade opened just before a test fold has an outcome window reaching *into* the
    fold; training on it leaks test information and flatters OOS scores. For each
    contiguous test fold this splitter drops the ``horizon`` observations before it
    (purge) and the ``embargo_pct`` band after it (embargo) from the training set.
    """

    def __init__(self, n_splits: int = 6, embargo_pct: float = 0.02) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(self, n_samples: int, horizon: int = 1) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        indices = np.arange(n_samples)
        embargo = int(n_samples * self.embargo_pct)
        for fold in np.array_split(indices, self.n_splits):
            if len(fold) == 0:
                continue
            t0, t1 = int(fold[0]), int(fold[-1])
            test_idx = indices[t0 : t1 + 1]
            mask = np.ones(n_samples, dtype=bool)
            mask[t0 : t1 + 1] = False
            mask[max(0, t0 - horizon) : t0] = False            # purge
            mask[t1 + 1 : min(n_samples, t1 + 1 + embargo)] = False  # embargo
            yield indices[mask], test_idx


# ---------------------------------------------------------------------------
# Probabilistic / deflated Sharpe
# ---------------------------------------------------------------------------
def probabilistic_sharpe_ratio(returns: pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true Sharpe > benchmark), adjusting for track length, skew, and kurtosis."""
    r = returns.dropna().astype(float)
    n = len(r)
    if n < 3 or r.std(ddof=1) == 0:
        return float("nan")
    sr = float(r.mean() / r.std(ddof=1))
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2))
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected best per-period Sharpe from ``n_trials`` tries of nothing (the null)."""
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
    """DSR: the PSR measured against the expected-max-Sharpe null (Bailey & LdP).

    Read as: the probability that the observed Sharpe is genuinely positive rather than
    the luckiest of ``n_trials`` tries, given the return distribution's skew/kurtosis.
    Near 1.0 = convincing; at or below ~0.5 = plausibly overfit. Count trials honestly —
    every strategy variant and parameter set searched belongs in ``n_trials``.
    """
    r = returns.dropna().astype(float)
    n = len(r)
    if n < 3 or r.std(ddof=1) == 0:
        return float("nan")
    sr = float(r.mean() / r.std(ddof=1))
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))
    if sr_variance is None:
        sr_variance = max((1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2) / (n - 1), 1e-12)
    return probabilistic_sharpe_ratio(r, expected_max_sharpe(n_trials, sr_variance))


# ---------------------------------------------------------------------------
# Block bootstrap
# ---------------------------------------------------------------------------
def block_bootstrap(
    returns: pd.Series,
    n_boot: int = 1000,
    block: int = 10,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap CAGR and max drawdown distributions from resampled return blocks.

    Blocks (default two weeks) preserve short-range autocorrelation that i.i.d.
    resampling would destroy — important because drawdowns live in the autocorrelation.
    Returns a frame with one row per resample: columns ``cagr`` and ``max_drawdown``.
    """
    r = returns.dropna().to_numpy(dtype=float)
    n = len(r)
    if n < block * 3:
        return pd.DataFrame(columns=["cagr", "max_drawdown"])
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    rows = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        sample = np.concatenate([r[s : s + block] for s in starts])[:n]
        equity = np.cumprod(1.0 + sample)
        growth = float(equity[-1])
        years = n / 252.0
        cagr = growth ** (1.0 / years) - 1.0 if growth > 0 else float("nan")
        mdd = float((equity / np.maximum.accumulate(equity) - 1.0).min())
        rows.append((cagr, mdd))
    return pd.DataFrame(rows, columns=["cagr", "max_drawdown"])


def bootstrap_ci(dist: pd.Series, level: float = 0.90) -> tuple[float, float]:
    """Central confidence interval of a bootstrap distribution."""
    if len(dist) == 0:
        return (float("nan"), float("nan"))
    lo = (1.0 - level) / 2.0
    return (float(dist.quantile(lo)), float(dist.quantile(1.0 - lo)))


# ---------------------------------------------------------------------------
# Regime split
# ---------------------------------------------------------------------------
def regime_masks(
    benchmark_close: pd.Series,
    cfg: config.ValidationCfg = config.VALIDATION_CFG,
) -> dict[str, pd.Series]:
    """Boolean masks for four regimes, all defined on *trailing* benchmark data.

    Trend: benchmark above/below its 200-day MA. Volatility: trailing 20-day benchmark
    vol above/below its expanding ``high_vol_quantile``. Trailing definitions keep the
    split causal — a regime label at day t never peeks past t.
    """
    close = benchmark_close.dropna()
    ma200 = close.rolling(200, min_periods=200).mean()
    up = (close > ma200).reindex(close.index).fillna(False)

    vol = np.log(close).diff().rolling(20, min_periods=20).std(ddof=1) * np.sqrt(252.0)
    thresh = vol.expanding(min_periods=60).quantile(cfg.high_vol_quantile)
    high_vol = (vol > thresh).fillna(False)

    return {
        "up_trend": up,
        "down_trend": ~up,
        "high_vol": high_vol,
        "low_vol": ~high_vol,
    }


def regime_table(
    returns: pd.Series,
    benchmark_close: pd.Series,
    cfg: config.ValidationCfg = config.VALIDATION_CFG,
) -> pd.DataFrame:
    """Annualised return/vol/Sharpe of a return stream inside each regime."""
    masks = regime_masks(benchmark_close, cfg)
    rows = {}
    for name, mask in masks.items():
        seg = returns.reindex(mask.index).where(mask).dropna()
        if len(seg) < 20 or seg.std(ddof=1) == 0:
            rows[name] = {"ann_ret": float("nan"), "ann_vol": float("nan"),
                          "sharpe": float("nan"), "n_days": float(len(seg))}
            continue
        mu, sd = float(seg.mean()), float(seg.std(ddof=1))
        rows[name] = {
            "ann_ret": mu * 252.0,
            "ann_vol": sd * math.sqrt(252.0),
            "sharpe": mu / sd * math.sqrt(252.0),
            "n_days": float(len(seg)),
        }
    return pd.DataFrame.from_dict(rows, orient="index")
