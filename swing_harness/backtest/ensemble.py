"""Ensemble construction: rank strategies OOS, combine low-correlation edges, weight them.

The harness's thesis is that the portfolio of edges, not any single edge, is the product.
Combining return streams with low pairwise correlation cuts portfolio variance roughly by
the inverse of the effective number of independent bets — the closest thing to a free
lunch this business offers. Construction is deliberately simple and *walk-forward honest*:

1. On each training window, rank strategies by the configured OOS metric (Sortino by
   default — swing books care about downside, not symmetric vol).
2. Greedily accept strategies in rank order, skipping any whose train-window return
   correlation with an already-accepted member exceeds the cap (a duplicated edge adds
   correlation, not information — there is a test that a cloned strategy is excluded).
3. Weight members by inverse volatility ("risk parity lite") measured on the train window.
4. Apply those frozen weights to the *following test window only*; concatenated test
   windows form the ensemble's out-of-sample return stream.

If the ensemble's OOS deflated Sharpe fails to beat the best single strategy, the report
says so plainly — that result is information, not embarrassment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .. import config
from . import validation


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def _metric(returns: pd.Series, kind: str) -> float:
    """Sortino or Calmar of a daily return stream (annualised)."""
    r = returns.dropna()
    if len(r) < 40 or r.std(ddof=1) == 0:
        return float("nan")
    mu = float(r.mean())
    if kind == "calmar":
        equity = (1.0 + r).cumprod()
        years = len(r) / 252.0
        growth = float(equity.iloc[-1])
        cagr = growth ** (1.0 / years) - 1.0 if growth > 0 else float("nan")
        mdd = float((equity / equity.cummax() - 1.0).min())
        return cagr / abs(mdd) if mdd < 0 and np.isfinite(cagr) else float("nan")
    downside = r[r < 0]
    dd_std = math.sqrt(float((downside**2).mean())) if len(downside) else 0.0
    return mu / dd_std * math.sqrt(252.0) if dd_std > 0 else float("nan")


def select_members(
    train_returns: pd.DataFrame,
    cfg: config.EnsembleCfg = config.ENSEMBLE_CFG,
) -> list[str]:
    """Greedy rank-then-decorrelate selection on a training window.

    Strategies are ranked by the configured metric; each candidate is accepted only if its
    pairwise correlation with every already-accepted member stays at/below the cap. This
    is what keeps a duplicated (or re-parameterised twin) edge out of the book.
    """
    scores = {
        name: _metric(train_returns[name], cfg.rank_metric) for name in train_returns.columns
    }
    ranked = sorted(
        (n for n, s in scores.items() if np.isfinite(s) and s > cfg.min_oos_metric),
        key=lambda n: scores[n],
        reverse=True,
    )
    corr = train_returns.corr()
    members: list[str] = []
    for name in ranked:
        if len(members) >= cfg.max_members:
            break
        too_close = any(
            float(corr.loc[name, kept]) > cfg.max_pairwise_corr for kept in members
        )
        if not too_close:
            members.append(name)
    return members


def member_weights(
    train_returns: pd.DataFrame,
    members: list[str],
    cfg: config.EnsembleCfg = config.ENSEMBLE_CFG,
) -> pd.Series:
    """Train-window weights for the chosen members, capped per member.

    Default ``"score_over_vol"`` weights by **reward per unit risk**:
    ``w ∝ max(rank_metric, 0) / vol``. This fixes a measured flaw of pure inverse-vol
    weighting, which handed its largest weight (0.478 in the live 10y run) to a low-vol
    stream with a *negative* OOS return — inverse-vol rewards quietness regardless of
    sign. ``"inverse_vol"`` and ``"risk_parity"`` (inverse downside deviation) remain
    available for comparison.

    Every scheme then applies ``max_member_weight``: weights are iteratively clipped at
    the cap with the excess redistributed pro-rata, so no single stream can dominate the
    mix no matter what the scheme says.
    """
    if not members:
        return pd.Series(dtype=float)
    raw: dict[str, float] = {}
    for name in members:
        r = train_returns[name].dropna()
        sd = float(r.std(ddof=1)) if len(r) > 2 else float("nan")
        if cfg.weighting == "risk_parity":
            downside = r[r < 0]
            dsd = math.sqrt(float((downside**2).mean())) if len(downside) else float("nan")
            raw[name] = 1.0 / dsd if dsd and np.isfinite(dsd) and dsd > 0 else 0.0
        elif cfg.weighting == "inverse_vol":
            raw[name] = 1.0 / sd if sd and np.isfinite(sd) and sd > 0 else 0.0
        else:  # score_over_vol
            score = _metric(train_returns[name], cfg.rank_metric)
            score = max(score, 0.0) if np.isfinite(score) else 0.0
            raw[name] = score / sd if sd and np.isfinite(sd) and sd > 0 else 0.0
    w = pd.Series(raw, dtype=float)
    if float(w.sum()) <= 0:
        w = pd.Series(1.0 / len(members), index=members)
    else:
        w = w / float(w.sum())

    # Per-member cap. Feasibility check first: with fewer than ceil(1/cap) live
    # members, "sum to 1" and "each <= cap" cannot both hold — fall back to equal
    # weights among the live members (documented, deterministic). Otherwise clip and
    # redistribute the excess pro-rata until no member exceeds the cap.
    cap = cfg.max_member_weight
    live = int((w > 0).sum())
    if cap < 1.0 and live > 1:
        if cap * live < 1.0 - 1e-9:
            w = pd.Series(np.where(w > 0, 1.0 / live, 0.0), index=w.index)
        else:
            for _ in range(len(w) * 4):
                over = w > cap + 1e-12
                if not over.any():
                    break
                excess = float((w[over] - cap).sum())
                w[over] = cap
                headroom = (cap - w).clip(lower=0.0) * (w > 0)
                total_room = float(headroom.sum())
                if total_room <= 0:
                    break
                w += excess * headroom / total_room
            w = w / float(w.sum())
    return w


# ---------------------------------------------------------------------------
# Walk-forward ensemble
# ---------------------------------------------------------------------------
@dataclass
class EnsembleResult:
    """Out-of-sample ensemble stream plus the per-window construction audit trail."""

    oos_returns: pd.Series                       # concatenated test-window returns
    windows: list[dict] = field(default_factory=list)  # per-window members/weights/scale
    final_members: list[str] = field(default_factory=list)
    final_weights: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    final_scale: float = 1.0                     # ensemble-level vol-target multiplier
    correlation: pd.DataFrame = field(default_factory=pd.DataFrame)


def walk_forward_ensemble(
    strategy_returns: pd.DataFrame,
    val_cfg: config.ValidationCfg = config.VALIDATION_CFG,
    ens_cfg: config.EnsembleCfg = config.ENSEMBLE_CFG,
    *,
    target_vol: Optional[float] = None,
    scale_cap: float = 1.5,
) -> EnsembleResult:
    """Build the ensemble on each train window, hold it through the next test window.

    Selection and weighting on window *k* use only data inside window *k*'s training
    slice, and earn only window *k*'s test slice — so every ensemble decision is made
    before the returns it is graded on. The final window's members/weights are also
    reported as "current" (what `run.py ensemble` shows).

    When ``target_vol`` is given, the combined mix is additionally scaled toward that
    annualised vol using the **train-window** vol of the same mix, capped at
    ``scale_cap`` — still causal, since both the weights and the scale are frozen
    before the test window. This is what actually delivers a 20%+ budget: diversified
    mixes land well under their members' vol, so position-level sizing alone
    undershoots (measured: 6.6% realised vs an 11% target). A scale above 1.0 is
    leverage; financing costs for it are NOT modelled (see README limitations).
    """
    idx = strategy_returns.index
    windows = validation.walk_forward_windows(idx, val_cfg)
    pieces: list[pd.Series] = []
    audit: list[dict] = []
    final_members: list[str] = []
    final_weights = pd.Series(dtype=float)
    final_scale = 1.0

    for train_idx, test_idx in windows:
        train = strategy_returns.loc[train_idx]
        test = strategy_returns.loc[test_idx]
        members = select_members(train, ens_cfg)
        if not members:
            pieces.append(pd.Series(0.0, index=test_idx))
            audit.append({"test_start": test_idx[0], "members": [], "weights": {},
                          "scale": 0.0})
            continue
        w = member_weights(train, members, ens_cfg)
        scale = 1.0
        if target_vol is not None:
            mix_train = (train[members] * w).sum(axis=1)
            train_vol = float(mix_train.std(ddof=1)) * math.sqrt(252.0)
            if np.isfinite(train_vol) and train_vol > 0:
                scale = float(np.clip(target_vol / train_vol, 0.0, scale_cap))
        pieces.append((test[members] * w).sum(axis=1) * scale)
        audit.append({"test_start": test_idx[0], "members": members,
                      "weights": w.to_dict(), "scale": round(scale, 3)})
        final_members, final_weights, final_scale = members, w, scale

    oos = pd.concat(pieces).sort_index() if pieces else pd.Series(dtype=float)
    corr = strategy_returns.corr()
    return EnsembleResult(
        oos_returns=oos.rename("ensemble"),
        windows=audit,
        final_members=final_members,
        final_weights=final_weights,
        final_scale=final_scale,
        correlation=corr,
    )
