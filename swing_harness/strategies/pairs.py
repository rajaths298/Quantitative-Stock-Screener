"""Cointegration-based pairs trading (market-neutral stat-arb).

Two cointegrated names share a stochastic trend; their hedge-ratio spread is stationary
and mean-reverting, so stretched spreads can be traded back toward equilibrium with (in
principle) no market exposure. Everything here is **formation-window point-in-time**:

* Pairs are (re)selected on a schedule using only the trailing ``formation`` window.
* The hedge ratio and the spread's mean/std are *frozen* from that window — the live
  z-score never uses statistics that include the bars being traded (that would be a subtle
  but classic look-ahead).

Cointegration testing uses statsmodels' Engle-Granger test when available and degrades to
a numpy OLS + autocorrelation heuristic otherwise, so the harness never hard-requires
statsmodels. A correlation prescreen keeps the O(n^2) pair search cheap.
"""

from __future__ import annotations

import itertools
from typing import Optional

import numpy as np
import pandas as pd

from ..data.prices import close_panel
from .base import Strategy

try:  # optional dependency — graceful fallback below
    from statsmodels.tsa.stattools import coint as _sm_coint
except Exception:  # pragma: no cover - exercised only without statsmodels
    _sm_coint = None


def _hedge_ratio(y: np.ndarray, x: np.ndarray) -> float:
    """OLS slope of y on x (with intercept) — the classic Engle-Granger hedge ratio."""
    x1 = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(x1, y, rcond=None)
    return float(beta[1])


def coint_pvalue(y: np.ndarray, x: np.ndarray) -> float:
    """P-value that y and x are cointegrated (lower = stronger evidence).

    Uses statsmodels' Engle-Granger test when installed. The fallback scores the
    residual's lag-1 autocorrelation: a strongly mean-reverting residual (low phi) maps to
    a low pseudo-p-value. Cruder than ADF, but monotone in the same evidence and
    dependency-free.
    """
    if _sm_coint is not None:
        try:
            return float(_sm_coint(y, x)[1])
        except Exception:
            return 1.0
    resid = y - (_hedge_ratio(y, x) * x)
    resid = resid - resid.mean()
    denom = float(np.dot(resid, resid))
    if denom <= 0:
        return 1.0
    phi = float(np.dot(resid[1:], resid[:-1])) / denom
    return float(np.clip((phi - 0.5) * 2.0, 0.0, 1.0))  # phi<=0.5 -> 0.0, phi>=1 -> 1.0


class PairsTrading(Strategy):
    """Trade the z-score of frozen-parameter spreads on cointegrated pairs.

    Entry when |z| >= ``entry_z`` (long the cheap leg, short the rich leg, hedge-ratio
    weighted); exit when |z| <= ``exit_z``; hard stop when |z| >= ``stop_z`` (the
    relationship has probably broken); time stop after ``max_hold`` bars. Each active pair
    gets an equal share of the strategy's gross budget.
    """

    key = "pairs"
    allow_short = True
    # The spread has its own exits (exit_z, stop_z, max_hold); directional stops applied
    # per-leg would kill hedges instantly (e.g. trend-break on the short leg of a pair
    # in an up-trending name), so the engine's exit overlay is disabled.
    manages_own_exits = True

    def _select_pairs(
        self, window: pd.DataFrame, max_pairs: int, pvalue_cap: float
    ) -> list[tuple[str, str, float, float, float]]:
        """Pick the strongest cointegrated pairs from a formation window.

        Returns tuples of (a, b, hedge, spread_mean, spread_std), all computed strictly
        inside the window. A correlation prescreen (top-40 return pairs) bounds the number
        of expensive cointegration tests.
        """
        window = window.dropna(axis=1)
        if window.shape[1] < 2:
            return []
        rets = window.pct_change(fill_method=None).dropna()
        corr = rets.corr()
        candidates = sorted(
            itertools.combinations(corr.columns, 2),
            key=lambda ab: corr.loc[ab[0], ab[1]],
            reverse=True,
        )[:40]

        scored = []
        for a, b in candidates:
            pv = coint_pvalue(window[a].to_numpy(), window[b].to_numpy())
            if pv <= pvalue_cap:
                scored.append((pv, a, b))
        scored.sort()

        out = []
        used: set[str] = set()
        for pv, a, b in scored:
            if a in used or b in used:  # one bet per name — no stacked spreads
                continue
            h = _hedge_ratio(window[a].to_numpy(), window[b].to_numpy())
            spread = window[a] - h * window[b]
            std = float(spread.std(ddof=1))
            if std <= 0 or not np.isfinite(std):
                continue
            out.append((a, b, h, float(spread.mean()), std))
            used.update((a, b))
            if len(out) >= max_pairs:
                break
        return out

    def explain(self, df: pd.DataFrame, panel=None) -> dict[str, str]:
        """Pairs positions are properties of a spread, not one leg; the honest per-name
        statement is just that this leg belongs to a market-neutral cointegrated pair."""
        p = self.params
        return {
            "role": "one leg of a market-neutral cointegrated pair",
            "trade rule": (f"enter |spread z| >= {p['entry_z']:g}, exit <= {p['exit_z']:g}, "
                           f"stop >= {p['stop_z']:g}, max {p['max_hold']}d"),
        }

    def target_positions(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        p = self.params
        close = close_panel(panel)
        if close.empty or close.shape[1] < 2:
            return pd.DataFrame()
        idx = close.index
        weights = pd.DataFrame(0.0, index=idx, columns=close.columns)

        form = int(p["formation"])
        step = max(form // 4, 21)  # re-form quarterly relative to the formation window
        t = form
        while t < len(idx):
            window = close.iloc[t - form : t]
            pairs = self._select_pairs(window, p["max_pairs"], p["coint_pvalue"])
            end = min(t + step, len(idx))
            for a, b, h, mu, sd in pairs:
                # Walk the trading window with frozen (point-in-time) parameters.
                za = close[a].iloc[t:end]
                zb = close[b].iloc[t:end]
                z = ((za - h * zb) - mu) / sd
                state = 0.0
                days = 0
                per_pair = 1.0 / p["max_pairs"]
                for i, (d, zval) in enumerate(z.items()):
                    if not np.isfinite(zval):
                        continue
                    if state == 0.0:
                        if zval >= p["entry_z"]:
                            state, days = -1.0, 0   # spread rich: short a, long b
                        elif zval <= -p["entry_z"]:
                            state, days = 1.0, 0    # spread cheap: long a, short b
                    else:
                        days += 1
                        stretched = abs(zval) >= p["stop_z"]
                        reverted = abs(zval) <= p["exit_z"]
                        if reverted or stretched or days >= p["max_hold"]:
                            state, days = 0.0, 0
                    if state != 0.0:
                        weights.loc[d, a] += state * per_pair * 0.5
                        weights.loc[d, b] += -state * per_pair * 0.5
            t = end
        return weights
