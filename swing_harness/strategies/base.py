"""Strategy interface and the state-machine helpers strategies build on.

A strategy's job is narrow: emit, for each day *t* and each name, a **desired signed
position state** for that day using only information available through *t*. It does *not*
decide size (that is the risk layer) and it does *not* decide fills (that is the engine,
which lags execution by a bar). Keeping those concerns separate is what makes the
no-look-ahead guarantee tractable — a strategy literally cannot express a forward-looking
trade because it only ever returns a state series aligned to trailing indicators.

Two extension points:

* Single-name strategies implement :meth:`generate_signals` (one OHLCV frame in, a
  ``target``/``size_hint`` frame out). The default :meth:`target_positions` maps it across
  the universe.
* Cross-sectional and pairs strategies override :meth:`target_positions` directly, because
  their signal is a property of the whole panel, not one name.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .. import config


def hold_state(entry: np.ndarray, exit_: np.ndarray, max_hold: Optional[int] = None) -> np.ndarray:
    """Convert long entry/exit pulses into a persistent {0,1} holding state.

    Scans forward: enter (state→1) on the first ``entry`` while flat, exit (state→0) on the
    first ``exit_`` while held. An optional ``max_hold`` forces an exit after that many bars
    — the swing-horizon time stop that keeps mean-reversion trades from becoming
    indefinite. Because ``entry[t]``/``exit_[t]`` are computed from trailing data,
    ``state[t]`` (the position *as of the close of t*) never depends on the future.
    """
    n = len(entry)
    out = np.zeros(n, dtype=float)
    state = 0.0
    days_in = 0
    for t in range(n):
        if state == 0.0 and entry[t]:
            state, days_in = 1.0, 0
        elif state == 1.0:
            days_in += 1
            if exit_[t] or (max_hold is not None and days_in >= max_hold):
                state, days_in = 0.0, 0
        out[t] = state
    return out


def directional_state(
    long_entry: np.ndarray,
    long_exit: np.ndarray,
    short_entry: np.ndarray,
    short_exit: np.ndarray,
    max_hold: Optional[int] = None,
) -> np.ndarray:
    """Long/short state machine returning {-1, 0, +1}.

    From flat, a long or short entry opens the corresponding side; the matching exit, an
    opposite-side entry, or (optionally) ``max_hold`` elapsed bars closes/flips it. All
    inputs are trailing, so the output is causal.
    """
    n = len(long_entry)
    out = np.zeros(n, dtype=float)
    state = 0.0
    days_in = 0
    for t in range(n):
        if state == 0.0:
            if long_entry[t]:
                state, days_in = 1.0, 0
            elif short_entry[t]:
                state, days_in = -1.0, 0
        elif state == 1.0:
            days_in += 1
            if short_entry[t]:
                state, days_in = -1.0, 0
            elif long_exit[t] or (max_hold is not None and days_in >= max_hold):
                state, days_in = 0.0, 0
        elif state == -1.0:
            days_in += 1
            if long_entry[t]:
                state, days_in = 1.0, 0
            elif short_exit[t] or (max_hold is not None and days_in >= max_hold):
                state, days_in = 0.0, 0
        out[t] = state
    return out


class Strategy:
    """Base class for all strategies.

    Attributes:
        key: Config key into ``config.STRATEGY_PARAMS`` and the strategy registry name.
        allow_short: Whether the strategy may take short positions.
        manages_own_exits: When True the engine skips its directional exit overlay
            (ATR stops / trend break / time stop) for this strategy. Market-neutral
            strategies set this: a pair's short leg in an up-trending name is not a
            directional bet, and a trend-break rule would wrongly kill it on entry —
            such strategies carry their own exit logic (e.g. spread z-score stops).
        regime_gated: When True the engine scales this strategy's long exposure down
            while the benchmark trades below its 200d MA. Applies to long
            trend-following strategies, whose edge was measured to invert in
            down-trend regimes (Sharpe +1.17 up vs -2.47 down on the live 10y run).
            Mean-reversion keeps its own per-name trend filter; market-neutral
            strategies are directionless — both stay ungated.
        trend_exit_ma: Controls the engine's trend-break exit for this strategy.
            ``None`` (default) uses the profile's ``exit_cfg.trend_ma``; ``0``
            disables the engine trend-break entirely — for strategies whose *own*
            logic already exits on a trend break, where a second, shorter engine MA
            would fight it (measured: ts_momentum churned to 5.3d holds / 125x
            turnover with the 50d engine exit under its 100d strategy exit); any
            other int uses that MA length instead.
        params: Merged default + override parameters.
    """

    key: str = "base"
    allow_short: bool = False
    manages_own_exits: bool = False
    regime_gated: bool = False
    trend_exit_ma: Optional[int] = None

    def __init__(self, params: Optional[dict] = None) -> None:
        self.params = {**config.STRATEGY_PARAMS.get(self.key, {}), **(params or {})}

    @property
    def name(self) -> str:
        return self.key

    # -- single-name interface -------------------------------------------------
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a frame indexed like ``df`` with columns ``target`` ({-1,0,1}) and
        ``size_hint`` (>=0). Single-name strategies override this."""
        raise NotImplementedError(
            f"{self.key} is a cross-sectional/panel strategy; use target_positions()."
        )

    # -- evidence ---------------------------------------------------------------
    def explain(self, df: pd.DataFrame, panel: Optional[dict] = None) -> dict[str, str]:
        """Current values of this strategy's entry conditions, for the evidence card.

        Returns ``{condition: "value (threshold)"}`` describing the *trailing* state
        that made (or would make) the signal fire — e.g. the breakout level actually
        broken, the ADX reading vs its floor. This is documentation of the setup, not
        a forecast: it says what the data looked like, never what the price will do.
        Strategies without a meaningful per-name story return ``{}``.
        """
        return {}

    # -- panel interface -------------------------------------------------------
    def target_positions(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Return a ``date x ticker`` panel of signed, pre-risk target weights.

        The default maps :meth:`generate_signals` across every name and aligns the results
        onto the union calendar (absent = flat). Panel strategies override this.
        """
        cols: dict[str, pd.Series] = {}
        for ticker, df in panel.items():
            if df is None or df.empty:
                continue
            sig = self.generate_signals(df)
            cols[ticker] = (sig["target"] * sig["size_hint"]).rename(ticker)
        if not cols:
            return pd.DataFrame()
        weights = pd.DataFrame(cols).sort_index()
        return weights.reindex(sorted_union_index(panel)).fillna(0.0)

    @staticmethod
    def _frame(index: pd.Index, target: np.ndarray, size_hint: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Helper to assemble the standard single-name signal frame."""
        if size_hint is None:
            size_hint = np.ones(len(index))
        return pd.DataFrame({"target": target, "size_hint": size_hint}, index=index)


def sorted_union_index(panel: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """Sorted union of all per-ticker calendars in a panel."""
    idx: Optional[pd.Index] = None
    for df in panel.values():
        if df is None or df.empty:
            continue
        idx = df.index if idx is None else idx.union(df.index)
    return pd.DatetimeIndex([]) if idx is None else pd.DatetimeIndex(sorted(idx))


def rebalance_dates(index: pd.DatetimeIndex, freq: str = "W") -> list[pd.Timestamp]:
    """Last trading day within each calendar period of ``index``.

    Uses period grouping (``to_period``) rather than the deprecated ``"M"`` resample
    alias, so it is stable across pandas versions and always lands on a real trading day.
    """
    alias = {"W": "W", "M": "M", "Q": "Q", "2W": "2W"}.get(freq, freq)
    grouper = index.to_period(alias)
    ser = pd.Series(index, index=index)
    return list(ser.groupby(grouper).last().values)
