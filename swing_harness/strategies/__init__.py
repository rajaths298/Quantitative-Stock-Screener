"""Strategy library and registry.

``REGISTRY`` maps strategy key -> class for everything the CLI and research pipeline can
run. The news overlay is not in the registry (it wraps another strategy rather than
standing alone); apply it explicitly where wanted.
"""

from __future__ import annotations

from .base import Strategy
from .breakout import DonchianBreakout
from .gap import GapPlays
from .ma_systems import MACrossover
from .mean_reversion import BollingerReversion, RSI2Reversion
from .momentum import CrossSectionalMomentum, High52Breakout, TimeSeriesMomentum
from .news_overlay import NewsOverlay
from .pairs import PairsTrading

REGISTRY: dict[str, type] = {
    cls.key: cls
    for cls in (
        TimeSeriesMomentum,
        CrossSectionalMomentum,
        High52Breakout,
        RSI2Reversion,
        BollingerReversion,
        DonchianBreakout,
        MACrossover,
        GapPlays,
        PairsTrading,
    )
}

__all__ = [
    "Strategy",
    "REGISTRY",
    "TimeSeriesMomentum",
    "CrossSectionalMomentum",
    "High52Breakout",
    "RSI2Reversion",
    "BollingerReversion",
    "DonchianBreakout",
    "MACrossover",
    "GapPlays",
    "PairsTrading",
    "NewsOverlay",
]
