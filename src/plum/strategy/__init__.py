from __future__ import annotations

from plum.strategy.base import (
    BaseStrategy,
    MultiFactorSignalStrategy,
    MultiFactorStrategy,
    PositionOptimizer,
    RebalanceMixin,
    StatefulMixin,
    StrategyContext,
    WindowedStrategy,
)
from plum.strategy.buy_and_hold import BuyAndHoldStrategy
from plum.strategy.macross import MACrossStrategy
from plum.strategy.trend_following import MarketRegime, TrendFollowingStrategy
from plum.strategy.hybrid import HybridSmallCapMAStrategy

__all__ = [
    "BaseStrategy",
    "BuyAndHoldStrategy",
    "HybridSmallCapMAStrategy",
    "MACrossStrategy",
    "MarketRegime",
    "MultiFactorSignalStrategy",
    "MultiFactorStrategy",
    "PositionOptimizer",
    "RebalanceMixin",
    "StatefulMixin",
    "StrategyContext",
    "TrendFollowingStrategy",
    "WindowedStrategy",
]
