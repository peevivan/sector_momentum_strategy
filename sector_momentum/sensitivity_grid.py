"""
sensitivity_grid.py
-------------------
An optional extra class. It asks: "does the strategy only work for one lucky
setting?" It re-runs the strategy for many combinations of the lookback T and
the number of ETFs held N, on exactly the same months, and collects the Sharpe
ratio and CAGR of each. The article does the same with T in {3,6,9,12} and
N in {1,2,3,4}.

If neighbouring cells of the grid look similar, the strategy is robust. If one
cell is great and its neighbours are poor, that result is probably luck.
"""

import pandas as pd

from .backtester import Backtester
from .metrics import PerformanceMetrics
from .price_history import PriceHistory
from .strategy import SectorMomentumStrategy


class SensitivityGrid:
    def __init__(self, backtester: Backtester, metrics: PerformanceMetrics,
                 lookbacks=(3, 6, 9, 12), top_ns=(1, 2, 3, 4)):
        self.backtester = backtester
        self.metrics = metrics
        self.lookbacks = list(lookbacks)
        self.top_ns = list(top_ns)

    def run(self, history: PriceHistory) -> dict:
        """Return {"sharpe": table, "cagr": table}; rows are lookbacks T, columns are N."""
        sharpe = pd.DataFrame(index=self.lookbacks, columns=self.top_ns, dtype=float)
        cagr = pd.DataFrame(index=self.lookbacks, columns=self.top_ns, dtype=float)
        sharpe.index.name = "Lookback T (months)"
        cagr.index.name = "Lookback T (months)"
        sharpe.columns.name = "ETFs held (N)"
        cagr.columns.name = "ETFs held (N)"

        for lookback in self.lookbacks:
            for top_n in self.top_ns:
                strategy = SectorMomentumStrategy(lookback_months=lookback, top_n=top_n)
                result = self.backtester.run(history, strategy)
                summary = self.metrics.summarise(result.net)
                sharpe.loc[lookback, top_n] = summary["sharpe"]
                cagr.loc[lookback, top_n] = summary["cagr_pct"]
        return {"sharpe": sharpe, "cagr": cagr}
