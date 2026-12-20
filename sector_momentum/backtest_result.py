"""
backtest_result.py
------------------
BacktestResult is the "container" for everything one backtest produced. The
Backtester creates it, and everything that DISPLAYS results (the metrics and the
charts) only reads from it. Nothing here recalculates the strategy.

Vocabulary used below:
    signal_weights  what the strategy wanted at each month-end (decided at that month-end)
    held_weights    what we actually HELD during each month (= signal_weights delayed by one month)
    gross / net     portfolio return of each month before / after trading costs
    turnover        fraction of the portfolio traded at the start of each month
"""

import pandas as pd


class BacktestResult:
    """Output of one backtest."""

    def __init__(self, strategy_name, signal_weights, held_weights, asset_returns,
                 gross, net, turnover, cost_bps):
        self.strategy_name = strategy_name
        self.signal_weights = signal_weights
        self.held_weights = held_weights
        self.asset_returns = asset_returns
        self.gross = gross
        self.net = net
        self.turnover = turnover
        self.cost_bps = cost_bps

    @property
    def months(self) -> pd.DatetimeIndex:
        """The months in which we hold a portfolio and earn a return."""
        return self.net.index

    def equity_curve(self, start_value: float = 100.0) -> pd.Series:
        """What start_value would have grown to, month by month (after costs)."""
        # (1 + r).cumprod() multiplies the monthly growth factors together.
        return start_value * (1 + self.net).cumprod()

    def drawdown(self, start_value: float = 100.0) -> pd.Series:
        """
        How far below its previous peak the portfolio is each month (0 = at a peak,
        -0.25 = 25% below). The starting value counts as the first peak, so a
        loss in the very first month shows up too.
        """
        equity = self.equity_curve(start_value)
        peak = equity.cummax().clip(lower=start_value)
        return equity / peak - 1
