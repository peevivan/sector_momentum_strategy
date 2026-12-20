"""
backtester.py
-------------
The Backtester answers the question: "if I had followed this strategy's weights
month after month, how much money would I have made, after paying trading costs?"

It does NOT know which strategy it is running; it only needs the weights. It works
with any object that has a `name` and a `target_weights(history)` method. That is
why the SAME backtester is used for the momentum strategy, the equal-weight
benchmark and SPY, which keeps the comparison fair.

The three ideas inside (the article's A3 and A4):

  1. DELAY.  Weights decided at the close of month t are held during month t+1.
     We never use a month's prices to decide how to invest in that same month
     (that would be "looking into the future"). In the code this is shift(1).

  2. DRIFT.  Over a month the ETFs move by different amounts, so the portfolio
     is no longer split exactly 1/3, 1/3, 1/3. Before trading, we compute the
     "drifted" weights we actually hold.

  3. COSTS.  To get back to the new target we must trade. The amount traded is
     called TURNOVER: the sum of |new weight - drifted weight|. Each unit of
     turnover costs cost_bps basis points (10 bps = 0.10%).
"""

import pandas as pd

from .backtest_result import BacktestResult
from .price_history import PriceHistory


class Backtester:
    """Simulates a strategy month by month and returns a BacktestResult."""

    def __init__(self, cost_bps: float = 10.0, start: str = "2000-01-31"):
        self.cost_bps = cost_bps
        # First month in which we earn a return. Using the same start for every
        # strategy gives all of them the same months and a fresh start.
        self.start = pd.Timestamp(start)

    def run(self, history: PriceHistory, strategy) -> BacktestResult:
        # --- 1. Ask the strategy what it wants to hold at each month-end -------
        signal_weights = strategy.target_weights(history)
        tickers = list(signal_weights.columns)
        monthly_returns = history.monthly_returns(tickers)

        # --- 2. The delay: weights chosen at the end of month t are HELD in t+1 -
        held = signal_weights.shift(1)
        held = held.loc[self.start:].copy()        # keep only months from the start date on

        if held.empty or held.iloc[0].isna().any():
            raise ValueError(
                f"Not enough price history to start at {self.start.date()}: the first "
                "month has no weights yet. Use a later start or a shorter lookback."
            )

        returns = monthly_returns.loc[held.index]   # the returns of the months we hold

        # --- 3. Return before costs: sum of (weight x that ETF's return) -------
        gross = (held * returns).sum(axis=1, min_count=1)

        # --- 4. Drift: what the weights have become by the END of each month ---
        drifted = held * (1 + returns)                       # each position grows or shrinks
        drifted = drifted.div(drifted.sum(axis=1), axis=0)   # divide by the total -> weights again

        # --- 5. Turnover: how much we must trade to get from last month's drifted
        #        weights to this month's target weights. -----------------------
        turnover = (held - drifted.shift(1)).abs().sum(axis=1)
        turnover.iloc[0] = 1.0     # the very first month we buy the whole portfolio

        # --- 6. Subtract the costs -------------------------------------------
        net = gross - turnover * self.cost_bps / 10_000

        return BacktestResult(
            strategy_name=strategy.name,
            signal_weights=signal_weights,
            held_weights=held,
            asset_returns=returns,
            gross=gross,
            net=net,
            turnover=turnover,
            cost_bps=self.cost_bps,
        )
