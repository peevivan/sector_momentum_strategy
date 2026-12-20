"""
strategy.py
-----------
A strategy answers ONE question: "at the end of each month, what share of my
money should be in each ETF?" It knows nothing about trading costs, returns or
performance. That is the job of the Backtester.

There are two independent classes here:

    SectorMomentumStrategy   our strategy: hold the sectors with the best recent returns
    BuyAndHoldStrategy       the SPY benchmark: put everything in one ETF and leave it

They do not inherit from a common class. The Backtester only needs each of them
to have two things:
    - a `name` (used in tables and charts), and
    - a `target_weights(history)` method that returns the weights it wants.
Anything with those two can be backtested, which is what keeps the comparison fair.
"""

import pandas as pd

from .config import SECTORS
from .price_history import PriceHistory


class SectorMomentumStrategy:
    """
    The strategy from the slide and from Section 4.1 of "151 Trading Strategies".

    At every month-end:
        1. MOMENTUM  measure each ETF's return over the last T months     (Eq. 361)
        2. RANK      order the ETFs from best to worst
        3. SELECT    keep the best N                                      (A1)
        4. WEIGHT    give each selected ETF an equal share, 1/N            (A2)

    N = 3 is the project's strategy. N = 9 (all nine ETFs) is the "equal-weight"
    benchmark: the same ETFs with no rotation, run through the same code.
    """

    def __init__(self, lookback_months: int, top_n: int, tickers=None, name: str = None):
        self.tickers = list(tickers) if tickers is not None else list(SECTORS)
        if lookback_months < 1:
            raise ValueError("lookback_months must be at least 1.")
        if not 1 <= top_n <= len(self.tickers):
            raise ValueError(f"top_n must be between 1 and {len(self.tickers)}.")

        self.lookback_months = lookback_months   # "T" in the article
        self.top_n = top_n                       # "N" in the article
        self.name = name or f"Top {top_n} of {len(self.tickers)} (T={lookback_months}m)"

    # ------------------------------------------------------------------
    # Step 1: momentum  (Eq. 361:  R(t) = P(t) / P(t-T) - 1)
    # ------------------------------------------------------------------
    def momentum(self, history: PriceHistory) -> pd.DataFrame:
        """
        How much each ETF has gained or lost over the last T months.
        A value of 0.20 means +20%.
        """
        prices = history.monthly[self.tickers]
        # shift(T) moves the table down T rows, so each row holds the price from
        # T months earlier. The first T rows are NaN (not enough history yet).
        return prices / prices.shift(self.lookback_months) - 1

    # ------------------------------------------------------------------
    # Step 2: rank  (1 = best momentum)
    # ------------------------------------------------------------------
    def ranks(self, momentum: pd.DataFrame) -> pd.DataFrame:
        """
        Rank the ETFs within each month (each row). axis=1 means "compare the
        values across the columns of one row". method="first" breaks ties by
        column order, so exactly N ETFs are always selected.
        """
        return momentum.rank(axis=1, ascending=False, method="first")

    # ------------------------------------------------------------------
    # Step 3: select the winners  (A1)
    # ------------------------------------------------------------------
    def select(self, momentum: pd.DataFrame, ranks: pd.DataFrame) -> pd.DataFrame:
        """1.0 for the top N ETFs, 0.0 for the rest, NaN where there is no momentum yet."""
        selected = (ranks <= self.top_n).astype(float)
        return selected.where(momentum.notna())

    # ------------------------------------------------------------------
    # Step 4: equal weights  (A2)
    # ------------------------------------------------------------------
    def weights(self, selected: pd.DataFrame) -> pd.DataFrame:
        """Divide each row by its total, so the N selected ETFs each get 1/N."""
        return selected.div(selected.sum(axis=1), axis=0)

    # ------------------------------------------------------------------
    # The method the Backtester calls: it just chains the four steps
    # ------------------------------------------------------------------
    def target_weights(self, history: PriceHistory) -> pd.DataFrame:
        """
        A table with one row per month-end and one column per ETF. The number in a
        cell is the share of the portfolio we WANT to hold in that ETF after looking
        at the prices up to that month-end. Each row adds up to 1. Rows with no
        signal yet are NaN.
        """
        momentum = self.momentum(history)
        ranks = self.ranks(momentum)
        selected = self.select(momentum, ranks)
        return self.weights(selected)

    # ------------------------------------------------------------------
    # For the rankings chart
    # ------------------------------------------------------------------
    def ranks_used_for_holdings(self, history: PriceHistory, months) -> pd.DataFrame:
        """
        The ranking that decided what we held in each of the given months.

        A ranking is measured at the END of a month, but it decides what we hold
        during the NEXT month (that is the one-month delay of the Backtester). So the
        row for month m holds the ranking measured at the end of month m-1. With this
        shift, the rankings chart lines up month by month with the holdings chart:
        the ETFs ranked 1 to N in a column are exactly the ones held that month.
        """
        ranks = self.ranks(self.momentum(history))
        return ranks.shift(1).loc[months]


class BuyAndHoldStrategy:
    """The benchmark: 100% in one ETF (SPY) all the time. No rotation, nothing to decide."""

    def __init__(self, ticker: str = "SPY", name: str = None):
        self.ticker = ticker
        self.name = name or f"{ticker} buy & hold"

    def target_weights(self, history: PriceHistory) -> pd.DataFrame:
        prices = history.monthly[[self.ticker]]
        # 1.0 wherever a price exists, NaN where it does not.
        return prices.notna().astype(float).where(prices.notna())
