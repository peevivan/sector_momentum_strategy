"""
price_history.py
----------------
PriceHistory is the "data holder" class of the project. It holds the prices and
answers questions about them. Every other class receives a PriceHistory, so none
of them needs to know WHERE the prices came from (Yahoo today, perhaps another
data source later).

What is a DataFrame? It is a table from the pandas library. Here:
    - each ROW is a date,
    - each COLUMN is a ticker (XLB, XLE, ... SPY),
    - each cell is the adjusted closing price of that ETF on that date.
"Adjusted" means the price has been corrected for dividends and splits, so a
price series behaves like the real return you would have earned.
"""

import pandas as pd


class PriceHistory:
    """Daily prices for several tickers, plus the month-end prices derived from them."""

    def __init__(self, daily_prices: pd.DataFrame):
        if daily_prices.empty:
            raise ValueError("PriceHistory needs at least one row of prices.")

        # Put the dates in order (oldest first). Everything downstream relies on this.
        prices = daily_prices.sort_index()

        # Some downloads carry a timezone on the dates; we remove it so that all
        # dates are plain calendar dates and compare cleanly with each other.
        if getattr(prices.index, "tz", None) is not None:
            prices.index = prices.index.tz_localize(None)

        self._daily = prices
        self._monthly = None   # calculated the first time it is needed (see 'monthly')

    # ------------------------------------------------------------------
    # Simple accessors: they just hand back the stored data
    # ------------------------------------------------------------------
    @property
    def daily(self) -> pd.DataFrame:
        """The daily adjusted closing prices."""
        return self._daily

    @property
    def tickers(self) -> list:
        """The ticker names (the column names of the table)."""
        return list(self._daily.columns)

    @property
    def monthly(self) -> pd.DataFrame:
        """
        Month-end prices: one row per calendar month, holding the LAST available
        price of that month (i.e. the close of the last trading day).

        resample("ME") groups the daily rows by calendar month ("ME" = month end),
        and .last() takes the last price in each group. The row is labelled with
        the calendar month-end date (e.g. 2008-12-31), even when the market was
        closed that day.
        """
        if self._monthly is None:
            self._monthly = self._daily.resample("ME").last()
        return self._monthly

    # ------------------------------------------------------------------
    # Calculations
    # ------------------------------------------------------------------
    def monthly_returns(self, tickers=None) -> pd.DataFrame:
        """
        The return of each ticker in each month, as a fraction (0.05 means +5%).

            return(m) = price(m) / price(m-1) - 1

        The first row is NaN ("not a number" = missing) because there is no
        earlier month to compare with.
        """
        prices = self.monthly if tickers is None else self.monthly[list(tickers)]
        # prices.shift(1) is the same table moved down one row, so each row now
        # holds LAST month's price. Dividing the two tables works cell by cell.
        return prices / prices.shift(1) - 1

    def first_valid_dates(self) -> pd.Series:
        """For each ticker, the first date on which it has a price."""
        return self._daily.apply(lambda column: column.first_valid_index())

    def describe(self) -> str:
        """A short human-readable summary, handy for printing after loading data."""
        first = self._daily.index[0].date()
        last = self._daily.index[-1].date()
        return (f"{len(self.tickers)} tickers, {len(self._daily)} daily rows "
                f"({first} to {last}), {len(self.monthly)} month-end rows")
