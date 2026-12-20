"""
data_loader.py
--------------
YahooLoader gets the raw prices and turns them into a PriceHistory.

Every time the program runs, the loader:
    1. downloads the prices from Yahoo Finance,
    2. saves them to a CSV file on your computer (replacing the previous one), so
       you can open the file and see exactly which data the results are based on.
       The program never reads this file back; it is only there for you to look at,
    3. checks that the data looks right and returns a PriceHistory.

If we ever get access to a different source (e.g. CRSP through WRDS), we only need
to write another loader class that also returns a PriceHistory. Nothing else in
the project would change.
"""

import os
import warnings

import pandas as pd

from .price_history import PriceHistory


class YahooLoader:
    """Downloads adjusted daily prices from Yahoo Finance."""

    def __init__(self, tickers, start, end, save_path):
        self.tickers = list(tickers)
        self.start = start            # first day to download
        self.end = end                # Yahoo treats this date as exclusive
        self.save_path = save_path    # where the downloaded prices are saved

    # ------------------------------------------------------------------
    # The one method other classes call
    # ------------------------------------------------------------------
    def load(self) -> PriceHistory:
        """Download the prices, save a copy of them, and return a PriceHistory."""
        print("Downloading prices from Yahoo Finance (this can take a few seconds)...")
        prices = self._download()
        self._save(prices)
        self._check(prices)
        return PriceHistory(prices[self.tickers])

    # ------------------------------------------------------------------
    # Helper methods (the leading underscore means "internal to this class")
    # ------------------------------------------------------------------
    def _download(self) -> pd.DataFrame:
        # yfinance is imported here, not at the top of the file, so that the other
        # files of the project can still be imported on a machine without it.
        import yfinance as yf

        # auto_adjust=True gives prices adjusted for dividends and splits.
        raw = yf.download(self.tickers, start=self.start, end=self.end,
                          auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            raise RuntimeError(
                "Yahoo Finance returned no data. Check your internet connection "
                "and try again (Yahoo sometimes rate-limits requests)."
            )

        prices = raw["Close"]                      # keep only the closing prices
        if isinstance(prices, pd.Series):          # (only happens with a single ticker)
            prices = prices.to_frame(self.tickers[0])
        return prices.dropna(how="all")            # drop days where nothing traded

    def _save(self, prices: pd.DataFrame) -> None:
        folder = os.path.dirname(self.save_path)
        if folder:
            os.makedirs(folder, exist_ok=True)     # create the data/ folder if needed
        prices.to_csv(self.save_path)              # replaces the file if it already exists
        print(f"Saved the downloaded prices to {self.save_path}")

    def _check(self, prices: pd.DataFrame) -> None:
        """Stop with a clear message (or warn) if the data does not look right."""
        missing = [t for t in self.tickers if t not in prices.columns]
        if missing:
            raise ValueError(f"Yahoo Finance returned no prices for: {missing}.")

        # Does every ticker start roughly when we asked for? (a late start means
        # a short history and we would lose months at the beginning)
        wanted_start = pd.Timestamp(self.start)
        for ticker in self.tickers:
            first = prices[ticker].first_valid_index()
            if first is None or first > wanted_start + pd.Timedelta(days=40):
                warnings.warn(f"{ticker} only starts on {first}; its history is shorter than requested.")

        # Does the data reach the end date we asked for?
        last = prices.index.max()
        if last < pd.Timestamp(self.end) - pd.Timedelta(days=10):
            warnings.warn(f"The data stops on {last.date()}, before the requested end {self.end}.")
