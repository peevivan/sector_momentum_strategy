"""
fake_prices.py
--------------
A helper used ONLY by the tests (it is not part of the strategy program).

It makes up random prices so the tests can run without an internet connection and
always on exactly the same numbers. Because the prices are random, any "results"
built on them are meaningless; the tests only check that the code does the right
CALCULATIONS, not that the strategy makes money.
"""

import numpy as np
import pandas as pd

from sector_momentum.config import ALL_TICKERS


def make_fake_prices(start="1998-12-01", end="2026-10-31", seed=42, tickers=None) -> pd.DataFrame:
    """Random daily prices: all tickers share a 'market' shock plus their own shock."""
    tickers = list(tickers) if tickers is not None else list(ALL_TICKERS)
    rng = np.random.default_rng(seed)            # seeded, so the same numbers every time
    days = pd.bdate_range(start, end)            # business days only (Mon-Fri)

    market = rng.normal(0.0003, 0.010, len(days))        # the part all ETFs share
    prices = {}
    for ticker in tickers:
        own = rng.normal(0.0001, 0.008, len(days))       # the part specific to this ETF
        prices[ticker] = 100 * np.exp(np.cumsum(market + own))   # a random walk starting near 100
    frame = pd.DataFrame(prices, index=days)
    frame.index.name = "Date"
    return frame
