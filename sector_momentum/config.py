"""
config.py
---------
All the "settings" of the project live in this one file, so there is exactly one
place to look at (and change). To change the results, change a value here and run
main.py again. Nothing in this file *does* anything: it only defines constants
that the other files import.
"""

# ---------------------------------------------------------------------------
# The universe: the nine ORIGINAL Select Sector SPDR ETFs.
# They have all existed since December 1998, which gives us the longest history.
# (XLRE real estate and XLC communication services were added later; we can add
# them later if we want to.)
# ---------------------------------------------------------------------------
SECTORS = [
    "XLB",  # materials
    "XLE",  # energy
    "XLF",  # financials
    "XLI",  # industrials
    "XLK",  # technology
    "XLP",  # consumer staples
    "XLU",  # utilities
    "XLV",  # health care
    "XLY",  # consumer discretionary
]

# SPY tracks the S&P 500. It is the "just buy the market" benchmark.
BENCHMARK = "SPY"

# Everything we need to download from Yahoo Finance.
ALL_TICKERS = SECTORS + [BENCHMARK]

# ---------------------------------------------------------------------------
# Dates (same as the article, so our results are comparable to it)
# ---------------------------------------------------------------------------
DATA_START = "1998-12-01"   # we need prices from Dec 1998 to form the first signal
DATA_END = "2026-11-01"     # yfinance treats the end date as EXCLUSIVE, so the last day is 31 Oct 2026

# The first month in which we actually earn a return. We use the same month for
# every strategy and benchmark so that the comparison is fair.
FIRST_RETURN_MONTH = "2000-01-31"

# ---------------------------------------------------------------------------
# Strategy settings
# ---------------------------------------------------------------------------
LOOKBACK_MONTHS = 6   # "T" in the slide: rank the sectors by their return over the last 6 months
TOP_N = 3             # hold the top 3 sectors, in equal weights

# ---------------------------------------------------------------------------
# Costs and metrics
# ---------------------------------------------------------------------------
COST_BPS = 10.0         # 10 basis points = 0.10% charged on every unit of the portfolio traded
RISK_FREE_RATE = 0.04   # 4% per year, used only for the Sharpe ratio

# To reproduce the headline table of the article (a check that our code is right),
# set LOOKBACK_MONTHS = 12 and RISK_FREE_RATE = 0.0, run main.py, and compare the
# "Top 3 of 9" column with the article. Then put the values back.

# ---------------------------------------------------------------------------
# Files and folders
# ---------------------------------------------------------------------------
SAVED_PRICES_PATH = "data/prices_daily.csv"   # the downloaded prices are saved here on every run
OUTPUT_DIR = "output"                         # where the charts are saved
