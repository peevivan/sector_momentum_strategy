# Sector momentum rotation

Backtest of the strategy from Section 4.1 of *151 Trading Strategies* (Kakushadze & Serur, 2018),
following the quantstr.at article. Every month: rank the nine original SPDR sector ETFs by their
return over the last T months, hold the top N in equal weights, charge trading costs, and compare
with SPY and with holding all nine ETFs equally.

## Setup (once)

    python3 -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate
    python3 -m pip install -r requirements.txt

If pip fails to install a package on Python 3.15, create the environment with Python 3.13
(the version the article used) instead.

## Run

    python3 main.py

Every run downloads the prices from Yahoo Finance and saves them to `data/prices_daily.csv`
(replacing the previous file) so you can see exactly which data was used. The results table is
printed, and the charts are saved in `output/` and shown in windows.

All the settings are in `sector_momentum/config.py`: the lookback `LOOKBACK_MONTHS`, the number of
ETFs held `TOP_N`, the trading cost `COST_BPS`, the risk-free rate `RISK_FREE_RATE`, the dates and
the ETFs. Change a value there and run again.

To check the code against the article, set `LOOKBACK_MONTHS = 12` and `RISK_FREE_RATE = 0.0`
and compare the "Top 3 of 9" column with the article's table (CAGR 8.69%, Sharpe 0.64, max
drawdown -39.2%, turnover 46%). Small differences are normal because Yahoo can revise prices; SPY
now also pays the one-off 10 bps purchase cost, so its column differs from the article by about 0.1%.

## How the classes fit together

    YahooLoader      downloads the prices and saves a copy              -> PriceHistory
    PriceHistory     daily and month-end prices, monthly returns
    SectorMomentumStrategy   momentum -> rank -> select -> equal weights (Eq. 361, A1, A2)
    BuyAndHoldStrategy       the SPY benchmark
    Backtester       one-month delay, weight drift, turnover, costs     -> BacktestResult (A3, A4)
    BacktestResult   returns, weights and turnover of one backtest
    PerformanceMetrics   CAGR, volatility, Sharpe, drawdown, tables
    SensitivityGrid  re-runs the strategy for many (T, N) settings
    ResultPlotter    all charts (matplotlib + seaborn)
    main.py          creates the objects and connects them

## Charts (saved in `output/`)

- `equity_curves.png`, `drawdowns.png`: performance against the benchmarks
- `holdings.png`: which ETFs were held in each month
- `rankings.png`: how each ETF ranked in each month. A column shows the ranking that decided
  that month's holdings (measured at the previous month-end), so it lines up with `holdings.png`
- `sensitivity_sharpe.png`: Sharpe ratio for different lookbacks T and numbers of ETFs N

## Tests (optional)

The `tests/` folder checks the maths of the program on made-up prices (no internet needed). It is
separate from the program: the tests import the program, never the other way round.

    python3 -m pytest -v

## Choices to know about

- Costs: 10 bps on every unit traded, measured against drift-adjusted weights; the first month
  buys the whole portfolio. Every strategy and benchmark, SPY included, is charged the same way.
- Sharpe ratio: calculated with the risk-free rate in `config.py` (4% by default).
- Every strategy starts with fresh capital in January 2000 (first signal December 1999).
- Prices are dividend-adjusted closes from Yahoo, which can be revised over time.
