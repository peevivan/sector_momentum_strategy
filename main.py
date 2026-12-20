"""
main.py
-------
The entry point of the project. It does very little itself: it creates the
objects, connects them and asks each one to do its job.

    YahooLoader -> PriceHistory -> strategies -> Backtester -> BacktestResult
                                                    -> PerformanceMetrics / ResultPlotter

Run it from the project folder with:    python3 main.py

All the settings (lookback, number of ETFs held, trading costs, risk-free rate...)
are in sector_momentum/config.py. To change them, edit that file and run again.
"""

import os

import matplotlib.pyplot as plt

from sector_momentum import config
from sector_momentum.backtester import Backtester
from sector_momentum.data_loader import YahooLoader
from sector_momentum.metrics import PerformanceMetrics
from sector_momentum.plotter import ResultPlotter
from sector_momentum.sensitivity_grid import SensitivityGrid
from sector_momentum.strategy import BuyAndHoldStrategy, SectorMomentumStrategy


def main():
    # --- 1. Data ----------------------------------------------------------------
    # Downloads the prices from Yahoo Finance and saves a copy in the data/ folder.
    loader = YahooLoader(config.ALL_TICKERS, config.DATA_START, config.DATA_END,
                         config.SAVED_PRICES_PATH)
    history = loader.load()
    print(history.describe())

    # --- 2. Strategies: the one we study and its benchmarks ------------------------
    n_sectors = len(config.SECTORS)
    main_strategy = SectorMomentumStrategy(config.LOOKBACK_MONTHS, config.TOP_N,
                                           name=f"Top {config.TOP_N} of {n_sectors}")
    strategies = {
        main_strategy.name: main_strategy,
        f"Top 1 of {n_sectors}": SectorMomentumStrategy(config.LOOKBACK_MONTHS, 1,
                                                        name=f"Top 1 of {n_sectors}"),
        # Holding all the sectors in equal weights = no rotation at all.
        f"Equal-weight {n_sectors}": SectorMomentumStrategy(config.LOOKBACK_MONTHS, n_sectors,
                                                            name=f"Equal-weight {n_sectors}"),
        # The benchmark: just buy SPY and never sell.
        "SPY": BuyAndHoldStrategy(config.BENCHMARK, name="SPY"),
    }

    # --- 3. Backtests -------------------------------------------------------------
    # The same backtester (same start month, same trading costs) runs every strategy,
    # SPY included, so every column of the results table is treated identically.
    backtester = Backtester(config.COST_BPS, config.FIRST_RETURN_MONTH)
    results = {name: backtester.run(history, strategy) for name, strategy in strategies.items()}

    # --- 4. Numbers -----------------------------------------------------------------
    metrics = PerformanceMetrics(config.RISK_FREE_RATE)
    months = results["SPY"].months
    print(f"\nSetup: T = {config.LOOKBACK_MONTHS} months, top {config.TOP_N}, "
          f"costs {config.COST_BPS:g} bps, sample {months[0].date()} to {months[-1].date()} "
          f"({len(months)} months)\n")
    print(metrics.comparison_table(results).round(2).to_string())

    # --- 5. Charts ------------------------------------------------------------------
    plotter = ResultPlotter()
    main_result = results[main_strategy.name]
    grid = SensitivityGrid(backtester, metrics).run(history)

    # The ranking that decided each month's holdings (see ranks_used_for_holdings).
    ranks = main_strategy.ranks_used_for_holdings(history, main_result.months)

    figures = {
        "equity_curves": plotter.equity_curves(results),
        "drawdowns": plotter.drawdowns(results),
        "holdings": plotter.holdings_heatmap(main_result),
        "rankings": plotter.ranking_heatmap(
            ranks, config.TOP_N,
            f"Sector rankings over time (T = {config.LOOKBACK_MONTHS} months)"),
        "sensitivity_sharpe": plotter.sensitivity_heatmap(
            grid["sharpe"], f"Sharpe ratio by setting (risk-free {config.RISK_FREE_RATE:.0%})"),
    }

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(os.path.join(config.OUTPUT_DIR, f"{name}.png"), dpi=150, bbox_inches="tight")
    print(f"\nCharts saved in the '{config.OUTPUT_DIR}' folder.")

    plt.show()      # open the charts in windows


if __name__ == "__main__":
    main()
