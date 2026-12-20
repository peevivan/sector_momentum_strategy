"""
metrics.py
----------
PerformanceMetrics turns a series of monthly returns into the numbers people use
to judge a strategy. The formulas are the same as in the article, so our tables
can be compared with theirs.

    CAGR           compound annual growth rate: the steady yearly rate that would
                   give the same final result
    Volatility     how much the monthly returns bounce around, scaled to a year
    Sharpe ratio   extra return over the risk-free rate, per unit of volatility
    Max drawdown   the biggest fall from a previous peak
    Hit rate       share of months with a positive return
"""

import numpy as np
import pandas as pd


class PerformanceMetrics:
    """Calculates performance numbers from monthly returns."""

    def __init__(self, risk_free_rate: float = 0.04):
        # Yearly risk-free rate (0.04 = 4%). Only the Sharpe ratio uses it.
        self.risk_free_rate = risk_free_rate

    def summarise(self, returns: pd.Series, label: str = "") -> dict:
        """All the numbers for one series of monthly returns (fractions, 0.01 = 1%)."""
        returns = returns.dropna()
        n_months = len(returns)
        if n_months == 0:
            raise ValueError("Cannot summarise an empty return series.")

        years = n_months / 12

        # Equity curve starting at 1.0. Putting the 1.0 in front means a loss in
        # the first month still counts as a drawdown.
        equity = np.concatenate([[1.0], (1 + returns).cumprod().to_numpy()])
        peak = np.maximum.accumulate(equity)        # highest value reached so far
        drawdown = equity / peak - 1

        std = returns.std(ddof=1)                   # sample standard deviation of monthly returns
        sqrt12 = np.sqrt(12)                        # monthly -> yearly scaling

        # The yearly risk-free rate expressed as a monthly rate (compounding).
        monthly_rf = (1 + self.risk_free_rate) ** (1 / 12) - 1

        # Sharpe ratio: the average monthly return ABOVE the risk-free rate, divided
        # by the volatility, scaled to a year. (It needs at least 2 months to exist.)
        if n_months < 2 or std == 0:
            sharpe = float("nan")
        else:
            sharpe = float((returns.mean() - monthly_rf) / std * sqrt12)

        return {
            "label": label,
            "start": returns.index[0].date(),
            "end": returns.index[-1].date(),
            "months": n_months,
            "final_value_of_100": float(100 * equity[-1]),
            "total_return_pct": float((equity[-1] - 1) * 100),
            "cagr_pct": float((equity[-1] ** (1 / years) - 1) * 100),
            "ann_vol_pct": float(std * sqrt12 * 100),
            "sharpe": sharpe,                 # uses the risk-free rate chosen in config.py
            "max_drawdown_pct": float(drawdown.min() * 100),
            "hit_rate_pct": float((returns > 0).mean() * 100),
        }

    def comparison_table(self, results: dict) -> pd.DataFrame:
        """
        Side-by-side table for several backtests.
        results is a dict like {"Top 3 of 9": BacktestResult, "SPY": BacktestResult, ...}.
        """
        rf_label = f"{self.risk_free_rate * 100:g}%"      # e.g. "4%"
        columns = {}
        for name, result in results.items():
            s = self.summarise(result.net, name)
            column = {
                "$100 became": s["final_value_of_100"],
                "CAGR (%)": s["cagr_pct"],
                "Volatility (%)": s["ann_vol_pct"],
                f"Sharpe (risk-free {rf_label})": s["sharpe"],
            }
            column["Max drawdown (%)"] = s["max_drawdown_pct"]
            column["Months with a gain (%)"] = s["hit_rate_pct"]
            column["Avg monthly turnover (%)"] = float(result.turnover.mean() * 100)
            columns[name] = column
        return pd.DataFrame(columns)

    def annual_returns(self, results: dict) -> pd.DataFrame:
        """Return in each calendar year, in percent, one column per backtest."""
        table = {}
        for name, result in results.items():
            net = result.net
            # Group the monthly returns by calendar year and compound each group.
            yearly = (1 + net).groupby(net.index.year).prod() - 1
            table[name] = yearly * 100
        return pd.DataFrame(table)
