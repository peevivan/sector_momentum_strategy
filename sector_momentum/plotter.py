"""
plotter.py
----------
ResultPlotter draws every chart of the project. Each method RETURNS a matplotlib
"Figure" instead of showing it, so main.py decides what to do with each one
(here: save it as a PNG and show it in a window).

Libraries:
    matplotlib   the basic plotting library (figures, axes, lines)
    seaborn      built on top of matplotlib; nicer default styling and
                 ready-made heatmaps
"""

import matplotlib.pyplot as plt
import seaborn as sns


class ResultPlotter:
    def __init__(self):
        sns.set_theme(style="whitegrid")     # light grid background for all charts

    # ------------------------------------------------------------------
    # Growth of 100 and drawdowns (several strategies on one chart)
    # ------------------------------------------------------------------
    def equity_curves(self, results: dict, log_scale: bool = True):
        """What 100 would have grown to. results = {"name": BacktestResult, ...}."""
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, result in results.items():
            style = "--" if "SPY" in name else "-"        # benchmark drawn dashed
            ax.plot(result.equity_curve(), label=name, linestyle=style, linewidth=2)
        if log_scale:
            # On a log scale equal vertical distances mean equal PERCENTAGE gains.
            ax.set_yscale("log")
        ax.set_title("Growth of 100 (after costs)")
        ax.set_ylabel("Portfolio value")
        ax.legend(frameon=False)
        fig.tight_layout()
        return fig

    def drawdowns(self, results: dict):
        """How far each portfolio sits below its previous peak, in percent."""
        fig, ax = plt.subplots(figsize=(10, 4))
        for name, result in results.items():
            style = "--" if "SPY" in name else "-"
            ax.plot(result.drawdown() * 100, label=name, linestyle=style, linewidth=1.8)
        ax.set_title("Drawdown from previous peak")
        ax.set_ylabel("%")
        ax.legend(frameon=False)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Changing holdings: which ETFs were held in each month
    # ------------------------------------------------------------------
    def holdings_heatmap(self, result):
        """
        A heatmap with one column per month and one row per ETF. A dark cell
        means the ETF was held that month. Rotation shows up as blocks of colour
        appearing and disappearing over time.
        """
        data = result.held_weights.T              # .T flips rows and columns
        fig, ax = plt.subplots(figsize=(12, 4.5))
        sns.heatmap(data, cmap="Blues", vmin=0, vmax=1, cbar_kws={"label": "Portfolio weight"},
                    xticklabels=False, ax=ax)
        self._label_years(ax, list(data.columns))
        ax.set_title(f"Holdings over time: {result.strategy_name}")
        ax.set_xlabel("")
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Sector rankings: how each ETF ranked in each month
    # ------------------------------------------------------------------
    def ranking_heatmap(self, ranks, top_n: int, title: str = "Sector rankings over time"):
        """
        The same layout as the holdings heatmap (months across, ETFs down), but each
        cell shows the ETF's RANK that month: rank 1 (best momentum) is the darkest
        and the worst rank is the lightest. `ranks` should come from
        SectorMomentumStrategy.ranks_used_for_holdings, so the columns line up with
        the holdings heatmap: the darkest top_n cells of a column are the ETFs held.
        """
        data = ranks.T
        n_etfs = data.shape[0]
        fig, ax = plt.subplots(figsize=(12, 4.5))
        # "Blues_r" is the Blues colour map reversed, so that rank 1 gets the darkest blue.
        sns.heatmap(data, cmap="Blues_r", vmin=1, vmax=n_etfs,
                    cbar_kws={"label": f"Rank (1 = best, ranks 1 to {top_n} are held)"},
                    xticklabels=False, ax=ax)
        self._label_years(ax, list(data.columns))
        ax.set_title(title)
        ax.set_xlabel("")
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Sensitivity heatmap (one cell per combination of T and N)
    # ------------------------------------------------------------------
    def sensitivity_heatmap(self, table, title: str = "Sharpe ratio by setting"):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(table.astype(float), annot=True, fmt=".2f", cmap="Blues", ax=ax)
        ax.set_title(title)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Helper shared by the two time-based heatmaps
    # ------------------------------------------------------------------
    def _label_years(self, ax, dates):
        """Label the x-axis with a year every second January instead of 300+ dates."""
        positions = [i for i, d in enumerate(dates) if d.month == 1 and d.year % 2 == 0]
        ax.set_xticks([p + 0.5 for p in positions])    # +0.5 centres the tick on its cell
        ax.set_xticklabels([dates[p].year for p in positions], rotation=0)
