"""
Tests for the sector momentum project.   Run them with:   python3 -m pytest -v

A test is a small piece of code that checks the project against something we can
verify independently (a number worked out by hand, or a second, simpler
implementation of the same maths). If someone later breaks the logic, a test
fails and tells us immediately.

These tests are separate from the strategy program: they import it, but the
program never imports them. They use made-up prices (fake_prices.py), so they
need no internet connection.
"""

import numpy as np
import pandas as pd
import pytest

from fake_prices import make_fake_prices
from sector_momentum.backtester import Backtester
from sector_momentum.config import ALL_TICKERS, SECTORS
from sector_momentum.data_loader import YahooLoader
from sector_momentum.metrics import PerformanceMetrics
from sector_momentum.plotter import ResultPlotter
from sector_momentum.price_history import PriceHistory
from sector_momentum.strategy import BuyAndHoldStrategy, SectorMomentumStrategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def small_history(**columns):
    """A PriceHistory with one price per month-end, e.g. small_history(A=[100, 110, 121])."""
    n = len(next(iter(columns.values())))
    index = pd.date_range("2020-01-31", periods=n, freq="ME")
    return PriceHistory(pd.DataFrame(columns, index=index))


@pytest.fixture(scope="module")
def fake_history():
    return PriceHistory(make_fake_prices())


def plain_loop_backtest(monthly, tickers, T, n, cost_bps, start):
    """
    A deliberately simple, month-by-month version of the backtest written with
    plain loops (it mirrors the article's R code). We use it to check the
    vectorised Backtester gives identical numbers.
    """
    P = monthly[tickers].to_numpy()
    N, K = P.shape
    r = np.full((N, K), np.nan)
    r[1:] = P[1:] / P[:-1] - 1
    dates = monthly.index
    first_hold = int(np.argmax(dates >= pd.Timestamp(start)))
    first_signal = first_hold - 1

    rows, w_prev = {}, np.zeros(K)
    for m in range(first_signal, N - 1):
        rcum = P[m] / P[m - T] - 1                       # Eq. (361)
        top = np.argsort(-rcum, kind="stable")[:n]       # best n (ties: first column wins)
        w = np.zeros(K)
        w[top] = 1.0 / n
        gross = float(np.sum(w * r[m + 1]))              # earned over the NEXT month
        if m == first_signal:
            turnover = 1.0
        else:
            drifted = w_prev * (1 + r[m])
            drifted = drifted / drifted.sum()
            turnover = float(np.sum(np.abs(w - drifted)))
        rows[dates[m + 1]] = (gross, gross - turnover * cost_bps / 1e4, turnover)
        w_prev = w
    return pd.DataFrame(rows, index=["gross", "net", "turnover"]).T


# ---------------------------------------------------------------------------
# Strategy maths
# ---------------------------------------------------------------------------
def test_momentum_matches_hand_calculation():
    history = small_history(A=[100, 110, 121, 100], B=[100, 100, 110, 120])
    strategy = SectorMomentumStrategy(lookback_months=2, top_n=1, tickers=["A", "B"])
    momentum = strategy.momentum(history)
    # month index 2: A = 121/100 - 1 = 0.21,  B = 110/100 - 1 = 0.10
    assert momentum["A"].iloc[2] == pytest.approx(0.21)
    assert momentum["B"].iloc[2] == pytest.approx(0.10)
    assert momentum.iloc[:2].isna().all().all()          # not enough history for the first 2 months


def test_selection_and_equal_weights():
    history = small_history(A=[100, 110, 121], B=[100, 100, 110], C=[100, 90, 80])
    strategy = SectorMomentumStrategy(lookback_months=1, top_n=2, tickers=["A", "B", "C"])
    weights = strategy.target_weights(history)
    last = weights.iloc[-1]
    assert last["A"] == pytest.approx(0.5) and last["B"] == pytest.approx(0.5) and last["C"] == 0.0
    assert weights.iloc[0].isna().all()                  # no signal in the first month
    assert weights.dropna(how="all").sum(axis=1).tolist() == pytest.approx([1.0, 1.0])


def test_equal_weight_strategy_holds_everything(fake_history):
    weights = SectorMomentumStrategy(6, 9).target_weights(fake_history).dropna(how="all")
    assert np.allclose(weights.to_numpy(), 1 / 9)


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        SectorMomentumStrategy(lookback_months=0, top_n=3)
    with pytest.raises(ValueError):
        SectorMomentumStrategy(lookback_months=6, top_n=10)


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------
def test_turnover_and_cost_hand_calculation():
    # A rises 10% in March; B is flat. We hold 50/50 from March.
    history = small_history(A=[100, 110, 121, 121, 121], B=[100, 100, 100, 100, 100])
    strategy = SectorMomentumStrategy(lookback_months=1, top_n=2, tickers=["A", "B"])
    result = Backtester(cost_bps=10, start="2020-03-31").run(history, strategy)

    assert result.turnover.iloc[0] == 1.0                           # first month: buy everything
    # By the end of March the weights drifted to A = .55/1.05, B = .50/1.05.
    drift_turnover = abs(0.5 - 0.55 / 1.05) + abs(0.5 - 0.5 / 1.05)
    assert result.turnover.iloc[1] == pytest.approx(drift_turnover)
    assert result.gross.iloc[0] == pytest.approx(0.05)              # 0.5*10% + 0.5*0%
    assert result.net.iloc[0] == pytest.approx(0.05 - 1.0 * 0.001)  # minus 10 bps on turnover 1.0
    assert result.net.iloc[1] == pytest.approx(0.0 - drift_turnover * 0.001)


@pytest.mark.parametrize("lookback,top_n", [(3, 1), (6, 3), (12, 3), (12, 9)])
def test_backtester_matches_plain_loop(fake_history, lookback, top_n):
    result = Backtester(10, "2000-01-31").run(fake_history, SectorMomentumStrategy(lookback, top_n))
    expected = plain_loop_backtest(fake_history.monthly, SECTORS, lookback, top_n, 10, "2000-01-31")
    assert len(result.net) == len(expected) == 322
    for column, series in [("gross", result.gross), ("net", result.net), ("turnover", result.turnover)]:
        assert np.allclose(series.to_numpy(), expected[column].to_numpy(), atol=1e-12)


def test_weights_held_in_a_month_were_decided_the_month_before(fake_history):
    """The delay: the weights we HOLD in month m must be the ones chosen at the end of month m-1."""
    result = Backtester().run(fake_history, SectorMomentumStrategy(6, 3))
    for month in result.months:
        previous_month_end = month - pd.offsets.MonthEnd(1)
        pd.testing.assert_series_equal(result.held_weights.loc[month],
                                       result.signal_weights.loc[previous_month_end],
                                       check_names=False)


def test_future_prices_do_not_change_the_past(fake_history):
    """Changing prices AFTER a date must not change anything decided or earned up to it."""
    cutoff = pd.Timestamp("2010-06-30")
    strategy = SectorMomentumStrategy(12, 3)
    original = Backtester().run(fake_history, strategy)

    changed = fake_history.daily.copy()
    shock = pd.Series(np.linspace(0.5, 2.0, changed.shape[1]), index=changed.columns)
    after = changed.index > cutoff
    changed.loc[after] = changed.loc[after].mul(shock, axis=1)
    altered = Backtester().run(PriceHistory(changed), strategy)

    pd.testing.assert_series_equal(original.net.loc[:cutoff], altered.net.loc[:cutoff])
    pd.testing.assert_frame_equal(original.signal_weights.loc[:cutoff], altered.signal_weights.loc[:cutoff])
    assert not original.net.loc["2010-07-31":].equals(altered.net.loc["2010-07-31":])   # sanity check


def test_buy_and_hold_with_no_cost_equals_asset_return(fake_history):
    result = Backtester(cost_bps=0, start="2000-01-31").run(fake_history, BuyAndHoldStrategy("SPY"))
    spy = fake_history.monthly_returns(["SPY"])["SPY"].loc[result.months]
    assert np.allclose(result.net.to_numpy(), spy.to_numpy())


def test_buy_and_hold_only_pays_for_the_first_purchase(fake_history):
    """SPY is charged like everything else: 10 bps on the first purchase, then nothing."""
    result = Backtester(cost_bps=10, start="2000-01-31").run(fake_history, BuyAndHoldStrategy("SPY"))
    spy = fake_history.monthly_returns(["SPY"])["SPY"].loc[result.months]
    assert result.net.iloc[0] == pytest.approx(spy.iloc[0] - 0.001)
    assert np.allclose(result.net.iloc[1:].to_numpy(), spy.iloc[1:].to_numpy())
    assert result.turnover.iloc[0] == 1.0 and np.allclose(result.turnover.iloc[1:], 0.0)


def test_start_with_too_little_history_raises(fake_history):
    with pytest.raises(ValueError):
        Backtester(start="1999-03-31").run(fake_history, SectorMomentumStrategy(12, 3))


# ---------------------------------------------------------------------------
# Rankings used by the rankings chart
# ---------------------------------------------------------------------------
def test_ranks_line_up_with_the_holdings(fake_history):
    """In every month, the ETFs ranked 1..N in the rankings chart are exactly the ETFs held."""
    strategy = SectorMomentumStrategy(6, 3)
    result = Backtester().run(fake_history, strategy)
    ranks = strategy.ranks_used_for_holdings(fake_history, result.months)

    assert ranks.index.equals(result.months)
    assert not ranks.isna().any().any()                           # every month has a full ranking
    held = result.held_weights > 0
    assert ((ranks <= 3) == held).all().all()
    assert ranks.apply(lambda row: sorted(row), axis=1).iloc[0] == list(range(1, 10))   # ranks 1..9, no ties


def test_ranks_are_the_ones_measured_at_the_previous_month_end(fake_history):
    strategy = SectorMomentumStrategy(6, 3)
    months = pd.DatetimeIndex(["2008-12-31", "2009-01-31"])
    used = strategy.ranks_used_for_holdings(fake_history, months)
    measured = strategy.ranks(strategy.momentum(fake_history))
    pd.testing.assert_series_equal(used.loc["2009-01-31"], measured.loc["2008-12-31"], check_names=False)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def test_metrics_known_values():
    index = pd.date_range("2020-01-31", periods=3, freq="ME")
    returns = pd.Series([0.10, -0.50, 0.20], index=index)
    s = PerformanceMetrics(risk_free_rate=0.0).summarise(returns)
    assert s["final_value_of_100"] == pytest.approx(100 * 1.1 * 0.5 * 1.2)
    assert s["max_drawdown_pct"] == pytest.approx(-50.0)          # 0.55 vs a peak of 1.10
    assert s["hit_rate_pct"] == pytest.approx(200 / 3)
    expected_sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(12)
    assert s["sharpe"] == pytest.approx(expected_sharpe)


def test_first_month_loss_counts_as_drawdown():
    index = pd.date_range("2020-01-31", periods=2, freq="ME")
    s = PerformanceMetrics(0.0).summarise(pd.Series([-0.20, 0.05], index=index))
    assert s["max_drawdown_pct"] == pytest.approx(-20.0)


def test_risk_free_rate_lowers_sharpe():
    index = pd.date_range("2020-01-31", periods=24, freq="ME")
    returns = pd.Series(np.tile([0.03, -0.01], 12), index=index)
    with_rf = PerformanceMetrics(0.04).summarise(returns)["sharpe"]
    without_rf = PerformanceMetrics(0.0).summarise(returns)["sharpe"]
    assert with_rf < without_rf
    monthly_rf = 1.04 ** (1 / 12) - 1
    assert with_rf == pytest.approx((returns.mean() - monthly_rf) / returns.std(ddof=1) * np.sqrt(12))


def test_comparison_table_has_a_single_sharpe_row(fake_history):
    backtester = Backtester()
    results = {"Top 3": backtester.run(fake_history, SectorMomentumStrategy(6, 3)),
               "SPY": backtester.run(fake_history, BuyAndHoldStrategy("SPY", name="SPY"))}
    table = PerformanceMetrics(0.04).comparison_table(results)
    sharpe_rows = [row for row in table.index if "Sharpe" in row]
    assert sharpe_rows == ["Sharpe (risk-free 4%)"]


# ---------------------------------------------------------------------------
# Data loading (the Yahoo download is replaced by fake prices) and charts
# ---------------------------------------------------------------------------
def test_loader_downloads_every_time_and_saves_a_copy(tmp_path, monkeypatch):
    path = tmp_path / "saved" / "prices.csv"
    downloads = []

    def fake_download(self):
        downloads.append(1)
        return make_fake_prices("1998-12-01", "2000-06-30")

    monkeypatch.setattr(YahooLoader, "_download", fake_download)
    loader = YahooLoader(ALL_TICKERS, "1998-12-01", "2000-06-30", str(path))

    first = loader.load()
    assert path.exists()                                          # a copy was saved for inspection
    assert first.tickers == ALL_TICKERS
    path.write_text("this file is ignored, never read back")      # the program never reads the file
    second = loader.load()
    assert len(downloads) == 2                                    # it downloaded again each time
    assert len(second.daily) == len(first.daily)
    assert pd.read_csv(path, index_col=0).shape[1] == len(ALL_TICKERS)   # and overwrote the file


def test_loader_complains_about_missing_ticker(tmp_path, monkeypatch):
    monkeypatch.setattr(YahooLoader, "_download",
                        lambda self: make_fake_prices("1998-12-01", "2000-06-30", tickers=["XLB", "SPY"]))
    loader = YahooLoader(ALL_TICKERS, "1998-12-01", "2000-06-30", str(tmp_path / "prices.csv"))
    with pytest.raises(ValueError):
        loader.load()


def test_all_charts_can_be_drawn(fake_history):
    backtester = Backtester()
    strategy = SectorMomentumStrategy(6, 3)
    result = backtester.run(fake_history, strategy)
    results = {"Top 3": result, "SPY": backtester.run(fake_history, BuyAndHoldStrategy("SPY", name="SPY"))}
    plotter = ResultPlotter()
    figures = [
        plotter.equity_curves(results),
        plotter.drawdowns(results),
        plotter.holdings_heatmap(result),
        plotter.ranking_heatmap(strategy.ranks_used_for_holdings(fake_history, result.months), 3),
    ]
    assert all(fig is not None for fig in figures)
