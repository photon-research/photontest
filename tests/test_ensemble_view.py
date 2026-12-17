"""B26 S7: an Ensemble block seen as one (its auto StatsGroup) and as its copies, from one run's P&L attribution.

Contributions are daily P&L divided by the prior day's book equity (the B18 book report basis). The axis grid is
a description of in-book contributions from the same run: a cell holds the copies with those axis values, their
contributions added. Nothing is picked: no plateau score and no best cell.
"""
from __future__ import annotations

from functools import reduce
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest.realtest_execution import run_rts
from photontest.research.book_report import _contributions, build_book_report, write_book_report_html
from photontest.research.ensemble_view import ensemble_view
from photontest.research.script_robustness import _sharpe
from photontest.rts_import import RTSEnsemble, parse_rts_file
from tests.test_book_report import BOOK, _bars as _plain_bars, _layout

SYMBOLS = ["AAA", "BBB", "CCC", "SPY"]

SCRIPT = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
    ImportMode: Full

Settings:
    AccountSize: 100000
    StartDate: Earliest
    EndDate: Latest

Parameters:
    N: 2, 3, 4
    Cut: 20, 30, 40

Data:
    RsiN: RSI(C, N)

Template: Base
    EntryTime: ThisClose
    ExitTime: ThisClose
    QtyType: Percent
    Commission: 0

Strategy: dip
    Using: Base
    Ensemble: N, Cut
    Side: Long
    EntrySetup: Symbol <> $SPY and BarNum > 60 and RsiN < Cut
    ExitRule: RsiN > 60
    MaxPositions: 2
    Quantity: 36

Strategy: trend
    Using: Base
    Side: Long
    EntrySetup: Symbol = $AAA and BarNum > 60 and C > MA(C, 50)
    ExitRule: C < MA(C, 50)
    Quantity: 15

StatsGroup: Dips
    Using: dip

StatsGroup: Trends
    Using: trend
"""
COPIES = [f"dip__N{n}_Cut{cut}" for n in (2, 3, 4) for cut in (20, 30, 40)]


def _write_bars(folder):
    # From 2018 into 2025, so the full, 2018+ and 2025+ periods and the 4-year half-life Sharpe all exist;
    # the first 60 bars are warm-up for MA(C, 50) and RSI.
    dates = pd.bdate_range("2018-01-02", periods=1950)
    rng = np.random.default_rng(5)
    rows = []
    for k, symbol in enumerate(SYMBOLS):
        close = 50 * (k + 1) * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(dates))))
        opens = close * (1 + rng.normal(0, 0.004, len(dates)))
        rows += [(d.strftime("%m/%d/%Y"), symbol, o, max(o, c) * 1.006, min(o, c) * 0.994, c, 1_000_000)
                 for d, o, c in zip(dates, opens, close)]
    pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(
        folder / "bars.csv", index=False)


@pytest.fixture(scope="module")
def book(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ensemble_view")
    _write_bars(folder)
    path = folder / "book.rts"
    path.write_text(SCRIPT)
    result = run_rts(path, include_pnl_attribution=True)
    return path, result


# -- one run: the whole and its copies --------------------------------------------------------------------------


def test_every_copy_trades(book):
    _, result = book
    traded = {row["strategy_name"] for row in result.results if row.get("trades")}
    assert set(COPIES) <= traded


def test_whole_equals_group_attribution(book):
    path, result = book
    view = ensemble_view(result, parse_rts_file(path))
    assert list(view) == ["dip"]
    dip = view["dip"]
    attribution = result.pnl_attribution
    group = _contributions(attribution, "by_stats_group")["dip"]
    pd.testing.assert_series_equal(dip["contributions"]["dip"], group, check_names=False)
    pnl = pd.Series(attribution["by_stats_group"]["dip"], index=pd.to_datetime(attribution["dates"]))
    pnl = pnl.groupby(pnl.index.normalize()).sum()
    pd.testing.assert_series_equal(dip["pnl"]["dip"], pnl, check_names=False)
    assert dip["whole"]["name"] == "dip"
    assert dip["whole"]["metrics"]["pnl"] == pytest.approx(float(pnl.sum()), rel=1e-12)
    assert dip["whole"]["metrics"]["sharpe_full"] == pytest.approx(_sharpe(group.to_numpy(), 252), rel=1e-12)
    assert dip["whole"]["metrics"]["hl_sharpe"] is not None


def test_copies_sum_to_whole(book):
    path, result = book
    dip = ensemble_view(result, parse_rts_file(path))["dip"]
    assert [copy["name"] for copy in dip["copies"]] == COPIES
    assert dip["copies"][0]["axes"] == {"N": "2", "Cut": "20"}
    pnl = dip["pnl"]
    # Daily P&L: the copies, added in book order, are the auto group's P&L to the last bit.
    added = reduce(lambda a, b: a + b, (pnl[name] for name in COPIES), pd.Series(0.0, index=pnl.index))
    assert (added.to_numpy() == pnl["dip"].to_numpy()).all()
    # Contribution returns divide each by the same prior equity, so they add up to rounding.
    contrib = dip["contributions"]
    np.testing.assert_allclose(contrib[COPIES].sum(axis=1), contrib["dip"], rtol=0, atol=1e-15)
    total = sum(copy["metrics"]["pnl"] for copy in dip["copies"])
    assert total == pytest.approx(dip["whole"]["metrics"]["pnl"], rel=1e-9)
    assert all(copy["metrics"]["pnl"] != 0.0 for copy in dip["copies"])


def test_plain_script_has_no_view(tmp_path):
    (tmp_path / "plain.rts").write_text(SCRIPT.replace("    Ensemble: N, Cut\n", "").replace("N: 2, 3, 4", "N: 2")
                                        .replace("Cut: 20, 30, 40", "Cut: 30"))
    assert ensemble_view(SimpleNamespace(pnl_attribution={}), parse_rts_file(tmp_path / "plain.rts")) == {}


# -- the axis grid, on a hand-made attribution -------------------------------------------------------------------


def _hand(axes, seed=1):
    labels = [label for label, _ in axes]
    combos = pd.MultiIndex.from_product([values for _, values in axes]).tolist()
    copies = tuple(("blk__" + "_".join(map(str, combo)), tuple(zip(labels, map(str, combo)))) for combo in combos)
    ensemble = RTSEnsemble(block="blk", axes=tuple((label, tuple(map(str, values))) for label, values in axes),
                           copies=copies, data=())
    dates = pd.bdate_range("2019-01-01", periods=1700)
    rng = np.random.default_rng(seed)
    by_strategy = {name: rng.normal(5.0 * (i + 1), 300.0, len(dates)).tolist() for i, (name, _) in enumerate(copies)}
    whole = reduce(lambda a, b: a + b, (np.asarray(v) for v in by_strategy.values()), np.zeros(len(dates)))
    attribution = {"dates": [str(d) for d in dates], "contribution_prior_equity": [1_000_000.0] * len(dates),
                   "portfolio_pnl": whole.tolist(), "by_strategy": by_strategy,
                   "by_stats_group": {"blk": whole.tolist()}}
    return SimpleNamespace(pnl_attribution=attribution), SimpleNamespace(ensembles=(ensemble,))


def test_grid_shape_and_values():
    result, script = _hand([("N", [2, 3, 4]), ("Cut", [10, 15, 20])])
    view = ensemble_view(result, script)["blk"]
    assert list(view["grids"]) == [("N", "Cut")]
    grid = view["grids"][("N", "Cut")]
    assert grid["axes"] == {"N": ["2", "3", "4"], "Cut": ["10", "15", "20"]}
    by_name = {copy["name"]: copy["metrics"] for copy in view["copies"]}
    for i, n in enumerate((2, 3, 4)):
        for j, cut in enumerate((10, 15, 20)):
            metrics = by_name[f"blk__{n}_{cut}"]
            assert grid["sharpe_full"][i][j] == metrics["sharpe_full"]
            assert grid["annual_full"][i][j] == metrics["annual_full"]
            assert grid["copies"][i][j] == 1


def test_third_axis_cells_add_copies_and_nothing_is_picked():
    result, script = _hand([("A", [1, 2]), ("B", [5, 6]), ("C", [7, 8, 9])])
    view = ensemble_view(result, script)["blk"]
    assert list(view["grids"]) == [("A", "B"), ("A", "C"), ("B", "C")]
    grid = view["grids"][("A", "C")]
    contrib = view["contributions"]
    # The (A=2, C=8) cell holds both B copies, their daily contributions added: not the larger of the two.
    cell = contrib["blk__2_5_8"] + contrib["blk__2_6_8"]
    assert grid["copies"][1][1] == 2
    assert grid["sharpe_full"][1][1] == pytest.approx(_sharpe(cell.to_numpy(), 252), rel=1e-12)
    assert grid["annual_full"][1][1] == pytest.approx(cell.mean() * 252, rel=1e-12)
    keys = {key.casefold() for grid in view["grids"].values() for key in grid}
    assert not any("best" in key or "plateau" in key or "fragile" in key for key in keys)


def test_one_axis_grid_is_a_line():
    result, script = _hand([("Cut", [10, 15, 20])])
    grid = ensemble_view(result, script)["blk"]["grids"][("Cut",)]
    assert grid["axes"] == {"Cut": ["10", "15", "20"]}
    assert len(grid["sharpe_full"]) == 3 and grid["copies"] == [1, 1, 1]


# -- the book report -----------------------------------------------------------------------------------------------


def test_book_report_has_ensemble_section(book, tmp_path, monkeypatch):
    from photontest.research import book_report

    path, _ = book
    seen = {}
    original = book_report.capacity_table

    def capture(trades, data, dates, units, **kwargs):
        seen.update(units)
        return original(trades, data, dates, units, **kwargs)

    monkeypatch.setattr(book_report, "capacity_table", capture)
    report = build_book_report(path, benchmark="SPY", workers=1)
    assert report["units"] == {"Dips": ["dip"], "Trends": ["trend"]}
    # Capacity reads fills by strategy name, so a block unit lists its copies.
    assert seen["Dips"] == COPIES and seen["Book"] == [*COPIES, "trend"]
    assert list(report["ensembles"]) == ["dip"]
    out = write_book_report_html(report, tmp_path / "report.html", _layout())
    page = out.read_text()
    assert "<h2>Ensembles</h2>" in page and "in-book contribution" in page
    assert all(name in page for name in COPIES)
    assert '"type": "heatmap"' in page
    lowered = page.lower()
    assert "plateau" not in lowered and "best cell" not in lowered and "best_cell" not in lowered


def test_strategy_units_include_ensemble_blocks(book):
    path, _ = book
    report = build_book_report(path, benchmark="SPY", workers=1, units="strategies")
    assert report["units"] == {"dip": ["dip"], "trend": ["trend"]}
    contrib = report["contributions"]
    assert list(contrib.columns) == ["Book", "dip", "trend"]
    assert contrib["dip"].abs().sum() > 0
    assert "dip" in set(report["beta"]["unit"])


def test_no_ensemble_no_section(tmp_path):
    _plain_bars().to_csv(tmp_path / "bars.csv", index=False)
    path = tmp_path / "book.rts"
    path.write_text(BOOK)
    report = build_book_report(path, data=str(tmp_path / "bars.csv"), benchmark="SPY", workers=1)
    assert "ensembles" not in report
    page = write_book_report_html(report, tmp_path / "report.html", _layout()).read_text()
    assert "Ensembles" not in page
