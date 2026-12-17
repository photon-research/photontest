"""A3d: the account (PORTFOLIO) row also for a one-strategy book.

``return_portfolio=True`` makes ``run_backtest`` return the full row list (the strategy row, then PORTFOLIO) also
for one strategy, on the Python and the Rust core.
``run_rts`` passes it through only when the caller sets it in ``engine_options``: then a one-strategy Test result
carries the PORTFOLIO row too. Without the option everything is unchanged (a dict for one strategy from
``run_backtest``, one row from ``run_rts``), and the stats table keeps RealTest's rows either way.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.engine.run import run_backtest
from photontest import AdvancedStrategy

CORES = {"python": {"core": "python", "bar_core": "off"}, "rust": {"core": "rust"}}
ASK = {"return_portfolio": True}


def _bars(folder: Path) -> Path:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=60)
    rows = []
    for symbol, base in (("AAA", 50.0), ("BBB", 80.0)):
        close = base * np.exp(np.cumsum(rng.normal(0.0, 0.02, len(dates))))
        for day, price in zip(dates, close):
            rows.append((day.strftime("%Y-%m-%d"), symbol, price * 0.995, price * 1.01, price * 0.99, price, 100000))
    path = folder / "bars.csv"
    pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(path, index=False)
    return path


def _strategy(name: str, setup: str = "C > MA(C, 5)", sleeve: bool = False) -> str:
    # A sleeve holds half the account; the other half stays as unallocated cash.
    return f"""Strategy: {name}
    Side: Long
{"    StartPercent: 50" + chr(10) if sleeve else ""}    QtyType: Percent
    Quantity: 50
    EntrySetup: {setup}
    ExitRule: C < MA(C, 5)
    MaxPositions: 2

"""


def _script(tmp_path: Path, body: str, name: str = "book") -> Path:
    csv = _bars(tmp_path)
    path = tmp_path / f"{name}.rts"
    path.write_text(f"""Import:
    DataSource: CSV
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    CSVFile: {csv}
    BarSize: Daily

Settings:
    StartDate: 2024-01-02
    EndDate: 2024-12-31
    BarSize: Daily
    AccountSize: 100000

{body}""")
    return path


def _names(results):
    return [str(row.get("strategy_name")) for row in results]


@pytest.mark.parametrize("core", ["python", "rust"])
def test_rts_one_strategy_has_portfolio_row(tmp_path, core):
    if core == "rust":
        pytest.importorskip("photon_rust_core")
    from photontest.realtest_execution import run_rts
    result = run_rts(_script(tmp_path, _strategy("S1")), engine_options={**CORES[core], **ASK})
    assert result.core_path == core and not result.core_fallback, result.core_fallback
    assert _names(result.results) == ["S1", "PORTFOLIO"]
    # An explicit Python core runs without the dispatcher, which marks only a Rust request.
    assert all(row.get("core_path", "python") == core for row in result.results)
    strategy, portfolio = result.results
    assert strategy["trades"], "the probe must trade"
    assert portfolio["equity_curve"] == list(strategy["portfolio_equity_curve"])
    assert portfolio["trades"] == [{**trade, "strategy": "S1"} for trade in strategy["trades"]]


def test_rts_one_sleeve_has_account_row(tmp_path):
    """A sleeve with unallocated cash: the PORTFOLIO row is the account curve, not the sleeve's own curve. One
    strategy has no UNALLOCATED_CASH row. (The Rust core refuses StartPercent sleeves today and runs them on the
    Python engine.)"""
    from photontest.realtest_execution import run_rts
    result = run_rts(_script(tmp_path, _strategy("S1", sleeve=True)), engine_options={**CORES["python"], **ASK})
    assert _names(result.results) == ["S1", "PORTFOLIO"]
    strategy, portfolio = result.results
    assert portfolio["equity_curve"] == list(strategy["portfolio_equity_curve"])
    assert list(strategy["equity_curve"]) != portfolio["equity_curve"]


@pytest.mark.parametrize("core", ["python", "rust"])
def test_rts_one_strategy_default_unchanged(tmp_path, core):
    """Without the option a one-strategy Test returns only the strategy row, as before A3d."""
    if core == "rust":
        pytest.importorskip("photon_rust_core")
    from photontest.realtest_execution import run_rts
    result = run_rts(_script(tmp_path, _strategy("S1")), engine_options=CORES[core])
    assert result.core_path == core
    assert _names(result.results) == ["S1"]


def test_rts_multi_strategy_unchanged(tmp_path):
    from photontest.realtest_execution import run_rts
    body = _strategy("S1") + _strategy("S2", setup="C < MA(C, 5)")
    result = run_rts(_script(tmp_path, body), engine_options=CORES["python"])
    assert _names(result.results) == ["S1", "S2", "PORTFOLIO"]


def _engine_strategy(allocation=0.5):
    return AdvancedStrategy(name="S1", side="long", qty_type="percent", quantity=0.5, max_positions=2,
                            allocation=allocation, entry_setup="C > MA(C, 5)", exit_rule="C < MA(C, 5)")


def _frame(tmp_path):
    bars = pd.read_csv(_bars(tmp_path), parse_dates=["Date"])
    bars = bars.rename(columns={"Date": "date", "Symbol": "symbol", "Open": "O", "High": "H", "Low": "L",
                                "Close": "C", "Volume": "V"})
    return bars.set_index(["date", "symbol"]).sort_index()


@pytest.mark.parametrize("core", ["python", "rust"])
def test_run_backtest_shape_unchanged(tmp_path, core):
    if core == "rust":
        pytest.importorskip("photon_rust_core")
    frame = _frame(tmp_path)
    plain = run_backtest(_engine_strategy(), frame, 100000.0, dict(CORES[core]))
    assert isinstance(plain, dict) and plain["strategy_name"] == "S1"
    listed = run_backtest([_engine_strategy()], frame, 100000.0, dict(CORES[core]))
    assert isinstance(listed, dict)
    rows = run_backtest(_engine_strategy(), frame, 100000.0, {**CORES[core], "return_portfolio": True})
    assert isinstance(rows, list) and _names(rows) == ["S1", "PORTFOLIO"]
    assert rows[-1].get("core_path", "python") == core
    assert rows[-1]["equity_curve"] == list(rows[0]["portfolio_equity_curve"]) != list(rows[0]["equity_curve"])
    # The strategy row is the one the plain call returns.
    assert rows[0]["equity_curve"] == plain["equity_curve"] and rows[0]["trades"] == plain["trades"]


@pytest.mark.parametrize("allocation", [1.0, 0.5])
def test_rust_portfolio_output_equals_python(tmp_path, allocation):
    """Strict: the full row list (with PORTFOLIO) on Rust equals the Python loop's, for the whole account and for a
    half-account sleeve."""
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results
    frame = _frame(tmp_path)
    options = {"return_portfolio": True, "include_pnl_attribution": True}
    reference = run_backtest(_engine_strategy(allocation), frame, 100000.0, {**CORES["python"], **options})
    candidate = run_backtest(_engine_strategy(allocation), frame, 100000.0, {**CORES["rust"], **options})
    assert all(row["core_path"] == "rust" and not row.get("core_fallback") for row in candidate)
    assert _names(candidate) == _names(reference)
    comparison = compare_results(reference, candidate, kind="case")
    assert comparison.passed, comparison.text()
    for left, right in zip(reference, candidate):
        assert np.allclose(left["equity_curve"], right["equity_curve"], rtol=1e-9, atol=1e-9), left["strategy_name"]
        assert left.get("engine_warnings") == right.get("engine_warnings")


@pytest.mark.parametrize("sleeve", [False, True])
def test_rts_stats_no_combined_for_one(tmp_path, sleeve):
    """The report tables are unchanged by the requested PORTFOLIO row: one strategy has no Combined scope, and an explicit
    ``Combined`` StatsGroup of that one strategy reports what it reported before (the strategy's own statistics)."""
    from photontest.realtest_execution import run_rts
    body = _strategy("S1", sleeve=sleeve)
    alone = run_rts(_script(tmp_path, body, name="alone"), engine_options={**CORES["python"], **ASK})
    grouped = run_rts(_script(tmp_path, body + "StatsGroup: Combined\n    Using: S1\n", name="grouped"),
                      engine_options={**CORES["python"], **ASK})
    assert _names(alone.results) == _names(grouped.results) == ["S1", "PORTFOLIO"]
    assert alone.tables["stats"]["Strategy"].unique().tolist() == ["S1"]
    assert grouped.tables["stats"]["Strategy"].unique().tolist() == ["S1", "Combined"]
    columns = ["NetProfit", "ROR", "MaxDD", "MAR", "Trades", "Sharpe"]
    pd.testing.assert_frame_equal(alone.tables["testlist"][columns], grouped.tables["testlist"][columns])

