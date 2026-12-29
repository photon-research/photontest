"""Settings IdleCash (PhotonTest extension, Rust core): interest on the cash no position uses, through balances_v1."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
import photontest.data as data_module
from photontest.app_services.services.reporting import generate_html_report
from photontest.app_services.worker.worker_main import _rts_result_model
from photontest.cli_results import build_report, report_lines
from photontest.engine import driver_accounting
from photontest.engine.run import run_backtest
from photontest.live_check import read_script
from photontest.realtest_execution import run_rts
from photontest.rts_import import import_rts

pytest.importorskip("photon_rust_core")
DAYS = ["2024-01-05", "2024-01-08", "2024-01-09"]  # Friday, Monday, Tuesday
QUOTED = {"2024-01-04": 5.0, "2024-01-05": 6.0, "2024-01-08": 4.0, "2024-01-09": 90.0}
LONG = "Strategy: Buy\n    Side: Long\n    EntrySetup: {setup}\n    ExitRule: 0\n    Quantity: 500\n"


def _yield(quote: float) -> float:
    return 365 * quote / (360 - 0.91 * quote) / 100


@pytest.fixture(autouse=True)
def bill(monkeypatch):
    """The made-up bill, and the symbols it was asked for."""
    asked = []

    def load(symbols):
        asked.append(symbols)
        index = pd.MultiIndex.from_product([pd.to_datetime(list(QUOTED)), ["^IRX"]], names=["date", "symbol"])
        return pd.DataFrame({"C": list(QUOTED.values())}, index=index)

    monkeypatch.setattr(data_module, "load_saved_yahoo", load)
    driver_accounting._treasury_bill_yield.cache_clear()
    yield asked
    driver_accounting._treasury_bill_yield.cache_clear()


def _script(tmp_path, setting, strategies=LONG.format(setup=1), days=DAYS, price=lambda k: 100.0):
    rows = [f"{day},AAA,{price(k)},{price(k)},{price(k)},{price(k)},1000000" for k, day in enumerate(days)]
    (tmp_path / "bars.csv").write_text("\n".join(["Date,Symbol,Open,High,Low,Close,Volume", *rows]) + "\n")
    path = tmp_path / "book.rts"
    path.write_text(f"Import:\n    DataSource: CSV\n    CSVFile: {tmp_path / 'bars.csv'}\nSettings:\n    BarSize: Daily\n"
                    f"    AccountSize: 100000\n{setting}{strategies}")
    return path


def _account(path, **options):
    results = run_rts(path, engine_options={"core": "rust_only", **options}).results
    return results, next((row for row in results if row["strategy_name"] == "PORTFOLIO"), results[0])


def test_three_days_by_hand(tmp_path, bill):
    """Friday to Monday is three days at Friday's bill; Tuesday is one day at Monday's, on the cash 500 shares at 100 left."""
    results, account = _account(_script(tmp_path, "    IdleCash: TBill\n"))
    monday = 100_000 * _yield(6.0) * 3 / 365.25
    tuesday = (100_000 + monday - 50_000) * _yield(4.0) * 1 / 365.25
    assert account["equity_curve"] == pytest.approx([100_000, 100_000 + monday, 100_000 + monday + tuesday], abs=1e-6)
    assert bill == [["^IRX"]] and {trade["symbol"] for trade in account["trades"]} == {"AAA"}
    report = build_report(results)
    assert report["book"]["interest"] == pytest.approx(monday + tuesday)
    assert f"interest on cash: {monday + tuesday:,.2f} (part of the net profit)" in report_lines(report)
    stored = _rts_result_model("run", "book.rts", results)  # what PhotonDesk and the agents' server keep of the run
    assert stored.portfolio_metrics["Interest"] == pytest.approx(monday + tuesday)
    assert stored.portfolio_metrics["SharpeAboveInterest"] == report["book"]["sharpe_above_interest"] < 0  # half the money lay still
    assert f"{monday + tuesday:,.0f} of it is interest on cash" in generate_html_report(stored)


@pytest.mark.parametrize("setting, rate", [("TBill - 0.5", _yield(6.0) - 0.005), ("tbill+1", _yield(6.0) + 0.01),
                                           ("TBill - 7", 0.0), ("4", 0.04), ("0", 0.0)])
def test_the_rate_as_written(tmp_path, setting, rate):
    _, account = _account(_script(tmp_path, f"    IdleCash: {setting}\n", LONG.format(setup=0)))
    assert account["equity_curve"][1] == pytest.approx(100_000 * (1 + rate * 3 / 365.25), abs=1e-6)


def test_a_book_that_does_not_compound_keeps_its_trades(tmp_path):
    days = [str(day.date()) for day in pd.bdate_range("2024-01-08", periods=40)]
    text = ("Strategy: Dip\n    Side: Long\n    EntrySetup: C < C[1]\n    ExitRule: C > C[1]\n    QtyType: Percent\n    Quantity: 90\n"
            "    Compounded: False\n")
    bars = dict(days=days, price=lambda k: 100.0 + 0.5 * k + 3 * (k % 3))
    _, plain = _account(_script(tmp_path, "", text, **bars))
    results, paid = _account(_script(tmp_path, "    IdleCash: 5\n", text, **bars))
    sizes = [[(t["entry_date"], t["exit_date"], t["shares"], t["pnl"]) for t in run["trades"]] for run in (plain, paid)]
    assert len(sizes[0]) > 5 and sizes[0] == sizes[1]
    assert paid["equity_curve"][-1] - plain["equity_curve"][-1] == pytest.approx(paid["idle_cash_interest"]) and paid["idle_cash_interest"] > 0
    assert "idle_cash_interest" not in plain and "interest" not in build_report([plain])["book"]


def _dip(name):
    return AdvancedStrategy(name=name, side="long", entry_setup="C < C[1]", exit_rule="C > C[1]", qty_type="percent", quantity=0.4)


def test_the_sharpe_above_the_rate_counts_no_interest_as_skill(tmp_path):
    """Cash alone scores 0; else it is the Sharpe of each day's return less that day's interest. At rate 0 it is the usual one."""
    dates = pd.bdate_range("2024-01-08", periods=40)
    close = pd.Series([100.0 + 0.5 * k + 3 * (k % 3) for k in range(40)], index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))
    frame = pd.DataFrame({**{name: close for name in "OHLC"}, "V": 1e6})
    for book in ([_dip("A")], [_dip("A"), _dip("B")]):
        for rate in (0, 20):
            rows = run_backtest(book, frame, 100_000, {"core": "rust_only", "idle_cash": rate, "allow_multi_strategy_same_symbol": True})
            account = rows if isinstance(rows, dict) else next(row for row in rows if row["strategy_name"] == "PORTFOLIO")
            above = pd.Series(account["equity_curve"]).pct_change().to_numpy()[1:] - rate / 100 * np.asarray((dates[1:] - dates[:-1]).days) / 365.25
            assert account["idle_cash_sharpe"] == pytest.approx(252 ** 0.5 * above.mean() / above.std(ddof=1)) and len(account["trades"])
    days = [str(day.date()) for day in dates]
    _, still = _account(_script(tmp_path, "    IdleCash: 5\n", LONG.format(setup="BarNum = 30").replace("500", "1"), days))
    book = build_report([still])["book"]
    assert book["sharpe"] > 5 and book["sharpe_above_interest"] == 0


def test_short_proceeds_earn_nothing_after_a_partial_cover(tmp_path):
    """100 short at 100, half covered at 90: the account's own 100,500 earns, the 5,000 of the open short does not."""
    text = "Strategy: Short\n    DynamicSizing: True\n    QtyType: Shares\n    Quantity: if(BarNum = 1, -100, -50)\n"
    days = ["2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11"]
    _, account = _account(_script(tmp_path, "    IdleCash: 3.6525\n", text, days, lambda k: 100.0 if k < 2 else 90.0))
    interest = account["account_interest_curve"]
    first, second = 100_000 * 0.0001, 100_000.0 * 0.0001 + 10 * 0.0001
    assert interest[1:3] == pytest.approx([first, first + second], abs=1e-6)
    assert interest[3] - interest[2] == pytest.approx((100_500 + interest[2]) * 0.0001, abs=1e-6)


@pytest.mark.parametrize("setting, strategies, said", [
    ("IdleCash: cash", LONG, "IdleCash takes TBill, TBill - 0.5 or a percent a year such as 4"),
    ("IdleCash: -1", LONG, "IdleCash takes TBill"),
    ("IdleCash: TBill\n    CashIntPct: 3", LONG, "IdleCash and CashIntPct both set the interest on cash"),
    ("IdleCash: TBill", LONG + "    StartPercent: 50\n", "IdleCash does not go with StartPercent"),
])
def test_what_does_not_go_together_is_refused_by_name(tmp_path, bill, setting, strategies, said):
    _, notes = import_rts(_script(tmp_path, f"    {setting}\n", strategies.format(setup=1)))
    assert any(note.level == "error" and said in note.message for note in notes), notes
    assert not bill  # reading a script asks nobody for the rate


def test_no_rate_stops_the_run(tmp_path, monkeypatch):
    def none(symbols):
        raise ValueError("no connection")

    monkeypatch.setattr(data_module, "load_saved_yahoo", none)
    with pytest.raises(ValueError, match="IdleCash: TBill needs the Treasury bill rate .* could not be loaded"):
        _account(_script(tmp_path, "    IdleCash: TBill\n"))


def test_the_python_engine_refuses_it(tmp_path):
    with pytest.raises(ValueError, match="IdleCash runs on the Rust core only"):
        run_rts(_script(tmp_path, "    IdleCash: 4\n"), engine_options={"core": "python"})
    with pytest.raises(ValueError, match="both set the interest on cash"):
        run_backtest([], None, options={"idle_cash": 4, "CashIntPct": 3, "core": "rust_only"})


def test_live_takes_the_script_and_adds_nothing(tmp_path):
    path = tmp_path / "live.rts"
    path.write_text("Import:\n    DataSource: Yahoo\n    IncludeList: SPY\nSettings:\n    AccountType: Cash\n    IdleCash: TBill\n"
                    "Strategy: Buy\n    Side: Long\n    EntrySetup: C < C[1]\n    ExitRule: C > C[1]\n    EntryTime: NextOpen\n"
                    "    ExitTime: NextOpen\n    Quantity: 10\n")
    book = read_script(path)
    assert "idle_cash" not in book.options and "account_interest_model" not in book.options
    assert [note for note in book.decided(None) if "IdleCash counts in tests only" in note]


@pytest.mark.parametrize("compounded", [False, True])
def test_the_yearly_return_counts_no_interest_from_before_its_first_year(tmp_path, compounded):
    """The price stands still and the only trade comes in the last of three years: 4 % a year, not three years' interest in one."""
    days = [str(day.date()) for day in pd.bdate_range("2021-01-04", "2023-12-29")]
    text = LONG.format(setup="BarNum = 700").replace("500", "1") + f"    Compounded: {compounded}\n"
    path = _script(tmp_path, "    IdleCash: 4\n    TaxRates: 0\n", text, days)
    run = run_rts(path, engine_options={"core": "rust_only"})
    report = build_report(run.results)
    book = report["book"]
    # Without compounding the interest on the grown account is measured on its start, 4 % x 1.11, and the first trade day's own
    # interest (here a weekend's) counts although the years begin at that day.
    assert book["annual_return_pct"] == pytest.approx(4.08 if compounded else 4.5, abs=0.05 if compounded else 0.15)
    assert book["net_profit"] == pytest.approx(book["interest"]) and book["interest"] > 12_000
    assert run.tables["testlist"].iloc[0]["ROR"] * 100 == pytest.approx(book["annual_return_pct"], abs=1e-3)
    assert report["after_tax"]["annual_return_pct"] == pytest.approx(book["annual_return_pct"])
