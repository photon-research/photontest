"""Settings TaxRates (photontest.metrics.after_tax): the results after tax, beside the normal ones."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from photontest.cli_results import build_report, report_lines, write_result_files
from photontest.metrics.after_tax import after_tax, tax_rates

DAYS = pd.to_datetime(["2020-01-02", "2020-06-01", "2020-12-31", "2021-06-01", "2021-12-31",
                       "2022-02-01", "2022-06-01", "2022-12-30"])


def trade(entry, exit, pnl, side="long", kind="market"):
    return {"strategy": "S", "symbol": "A", "side": side, "entry_date": entry, "exit_date": exit, "entry_price": 1.0,
            "exit_price": 1.0, "shares": 1.0, "pnl": float(pnl), "direct_costs": 0.0, "slippage": 0.0, "exit_kind": kind}


def book(equity, trades, compounded, interest=None):
    equity = np.asarray(equity, dtype=float)
    profit = np.diff(equity, prepend=100_000.0)
    return {"strategy_name": "PORTFOLIO", "initial_capital": 100_000.0, "final_equity": equity[-1],
            "equity_curve": equity.tolist(), "bar_dates": [str(day) for day in DAYS], "trades": trades,
            "realtest_compounded": compounded, "realtest_drawdown_compounded": compounded,
            "realtest_start_equity": 100_000.0, "realtest_first_entry_date": str(DAYS[0]),
            "realtest_period_profit": profit.tolist(),
            "realtest_period_allocation": (equity - profit if compounded else np.full(len(equity), 100_000.0)).tolist(),
            **({} if interest is None else {"account_interest_curve": interest})}


# 2020: +10,000 and -4,000, both held under a year: 6,000 at 37% = 2,220. 2021: -8,000 short, +3,000 long: 5,000 carried on.
# 2022: a part sold for +2,000 and the rest later for +20,000.
TRADES = [trade(0, 1, 10_000), trade(0, 2, -4_000), trade(2, 3, -8_000), trade(1, 4, 3_000),
          trade(3, 5, 2_000), trade(3, 6, 20_000)]
EQUITY = [100_000, 110_000, 106_000, 98_000, 101_000, 103_000, 123_000, 123_000]


def test_three_years_by_hand_with_a_carried_loss_and_a_part_sold_without_compounding():
    row = book(EQUITY, TRADES, False)
    out = after_tax(row, (37, 20))
    assert [year["year"] for year in out["years"]] == [2020, 2021, 2022]
    # 2021's 3,000 was held from June 2020 to December 2021; the last trade from 2021-06-01 to 2022-06-01 is exactly a
    # year, so not more than one: all 22,000 of 2022 are short, less the 5,000 carried: 17,000 at 37% = 6,290.
    assert [(year["gain_short"], year["gain_long"], year["carried_loss"], round(year["tax"], 6)) for year in out["years"]] == [
        (6_000, 0, 0, 2_220), (-8_000, 3_000, 5_000, 0), (22_000, 0, 0, 6_290)]
    # The sizes are fixed, so only the money is gone.
    assert out["equity"] == [100_000, 110_000, 103_780, 95_780, 98_780, 100_780, 120_780, 114_490]
    assert out["tax_paid"] == pytest.approx(8_510) and out["tax_if_sold"] == 0
    years = (DAYS[-1] - DAYS[0]).days / 365.25
    assert out["annual_return_pct"] == pytest.approx(14.49 / years, abs=1e-4)
    assert out["max_drawdown_pct"] == pytest.approx(14.22)  # 110,000 to 95,780, of the starting money


def test_a_book_that_compounds_earns_the_same_percent_on_less_money():
    long_sale = [*TRADES[:5], trade(2, 6, 20_000)]  # bought in 2020: held for more than a year
    out = after_tax(book(EQUITY, long_sale, True), (37, 20))
    kept = 1 - 2_220 / 106_000
    # 2022: 2,000 short and 20,000 long less 5,000 carried short, all on `kept` of the money: 17,000 long at 20%.
    assert out["years"][2]["tax"] == pytest.approx(17_000 * kept * .20)
    assert out["years"][1]["carried_loss"] == pytest.approx(5_000 * kept)
    assert out["equity"][2:7] == pytest.approx([106_000 * kept, *(value * kept for value in EQUITY[3:7])], abs=1e-3)
    assert out["equity"][-1] == pytest.approx(123_000 * kept - 17_000 * kept * .20, abs=1e-3)
    assert np.prod(1 + np.array(out["returns"])) * 100_000 == pytest.approx(out["equity"][-1], abs=1e-3)


def test_open_gains_short_sales_and_interest():
    row = book([100_000 + 1_000 * i for i in range(8)], [
        trade(0, 6, 4_000, side="short"),  # open for more than two years, and still at the first rate
        trade(0, 7, 3_000, kind="eod")], False, interest=[0, 0, 100, 100, 300, 300, 300, 600])  # only the test's end closed it
    out = after_tax(row, (40, 10), [{"side": "long", "bought": DAYS[6], "gain": 500.0}])
    assert [year["gain_short"] for year in out["years"]] == [100, 200, 4_300]
    assert out["tax_paid"] == pytest.approx(.4 * 4_600)
    assert out["tax_if_sold"] == pytest.approx(.1 * 3_000 + .4 * 500)
    assert after_tax(row, (0, 0))["equity"] == row["equity_curve"]


@pytest.mark.parametrize("raw, rates", [("37, 20", (37, 20)), ("25", (25, 25)), ("23.8%", (23.8, 23.8)), ("0", (0, 0))])
def test_tax_rates(raw, rates):
    assert tax_rates(raw) == rates


@pytest.mark.parametrize("raw", ["-1", "101", "37, 20, 10", "", "37,", "high", "nan"])
def test_tax_rates_refuses_nonsense(raw):
    with pytest.raises(ValueError, match="TaxRates takes one or two numbers"):
        tax_rates(raw)


SCRIPT = """Import:
    DataSource: CSV
    CSVFile: bars.csv

Settings:
    BarSize: Daily
    AccountSize: 100000
{line}
Strategy: Dip
    Side: Long
    EntrySetup: C < C[1]
    ExitRule: BarsHeld >= 3
    QtyType: Percent
    Quantity: 50
"""


@pytest.fixture
def scripts(tmp_path):
    days = pd.bdate_range("2020-01-01", "2022-12-30")
    close = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(.001, .01, len(days))))
    bars = pd.DataFrame({"Date": days.strftime("%Y-%m-%d"), "Symbol": "AAA", "Open": close, "High": close * 1.01,
                         "Low": close * .99, "Close": close, "Volume": 1_000_000})
    bars.to_csv(tmp_path / "bars.csv", index=False)

    def write(line):
        path = tmp_path / "script.rts"
        path.write_text(SCRIPT.format(line=line and f"    {line}\n"), encoding="utf-8")
        return path
    return write


def test_a_script_shows_it_everywhere_and_nothing_else_moves(scripts, tmp_path):
    from photontest.app_services.services.reporting import generate_html_report
    from photontest.app_services.worker.worker_main import _rts_result_model
    from photontest.app_services.domain.models import ResultModel
    from photontest.realtest_execution import run_rts

    def test(line, folder):
        rows = run_rts(scripts(line), engine_options={"core": "rust_only"}).results
        report = build_report(rows)
        write_result_files(report, rows, tmp_path / folder,
                           page={"title": "t", "script": "s", "core": "rust", "data": "", "held": None})
        return rows, report

    plain_rows, plain = test("", "plain")
    rows, report = test("TaxRates: 37, 20", "taxed")
    taxed = report.pop("after_tax")
    assert report == plain and "after_tax" not in plain
    assert not any("after_tax" in row for row in plain_rows)
    assert taxed["tax_paid"] > 0 and taxed["annual_return_pct"] < plain["book"]["annual_return_pct"]
    # The years hold every trade once, and what the test's end closed is not in them.
    closed = [t["pnl"] for t in rows[0]["trades"] if t["exit_kind"] != "eod"]
    kept, total = 1.0, 0.0
    curve = pd.Series(plain_rows[0]["equity_curve"], index=pd.to_datetime(plain_rows[0]["bar_dates"]))
    for year in taxed["years"]:
        total += (year["gain_short"] + year["gain_long"]) / kept
        kept -= year["tax"] / curve[str(year["year"])].iloc[-1]
    assert total == pytest.approx(sum(closed))
    assert taxed["equity"][-1] == pytest.approx(curve.iloc[-1] * kept, abs=1e-3)

    assert any(line.startswith("after tax (37% and 20%): annual return") for line in report_lines({**report, "after_tax": taxed}))
    assert not any("after tax" in line for line in report_lines(plain))
    assert not (tmp_path / "plain" / "after_tax.csv").exists()
    for name in ("trades.csv", "equity.csv"):
        assert (tmp_path / "plain" / name).read_bytes() == (tmp_path / "taxed" / name).read_bytes()
    assert pd.read_csv(tmp_path / "taxed" / "after_tax.csv")["tax"].sum() == pytest.approx(taxed["tax_paid"])
    assert pd.read_csv(tmp_path / "taxed" / "summary.csv")["tax_paid"][0] == pytest.approx(taxed["tax_paid"])
    page = (tmp_path / "taxed" / "report.html").read_text(encoding="utf-8")
    assert "<h2>After tax</h2>" in page and "After tax</span>" in page
    assert "fter tax" not in (tmp_path / "plain" / "report.html").read_text(encoding="utf-8")

    # A stored run (PhotonDesk, the agent tools) keeps it, and its page reads the same block.
    model = ResultModel.from_json(_rts_result_model("r", "script.rts", rows).to_json())
    assert model.after_tax == json.loads(json.dumps(taxed))
    assert "<h2>After tax</h2>" in generate_html_report(model)
    assert "after_tax" not in _rts_result_model("r", "script.rts", plain_rows).to_dict()


@pytest.mark.parametrize("sizes", ["", "    Compounded: False"])
def test_interest_on_idle_cash_is_taxed_once_a_year_with_the_short_gains(scripts, tmp_path, sizes):
    from photontest.realtest_execution import run_rts
    from photontest.research.result_slicing import slice_economic_result

    path = scripts("IdleCash: 4\n    TaxRates: 37, 20")
    path.write_text(path.read_text() + sizes + "\n")
    rows = run_rts(path, engine_options={"core": "rust_only"}).results
    row, report = rows[0], build_report(rows)
    taxed, book_line = report["after_tax"], report["book"]
    curve = pd.Series(row["equity_curve"], index=pd.to_datetime(row["bar_dates"]))
    paid = pd.Series(row["account_interest_curve"], index=curve.index).groupby(curve.index.year).last()
    assert book_line["interest"] == pytest.approx(paid.iloc[-1]) and paid.iloc[0] > 0
    assert book_line["net_profit"] == pytest.approx(sum(t["pnl"] for t in row["trades"]) + paid.iloc[-1])

    kept, years = 1.0, taxed["years"]
    for year, interest in zip(years, paid.diff().fillna(paid)):
        sold = sum(t["pnl"] for t in row["trades"] if t["exit_kind"] != "eod" and curve.index[t["exit_date"]].year == year["year"])
        assert year["gain_short"] == pytest.approx((sold + interest) * kept)
        if not sizes:  # the book compounds: a tax makes everything after it smaller
            kept -= year["tax"] / curve[str(year["year"])].iloc[-1]
    left = curve.iloc[-1] * kept if not sizes else curve.iloc[-1] - taxed["tax_paid"]
    assert taxed["equity"][-1] == pytest.approx(left, abs=1e-3)

    write_result_files(report, rows, tmp_path / "out", page={"title": "t", "script": "s", "core": "rust", "data": "", "held": None})
    summary, by_year = (pd.read_csv(tmp_path / "out" / name) for name in ("summary.csv", "after_tax.csv"))
    assert summary["interest"][0] == pytest.approx(paid.iloc[-1]) and summary["tax_paid"][0] == pytest.approx(by_year["tax"].sum())
    page = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert f"{paid.iloc[-1]:,.0f} of it is interest on cash" in page and f"{taxed['tax_paid']:,.0f}" in page

    # A part of the run carries no number of the whole.
    part = build_report([slice_economic_result(row, start=100, stop=300)])
    assert "after_tax" not in part and "interest" not in part["book"]


def test_check_refuses_nonsense_at_its_line(scripts):
    from photontest.rts_check import check_rts

    assert not [d for d in check_rts(scripts("TaxRates: 37, 20")) if d.severity == "error"]
    errors = [d for d in check_rts(scripts("TaxRates: 37, 20, 5")) if d.severity == "error"]
    assert len(errors) == 1 and "TaxRates takes one or two numbers" in errors[0].message and errors[0].line == 8
