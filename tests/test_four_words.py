"""Where Currency, IdleCash, TaxRates and LongHistory meet in one script."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.domain.models import ResultModel
from photontest.app_services.services.reporting import generate_html_report
from photontest.app_services.worker.worker_main import _rts_result_model
from photontest.cli_results import build_report, report_lines, write_result_files
import photontest.data as data_module
from photontest.data_sources import rates as rates_module
from photontest.metrics.trade_metrics import currency_profit
from photontest.realtest_execution import run_rts
from photontest.rts_check import RtsRefusal, check_rts_with_additions
from tests.test_long_history import DAYS, _script as fund_script, saved  # noqa: F401

pytest.importorskip("photon_rust_core")
RUST = {"core": "rust_only"}
EURO = pd.Series(np.linspace(1.05, 1.25, len(DAYS)), DAYS)  # dollars for one euro


@pytest.fixture(autouse=True)
def table(monkeypatch):
    frame = pd.DataFrame({"USD": EURO, "GBP": 0.8})
    monkeypatch.setattr(rates_module, "ecb_rates", lambda through=None: frame)
    return frame


def _dollars(saved):
    """The saved funds say their currency, as a download of today does."""
    for symbol, frame in saved.items():
        frame.attrs["symbol_currency"] = {symbol: "USD"}
        data_module.save_parquet(frame, data_module.saved_yahoo_path(symbol))


def _bars(tmp_path, settings, body="", facts="AAA,Stock,USD,1\n"):
    """One symbol from 100 to 200 dollars over two years."""
    price = np.linspace(100, 200, len(DAYS)).round(2)
    pd.DataFrame({"Date": DAYS.strftime("%Y-%m-%d"), "Symbol": "AAA", "Open": price, "High": price + 1, "Low": price - 1,
                  "Close": price, "Volume": 1_000_000}).to_csv(tmp_path / "bars.csv", index=False)
    (tmp_path / "info.csv").write_text("Symbol,Type,Currency,PointValue\n" + facts)
    path = tmp_path / "bars.rts"
    path.write_text(f"Import:\n    DataSource: CSV\n    CSVFile: bars.csv\n    SymInfoFile: info.csv\n    StartDate: Earliest\n    EndDate: Latest\n"
                    f"Settings:\n    BarSize: Daily\n    AccountSize: 100000\n    StartDate: Earliest\n    EndDate: Latest\n{settings}"
                    f"Strategy: Hold\n    Side: Long\n    EntrySetup: BarNum = 2\n    ExitRule: 0\n    Quantity: 100\n    QtyType: Shares\n{body}")
    return path


@pytest.mark.parametrize("exits", ["True", "False"])
def test_taxes_and_what_is_still_due_are_the_accounts_money(tmp_path, exits):
    path = _bars(tmp_path, f"    Currency: EUR\n    TaxRates: 40, 10\n    EndOfTestExits: {exits}\n")
    rows = run_rts(path, engine_options=RUST).results
    block = build_report(rows)["after_tax"]
    price = np.linspace(100, 200, len(DAYS)).round(2)
    # bought on the third bar at the rate of the bar before, worth the last close at the last rate: euros made, held over a year
    gain = 100 * (price[-1] / EURO.iloc[-1] - price[2] / EURO.iloc[1])
    assert rows[-1]["equity_curve"][-1] == pytest.approx(100_000 + gain)
    assert block["tax_paid"] == 0 and block["tax_if_sold"] == pytest.approx(gain * .10)


def test_a_sale_is_taxed_in_the_accounts_money(tmp_path):
    path = _bars(tmp_path, "    Currency: EUR\n    TaxRates: 40, 10\n")
    path.write_text(path.read_text().replace("ExitRule: 0", "ExitRule: BarsHeld >= 20"))
    rows = run_rts(path, engine_options=RUST).results
    trade, = rows[-1]["trades"]
    report = build_report(rows)
    assert trade["exit_rate"] < trade["entry_rate"] and currency_profit([trade]) < 0
    assert report["after_tax"]["years"][0]["gain_short"] == pytest.approx(trade["pnl"]) == pytest.approx(report["book"]["net_profit"])
    assert report["after_tax"]["tax_paid"] == pytest.approx(max(trade["pnl"], 0) * .40)


def test_an_open_future_owes_on_its_gain_alone(tmp_path):
    path = _bars(tmp_path, "    Currency: EUR\n    TaxRates: 40, 10\n    EndOfTestExits: False\n", facts="AAA,Futures,USD,50\n")
    path.write_text(path.read_text().replace("Quantity: 100\n", "Quantity: 1\n"))
    rows = run_rts(path, engine_options=RUST).results
    price = np.linspace(100, 200, len(DAYS)).round(2)
    gain = 50 * (price[-1] - price[2]) / EURO.iloc[-1]
    assert rows[-1]["equity_curve"][-1] == pytest.approx(100_000 + gain)
    assert build_report(rows)["after_tax"]["tax_if_sold"] == pytest.approx(gain * .10)


@pytest.mark.parametrize("rate, currency, refused", [("TBill", "EUR", True), ("TBill - 0.5", "gbp", True), ("2", "EUR", False), ("4", "USD", False),
                                                     ("TBill", "USD", False)])
def test_the_bill_is_a_rate_of_dollars(tmp_path, saved, rate, currency, refused):
    path = _bars(tmp_path, f"    IdleCash: {rate}\n    Currency: {currency}\n")
    found, *_ = check_rts_with_additions(path)
    errors = [line.message for line in found if line.severity == "error"]
    if refused:
        assert len(errors) == 1 and f"the account counts in {currency.upper()}: write a percent a year instead, such as IdleCash: 2" in errors[0]
        with pytest.raises(RtsRefusal, match="rate of US dollars"):
            run_rts(path, engine_options=RUST)
    else:
        assert not errors and build_report(run_rts(path, engine_options=RUST).results)["book"]["interest"] > 0


def test_simulated_funds_keep_their_currency(tmp_path, saved, table, monkeypatch):
    _dollars(saved)
    monkeypatch.setattr(data_module, "yahoo_currency", lambda symbol: pytest.fail(f"asked for the currency of {symbol}"))
    monkeypatch.setattr(rates_module, "ecb_rates", lambda through=None: table.loc["2019-06-03":])  # history older than the first rate
    path = fund_script(tmp_path)
    path.write_text(path.read_text().replace("Settings:\n", "Settings:\n    Currency: EUR\n"))
    result = run_rts(path, engine_options=RUST)
    assert result.results[-1]["currency"]["symbols"] == {"QQQ": "USD", "TQQQ": "USD"}
    assert build_report(result.results)["simulated"]["real"]["first_day"] == "2020-06-01"
    said = [*result.notes, *(note["message"] for note in result.results[-1].get("build_warning_details") or ())]
    assert any("USD: no exchange rate from the European Central Bank before 2019-06-03; the first one is used" in line for line in said)


def test_the_chart_of_an_account_in_euros_has_no_dollar_sign():
    from photontest.quickstart.report import report_page

    curve = pd.DataFrame({"equity": [1e5, 3e5, 2e6], "drawdown_pct": 0.0}, index=DAYS[:3])
    page = lambda report: report_page(report, curve, pd.DataFrame({"pnl": []}), title="t", script="", core="rust", data="")
    euros, dollars = page({"currency": "The account counts in EUR."}), page({})
    assert ">200k</text>" in euros and ">1M</text>" in euros and "$" not in euros
    assert ">$200k</text>" in dollars and ">$1M</text>" in dollars


def test_all_four_words(tmp_path, saved):
    from photontest.live_check import ScriptRefused, read_script

    _dollars(saved)
    path = fund_script(tmp_path)
    plain = path.read_text()
    path.write_text(plain.replace("Settings:\n", "Settings:\n    IdleCash: 2\n    TaxRates: 37, 20\n    Currency: EUR\n"))
    result = run_rts(path, engine_options=RUST)
    report, book = build_report(result.results), result.results[-1]
    assert book["equity_curve"][-1] == pytest.approx(100_000 + sum(trade["pnl"] for trade in book["trades"]) + report["book"]["interest"])
    taxed = report["after_tax"]
    ended = sum(trade["pnl"] for trade in book["trades"] if trade["exit_kind"] == "eod")
    first, second = taxed["years"]
    kept = 1 - first["tax"] / pd.Series(book["equity_curve"], pd.to_datetime(book["bar_dates"])).loc["2019"].iloc[-1]
    assert first["gain_short"] + second["gain_short"] / kept + ended == pytest.approx(report["book"]["net_profit"])
    lines = report_lines(report)
    assert sum("The account counts in EUR" in line for line in lines) == 1
    assert any(line.startswith("after tax (37% and 20%, simulated days included)") for line in lines)
    files = write_result_files(report, result.results, tmp_path / "out", page={"title": "t", "script": "", "core": "rust", "data": "", "held": result.spy})
    trades = pd.read_csv(files["trades"])
    assert {"simulated", "currency", "fx_pnl"} <= set(trades) and trades["pnl"].sum() + report["book"]["interest"] == pytest.approx(report["book"]["net_profit"])
    assert Path(files["report"]).read_text(encoding="utf-8").count("The account counts in EUR") == 1
    model = ResultModel.from_json(_rts_result_model("r", "s.rts", result.results).to_json())
    assert model.currency == {"account": "EUR", "symbols": {"QQQ": "USD", "TQQQ": "USD"}, "sources": ["the European Central Bank"]}
    assert "The account counts in EUR" in generate_html_report(model)

    found, used, _ = check_rts_with_additions(path)
    assert not [line for line in found if line.severity == "error"]
    assert {"LongHistory", "IdleCash", "TaxRates"} <= {item.name for item, _ in used}
    sheet = run_rts(path, mode="orders", output_dir=tmp_path / "orders", engine_options=RUST)
    assert any("The account counts in EUR" in note for note in sheet.notes)
    with pytest.raises(ScriptRefused) as refused:
        read_script(path)
    assert "Live scripts cannot use Currency yet" in str(refused.value) and not any(
        f"cannot use {word}" in str(refused.value) for word in ("LongHistory", "IdleCash", "TaxRates"))


TARGET = """Strategy: Mix
    DynamicSizing: True
    QtyType: Shares
    TargetNextOpen: {shares}
    TargetThisClose: {shares}
"""


@pytest.mark.parametrize("side", ["Long", "Short"])
@pytest.mark.parametrize("last, sold", [(0, 500), (200, 300), (500, 0)])
def test_a_target_sale_on_the_last_day_is_a_sale(tmp_path, last, sold, side):
    """500 shares at 100 have made 10 each on the last day: what the rule sells there is taxed, what the test's end closes is not."""
    path = _bars(tmp_path, "    TaxRates: 25\n")
    days, end = DAYS[:5], 110 if side == "Long" else 90
    pd.DataFrame({"Date": days.strftime("%Y-%m-%d"), "Symbol": "AAA", "Open": [100, 100, end, end, end], "High": 110, "Low": 90,
                  "Close": [100, 100, end, end, end], "Volume": 1_000_000}).to_csv(tmp_path / "bars.csv", index=False)
    text = path.read_text()
    path.write_text(text[:text.index("Strategy:")] + TARGET.format(shares=f"{'-' if side == 'Short' else ''}if(BarNum >= 5, {last}, 500)"))
    rows = run_rts(path, engine_options=RUST).results
    assert rows[-1]["equity_curve"][-1] == pytest.approx(105_000)
    block = build_report(rows)["after_tax"]
    assert (block["tax_paid"], block["tax_if_sold"]) == pytest.approx((sold * 10 * .25, (500 - sold) * 10 * .25))


def test_a_target_books_simulated_trades_are_marked_everywhere(tmp_path, saved):
    from photontest.share import ShareError, load as load_share

    path = fund_script(tmp_path)
    text = path.read_text()
    path.write_text(text[:text.index("Strategy:")] + TARGET.format(shares="if(C > C[1], 10, 0)"))
    rows = run_rts(path, engine_options=RUST).results
    report = build_report(rows)
    files = write_result_files(report, rows, tmp_path / "out", page={"title": "t", "script": "", "core": "rust", "data": "", "held": None})
    trades = pd.read_csv(files["trades"], parse_dates=["entry_time"])
    last = trades["symbol"].map({"TQQQ": pd.Timestamp("2020-05-29"), "QQQ": pd.Timestamp("2019-06-28")})
    assert (trades["simulated"] == (trades["entry_time"] <= last)).all() and trades["simulated"].nunique() == 2
    assert "(simulated)" in Path(files["report"]).read_text(encoding="utf-8")
    with pytest.raises(ShareError, match="trades on simulated history"):
        load_share(tmp_path / "out")
    stored = _rts_result_model("r", "s.rts", rows).trades
    assert sum(bool(trade.get("simulated")) for trade in stored) == trades["simulated"].sum()
