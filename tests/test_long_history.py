"""``LongHistory: True``: simulated bars before a fund's first real one, always marked, never in an order."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import photontest.data as data_module
from photontest.cli_results import build_report, report_lines, write_result_files
from photontest.long_history import FUNDS, SPREAD, simulate, simulated_history
from photontest.realtest_execution import run_rts
from photontest.research.robust import book_text
from photontest.rts_check import RtsRefusal, check_rts_with_additions
from photontest.share import ShareError, load as load_share

pytest.importorskip("pyarrow")
needs_rust = pytest.mark.skipif(importlib.util.find_spec("photon_rust_core") is None, reason="needs the Rust core")

DAYS = data_module._new_york_sessions(pd.Timestamp("2019-01-02"), pd.Timestamp("2020-12-31")).index
QQQ_FIRST, TQQQ_FIRST = pd.Timestamp("2019-07-01"), pd.Timestamp("2020-06-01")


def _bars(first, seed, *, flat=False, step=0.012):
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, step, len(DAYS))))
    move = 0 if flat else np.random.default_rng(seed + 1).uniform(0.001, 0.01, (3, len(DAYS)))
    before = np.r_[close[0], close[:-1]]
    opened = close if flat else before * (1 + move[0] / 2)
    top, low = np.maximum(opened, close), np.minimum(opened, close)
    frame = pd.DataFrame({"O": opened, "H": top if flat else top * (1 + move[1]), "L": low if flat else low * (1 - move[2]), "C": close,
                          "V": 1000}, index=DAYS.rename("Date"))
    return frame.loc[first:]


@pytest.fixture()
def saved(monkeypatch, tmp_path):
    """Saved Yahoo files and no internet."""
    folder = tmp_path / "yahoo"
    monkeypatch.setattr(data_module, "yahoo_folder", lambda: folder)
    monkeypatch.setattr(data_module, "_utc_now", lambda: pd.Timestamp("2021-01-01 12:00", tz="UTC"))
    monkeypatch.setattr(data_module, "_download_yahoo", lambda symbol: pytest.fail(f"asked for {symbol}"))
    index = _bars(None, 1)
    index["O"] = index["C"].shift().fillna(index["O"])  # an index without opens repeats the close of the day before
    index["H"], index["L"] = index[["O", "H", "C"]].max(axis=1), index[["O", "L", "C"]].min(axis=1)
    frames = {"^NDX": index, "QQQ": _bars(QQQ_FIRST, 1), "TQQQ": _bars(TQQQ_FIRST, 3, step=0.03), "VUSTX": _bars(None, 5, flat=True),
              "TLT": _bars(QQQ_FIRST, 5), "^IRX": index.assign(O=2.52, H=2.52, L=2.52, C=2.52), "AAPL": _bars(None, 7)}
    for symbol, frame in frames.items():
        data_module.save_parquet(frame, data_module.saved_yahoo_path(symbol))
    return frames


def _script(tmp_path, long_history="    LongHistory: True\n", symbols="TQQQ, QQQ", start="Earliest"):
    path = tmp_path / "s.rts"
    path.write_text(f"Import:\n    DataSource: Yahoo\n    IncludeList: {symbols}\n{long_history}Settings:\n    StartDate: {start}\n"
                    "    EndDate: Latest\n    AccountSize: 100000\n    AccountType: Cash\nStrategy: Dip\n    Side: Long\n    EntrySetup: C < C[1]\n"
                    "    ExitRule: C > C[1]\n    MaxPositions: 2\n    QtyType: Percent\n    Quantity: 40\n    EntryTime: NextOpen\n"
                    "    ExitTime: NextOpen\n")
    return path


def _run(path, **options):
    return run_rts(path, engine_options={"core": "rust_only"}, **options)


def test_a_day_of_a_fund_is_its_multiple_less_interest_and_fee():
    base = pd.DataFrame({"O": [100, 101.0], "H": [100, 103.0], "L": [100, 99.0], "C": [100, 102.0]}, index=DAYS[:2])
    bills = pd.Series([5.0, 9.0], index=DAYS[:2])  # the rate of the day before counts, not the 9
    day = lambda times, fee=0.0: simulate(base, bills, times, fee).iloc[0]
    cost = lambda percent: percent / 100 / 252
    plain = day(1, 0.4)
    assert plain["C"] == pytest.approx(1.02 - cost(0.4))
    three = day(3, 1.0)
    borrowed = cost(2 * (5 + SPREAD) + 1)
    assert [three[name] for name in "OHLC"] == pytest.approx([1.03 - borrowed, 1.09 - borrowed, 0.97 - borrowed, 1.06 - borrowed])
    short = day(-1, 0.9)  # its own cash and what the short sale brought earn the bill rate; the day's high is the source's low
    earned = cost(2 * 5 - 0.9)
    assert [short[name] for name in "OHLC"] == pytest.approx([0.99 + earned, 1.01 + earned, 0.97 + earned, 0.98 + earned])
    assert [day(0, 0.1)[name] for name in "OHLC"] == pytest.approx([1 + cost(4.9)] * 4)


def test_simulated_bars_end_on_the_first_real_price_and_the_real_ones_stay(saved):
    panel = data_module.load_saved_yahoo(["TQQQ", "QQQ", "TLT", "AAPL"], long_history=True)
    plain = data_module.load_saved_yahoo(["TQQQ", "QQQ", "TLT", "AAPL"])
    assert "yahoo_simulated" not in plain.attrs and panel.loc[plain.index, list("OHLCV")].equals(plain[list("OHLCV")].astype(panel.dtypes))
    three, plain_fund = panel.xs("TQQQ", level="symbol"), panel.xs("QQQ", level="symbol")
    assert three.index[0] == DAYS[2] and len(three) == len(DAYS) - 2 and (three.loc[:TQQQ_FIRST, "V"].iloc[:-1] == 0).all()
    cost = (2 * (2.52 + SPREAD) + FUNDS["TQQQ"].fee) / 100 / 252
    both = pd.concat([three["C"].pct_change(), 3 * plain_fund["C"].pct_change() - cost], axis=1, sort=True).loc[:TQQQ_FIRST].dropna()
    assert np.allclose(both.iloc[:, 0], both.iloc[:, 1])  # also into the first real day: no step at the join
    made = panel.attrs["yahoo_simulated"]
    assert set(made) == {"TQQQ", "QQQ", "TLT"}
    assert made["TQQQ"]["source"] == "3 times QQQ, before 2019-07-01 from ^NDX" and made["TQQQ"]["last"] == "2020-05-29"
    # The index has no opens (the close stands in, not the price of the day before), the bond fund closes alone; QQQ's own bars have all.
    assert (made["TQQQ"]["no_open_until"], made["TQQQ"]["closes_only_until"], made["TLT"]["closes_only_until"]) == ("2019-06-28", None, "2019-06-28")
    assert (plain_fund.loc[:"2019-06-28", "O"] == plain_fund.loc[:"2019-06-28", "C"]).mean() > 0.95
    assert ((three["H"] >= three[["O", "C"]].max(axis=1)) & (three["L"] <= three[["O", "C"]].min(axis=1)) & (three["L"] > 0)).all()


def test_nothing_after_the_first_real_day_reaches_the_simulated_ones(saved):
    before = data_module.load_saved_yahoo(["TQQQ"], long_history=True).xs("TQQQ", level="symbol").loc[:TQQQ_FIRST]
    for name in ("QQQ", "^NDX", "^IRX"):
        later = saved[name].copy()
        later.loc[later.index > TQQQ_FIRST, list("OHLC")] *= 7
        data_module.save_parquet(later, data_module.saved_yahoo_path(name))
    assert data_module.load_saved_yahoo(["TQQQ"], long_history=True).xs("TQQQ", level="symbol").loc[:TQQQ_FIRST].equals(before)


def test_a_source_is_downloaded_once_and_a_missing_one_is_named(saved, monkeypatch):
    asked = []

    def download(symbol):
        asked.append(symbol)
        return saved[symbol] if online else (_ for _ in ()).throw(ConnectionError("Could not reach Yahoo Finance"))

    monkeypatch.setattr(data_module, "_download_yahoo", download)
    data_module.saved_yahoo_path("VUSTX").unlink()
    online = False
    with pytest.raises(ValueError, match="LongHistory: True needs the prices that TLT is simulated from. Could not reach"):
        data_module.load_saved_yahoo(["TLT"], long_history=True)
    online = True
    for _ in range(2):
        data_module.load_saved_yahoo(["TLT"], long_history=True)
    monkeypatch.setattr(data_module, "_utc_now", lambda: pd.Timestamp("2021-06-01 12:00", tz="UTC"))
    assert data_module._yahoo_bars_to("VUSTX", QQQ_FIRST).equals(saved["VUSTX"])  # old, and still all that is needed
    assert asked == ["VUSTX", "VUSTX"]


@needs_rust
def test_a_run_says_what_is_simulated_everywhere(tmp_path, saved):
    result = _run(_script(tmp_path))
    note, = (line for line in result.notes if line.startswith("Simulated history, not real prices: "))
    fund = FUNDS["TQQQ"]
    assert (f"TQQQ through 2020-05-29 from 3 times QQQ, before 2019-07-01 from ^NDX ({fund.a_year:+.1f} points a year, {fund.worst:+.1f} in "
            f"{fund.worst_year})") in note and "Its volume is 0" in note and "No opens are known of TQQQ through 2019-06-28, QQQ:" in note
    report = build_report(result.results)
    assert report["notes"][-1] == note and report["simulated"]["until"] == "2020-05-29"
    real = report["simulated"]["real"]
    assert result.data_used["simulated"]["real"] == real and real["first_day"] == "2020-06-01"
    curve = pd.Series(result.results[-1]["equity_curve"], pd.DatetimeIndex(result.results[-1]["bar_dates"]))
    tested = curve.loc["2020-05-29":]
    assert real["net_profit"] == pytest.approx(tested.iloc[-1] - tested.iloc[0])
    assert real["max_drawdown_pct"] == pytest.approx(-100 * (tested / tested.cummax() - 1).min())
    assert any(line.startswith("on real prices alone, from 2020-06-01: annual return ") for line in report_lines(report))
    files = write_result_files(report, result.results, tmp_path / "out", page={"title": "t", "script": "", "core": "rust", "data": ""})
    trades = pd.read_csv(files["trades"], parse_dates=["entry_time"])
    last = trades["symbol"].map({"TQQQ": pd.Timestamp("2020-05-29"), "QQQ": pd.Timestamp("2019-06-28")})
    assert (trades["simulated"] == (trades["entry_time"] <= last)).all() and trades["simulated"].nunique() == 2
    page = Path(files["report"]).read_text(encoding="utf-8")
    assert page.count('class="simulated"') == 2 and "simulated history through 2020-05-29" in page and "on real prices, from 2020-06-01" in page
    assert "TQQQ (simulated)" in page
    with pytest.raises(ShareError, match="trades on simulated history"):  # a shared page cannot say it
        load_share(tmp_path / "out")
    said = book_text({"book": report["book"], "period": report["period"], "data_used": result.data_used})
    assert said.endswith("trades. The history through 2020-05-29 is simulated")


@needs_rust
def test_the_report_of_a_stored_run_marks_it_too(tmp_path, saved):
    from photontest.app_services.domain.models import ResultModel
    from photontest.app_services.services.reporting import generate_html_report
    from photontest.app_services.worker.worker_main import _rts_result_model

    for name, line in (("long", "    LongHistory: True\n"), ("real", "")):
        (tmp_path / name).mkdir()
        result = _run(_script(tmp_path / name, line))
        page = generate_html_report(ResultModel.from_persisted_json(_rts_result_model("run", "s.rts", result.results).to_persisted_json()))
        if name == "real":
            assert "imulated" not in page
            continue
        real = build_report(result.results)["simulated"]["real"]
        assert "Simulated history, not real prices: TQQQ through 2020-05-29" in page.partition("Account value")[0]
        assert page.count('class="simulated"') == 2 and "TQQQ (simulated)" in page
        assert "on real prices, from 2020-06-01" in page and f"{real['annual_return_pct']:.2f}%" in page


@needs_rust
def test_simulated_days_before_the_test_are_said_and_change_no_number(tmp_path, saved):
    result = _run(_script(tmp_path, start="2020-07-01"))
    report = build_report(result.results)
    assert any("Simulated history" in line for line in result.notes)
    assert "simulated" not in report and result.data_used["simulated"]["real"] is None
    assert not any(trade.get("simulated") for row in result.results for trade in row["trades"])


@needs_rust
@pytest.mark.parametrize("line", ["", "    LongHistory: False\n"])
def test_without_the_word_nothing_is_simulated(tmp_path, saved, line):
    result = _run(_script(tmp_path, line))
    assert "simulated" not in result.data_used and "simulated" not in build_report(result.results)
    assert result.data_used["first_bar"].startswith("2019-07-01") and not any("imulated" in line for line in result.notes)
    assert "simulated_history" not in result.results[0]


@needs_rust
def test_an_order_sheet_uses_real_prices_alone(tmp_path, saved):
    sheet = _run(_script(tmp_path), mode="orders", output_dir=tmp_path / "a")
    plain = _run(_script(tmp_path, ""), mode="orders", output_dir=tmp_path / "b")
    assert "LongHistory counts in tests only: this order sheet uses real prices alone" in sheet.notes
    assert sheet.data_used == plain.data_used and sheet.tables["orders"].equals(plain.tables["orders"])


def test_live_takes_the_word_and_says_that_it_does_not_count(tmp_path, saved):
    from photontest.live_check import read_script

    book = read_script(_script(tmp_path))
    assert "LongHistory counts in tests only: live decides on real prices alone." in book.decided(None)
    assert not any("LongHistory" in line for line in read_script(_script(tmp_path, "")).decided(None))


@pytest.mark.parametrize("old, new, message", [
    ("LongHistory: True", "LongHistory: Yes", "LongHistory must be True or False"),
    ("DataSource: Yahoo\n    IncludeList: TQQQ, QQQ", "CSVFile: a.csv", "LongHistory needs DataSource: Yahoo")])
def test_a_wrong_line_is_refused(tmp_path, old, new, message):
    (tmp_path / "a.csv").write_text("Date,Symbol,Open,High,Low,Close,Volume\n2020-01-02,A,1,1,1,1,1\n")
    path = _script(tmp_path)
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(RtsRefusal, match=message):
        _run(path)


def test_every_fund_is_close_enough_and_in_the_guide():
    guide = (Path(__file__).parents[1] / "docs/RTS_LANGUAGE.md").read_text(encoding="utf-8")
    listed = guide.split("#### Simulated history (PhotonTest)")[1].split("- **How a 3x day is made")[0]
    for name, fund in FUNDS.items():
        times = max(abs(fund.times), 1)
        assert abs(fund.a_year) <= 1.05 * times and abs(fund.worst) <= 12 * times, name
        assert max(fund.daily, fund.monthly) >= 0.95 or not fund.times, name
        assert name in listed.replace(",", " ").replace(";", " ").split(), name


def test_a_frame_without_the_simulated_days_says_nothing(saved):
    panel = data_module.load_saved_yahoo(["TQQQ"], long_history=True)
    assert simulated_history(panel) and simulated_history(panel.loc["2020-06-01":]) is None


def test_check_lists_the_word_as_a_photontest_addition(tmp_path, saved):
    found, used, _ = check_rts_with_additions(_script(tmp_path), realtest=True)
    assert "LongHistory is a PhotonTest addition; RealTest will refuse it" in [item.message for item in found]
    assert [row.name for row, _ in used] == ["LongHistory", "AccountType: Cash"]


@needs_rust
def test_long_history_idle_cash_and_tax_rates_in_one_script(tmp_path, saved):
    """Each number stands with its own days: what is on real prices alone, what is of the whole test."""
    from photontest.live_check import read_script
    from photontest.metrics.risk_metrics import RiskMetrics
    from photontest.metrics.calculator import MetricsCalculator
    from photontest.research.result_slicing import slice_economic_result
    from photontest.rts_expand import expand_rts

    path = _script(tmp_path)
    path.write_text(path.read_text().replace("Settings:\n", "Settings:\n    IdleCash: TBill\n    TaxRates: 37, 20\n"))
    result = _run(path)
    report, row = build_report(result.results), result.results[-1]
    real, lines = report["simulated"]["real"], report_lines(report)
    # The Sharpe on real prices is of those days; interest and the Sharpe above it are of the whole test and stay out of there.
    first = [str(day)[:10] for day in row["bar_dates"]].index("2020-06-01")
    days = slice_economic_result(row, start=first, stop=len(row["bar_dates"]))
    assert real["sharpe"] == pytest.approx(RiskMetrics(MetricsCalculator(days)).calculate()["Sharpe"])
    assert report["book"]["interest"] == pytest.approx(row["account_interest_curve"][-1]) and report["book"]["interest"] > 0
    assert not {"interest", "sharpe_above_interest", "after_tax"} & set(real)
    assert "nterest" not in next(line for line in lines if line.startswith("on real prices alone"))
    # After tax is of the whole test, and says so.
    assert report["after_tax"]["dates"][0] == "2019-01-03"
    assert any(line.startswith("after tax (37% and 20%, simulated days included): ") for line in lines)
    files = write_result_files(report, result.results, tmp_path / "out", page={"title": "t", "script": "", "core": "rust", "data": ""})
    page = Path(files["report"]).read_text(encoding="utf-8")
    assert "These numbers are of the whole test, simulated days included." in page and page.count('class="simulated"') == 2

    found, used, _ = check_rts_with_additions(path)
    assert not [line for line in found if line.severity == "error"]
    assert {"LongHistory", "IdleCash", "TaxRates"} <= {item.name for item, _ in used}
    refused, *_ = check_rts_with_additions(path, realtest=True)
    assert all(any(word in line.message for line in refused if line.severity == "error") for word in ("LongHistory", "IdleCash", "TaxRates"))
    marked = expand_rts(path)
    assert all(f"// not RealTest: {word} (PhotonTest engine feature)" in marked for word in ("LongHistory", "IdleCash", "TaxRates"))
    said = read_script(path).decided(None)  # live takes all three and says that they do not count
    assert all(any(line.startswith(f"{word} counts in tests only") for line in said) for word in ("LongHistory", "IdleCash", "TaxRates"))
    sheet = _run(path, mode="orders", output_dir=tmp_path / "a")
    plain = _run(_script(tmp_path, ""), mode="orders", output_dir=tmp_path / "b")
    assert sheet.tables["orders"].equals(plain.tables["orders"])


@needs_rust
def test_signal_says_what_is_simulated(tmp_path, saved, capsys):
    from photontest.research.signal_report import main

    page = tmp_path / "out" / "signal.html"
    assert main([str(_script(tmp_path)), "--output", str(page.parent)]) == 0
    said = "Simulated history, not real prices: TQQQ through 2020-05-29"
    assert said in capsys.readouterr().out and said in page.read_text()
    assert main([str(_script(tmp_path, ""))]) == 0 and "Simulated" not in capsys.readouterr().out
