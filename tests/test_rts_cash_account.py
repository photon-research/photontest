"""``AccountType: Cash`` (PhotonTest addition): the account never borrows to buy, on both cores, in -test, -optimize and
-check. A buy that needs more than the cash is cut to it; ``AccountType: Margin`` and no line keep borrowing."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest.cli import main
from photontest.realtest_execution import run_rts

CORES = [pytest.param({"core": "rust_only"}, id="rust"), pytest.param({"core": "python", "bar_core": "off"}, id="python")]


def _script(tmp_path, account: str, *strategies: str, parameters: str = "", bars: dict | None = None):
    """Three symbols that open and close at 100, but for ``bars`` ({(day number, symbol): price}), and 100,000 to trade."""
    days = pd.bdate_range("2024-01-02", periods=12)
    rows = [f"{day:%Y-%m-%d},{symbol},{price},{price + 1},{price - 1},{price},100000"
            for number, day in enumerate(days, 1) for symbol in ("AAA", "BBB", "CCC")
            for price in [(bars or {}).get((number, symbol), 100)]]
    (tmp_path / "bars.csv").write_text("Date,Symbol,Open,High,Low,Close,Volume\n" + "\n".join(rows) + "\n")
    path = tmp_path / "case.rts"
    path.write_text("Import:\n    DataSource: CSV\n    CSVFile: bars.csv\n"
                    "    CSVFields: Date, Symbol, Open, High, Low, Close, Volume\n"
                    f"Settings:\n    AccountSize: 100000\n    BarSize: Daily\n    StartDate: Earliest\n    EndDate: Latest\n"
                    f"    {account}\n{parameters}" + "".join(strategies))
    return path


def _buy(symbol: str, quantity: object = 700, *, bar: int = 3, hold: int = 3, more: str = "") -> str:
    return (f"Strategy: S{symbol}\n    Side: Long\n    EntrySetup: Symbol = ${symbol} and BarNum = {bar}\n"
            f"    ExitRule: BarsHeld >= {hold}\n    EntryTime: NextOpen\n    ExitTime: NextOpen\n    Quantity: {quantity}\n"
            f"    QtyType: Shares\n{more}")


def _bought(path, options) -> dict[str, float]:
    trades = [trade for result in run_rts(path, engine_options=options).results for trade in result.get("trades") or ()]
    return {trade["symbol"]: float(trade["shares"]) for trade in trades}


@pytest.mark.parametrize("options", CORES)
def test_two_buys_share_the_cash_and_a_third_is_dropped(tmp_path, options):
    buys = _buy("AAA"), _buy("BBB", more="    Reduce: False\n"), _buy("CCC", 100)
    assert _bought(_script(tmp_path, "AccountType: Cash", *buys), options) == {"AAA": 700, "BBB": 300}
    for account in ("AccountType: Margin", ""):
        assert _bought(_script(tmp_path, account, *buys), options) == {"AAA": 700, "BBB": 700, "CCC": 100}


@pytest.mark.parametrize("options", CORES)
def test_the_cut_counts_the_fill_price_and_the_commission(tmp_path, options):
    gap = {(day, "AAA"): 110 for day in range(4, 13)}
    path = _script(tmp_path, "AccountType: Cash", _buy("AAA", 1000, more="    Commission: 50\n"), bars=gap)
    assert _bought(path, options) == {"AAA": 908}  # 908 x 110 + 50 is within 100,000; 909 are not


@pytest.mark.parametrize("options", CORES)
def test_a_sale_pays_for_a_buy_at_the_same_open(tmp_path, options):
    path = _script(tmp_path, "AccountType: Cash", _buy("AAA", 1000, bar=2, hold=2), _buy("BBB", 1000, bar=4))
    assert _bought(path, options) == {"AAA": 1000, "BBB": 1000}


def test_optimize_runs_every_value_on_the_cash_account(tmp_path):
    rising = {(day, "AAA"): 100 + day for day in range(5, 13)}
    profits = {}
    for account in ("Cash", "Margin"):
        path = _script(tmp_path, f"AccountType: {account}", _buy("AAA", "Qty"), parameters="Parameters:\n    Qty: 1000, 2000\n",
                       bars=rising)
        assert main(["-optimize", str(path), "--core", "rust_only", "--output", str(tmp_path / account)]) == 0
        trials = pd.read_csv(tmp_path / account / "trials.csv")
        profits[account] = dict(zip(trials["Qty"], trials["net_profit"]))
    assert profits["Cash"][2000] == profits["Cash"][1000] == profits["Margin"][1000] > 0
    assert profits["Margin"][2000] == pytest.approx(2 * profits["Margin"][1000])


def test_check_accepts_it_and_names_it_as_an_addition(tmp_path, capsys):
    path = _script(tmp_path, "AccountType: Cash", _buy("AAA"))
    assert main(["-check", str(path)]) == 0
    assert "AccountType: Cash" in capsys.readouterr().out
    assert main(["-check", str(path), "--realtest"]) != 0
    assert main(["-check", str(_script(tmp_path, "AccountType: Margin", _buy("AAA"))), "--realtest"]) == 0
