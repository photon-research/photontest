"""A trade file beside a run: each file here is made from a known run and changed in one known way, so the first difference and its
cause are known. A cause that is not there must not be named."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest.cli import main

SCRIPT = """Settings:
    BarSize: Daily
    StartDate: 2024-01-02
    EndDate: Latest
    AccountSize: 100000
Strategy: Dips
    Side: Long
    EntrySetup: C < C[1]
    SetupScore: C
    ExitRule: BarsHeld >= 3
    QtyType: Percent
    Quantity: 30
    MaxPositions: 3
"""
SECOND = SCRIPT[SCRIPT.index("Strategy:"):].replace("Dips", "Rises").replace("C < C[1]", "C > C[1]")
SYMBOLS = ("AAA", "BBB", "CCC", "BRK B")


def prices(ends=None):
    days = pd.bdate_range("2024-01-02", periods=160)
    noise = np.random.default_rng(5)
    parts = []
    for symbol in SYMBOLS:
        close = 40 * np.exp(noise.normal(0, 0.015, len(days)).cumsum())
        start = close * np.exp(noise.normal(0, 0.01, len(days)))
        parts.append(pd.DataFrame({"Date": days, "Symbol": symbol, "Open": start, "High": np.maximum(start, close) * 1.002,
                                   "Low": np.minimum(start, close) * 0.998, "Close": close, "Volume": 1e6}))
    table = pd.concat(parts)
    return table if ends is None else table[(table["Symbol"] != "CCC") | (table["Date"] <= ends)]


@pytest.fixture(scope="module")
def book(tmp_path_factory):
    folder = tmp_path_factory.mktemp("compare")

    def run(name, script=SCRIPT, **changes):
        prices(**changes).to_csv(folder / f"{name}.csv", index=False)
        (folder / f"{name}.rts").write_text(script)
        result = pt.run_rts(folder / f"{name}.rts", data=str(folder / f"{name}.csv"), trial_log=False, engine_options={"core": "rust_only"})
        table = prices(**changes).rename(columns={"Date": "date", "Symbol": "symbol", "Open": "O", "Close": "C"}).set_index(["date", "symbol"])
        return result, table

    run.folder = folder
    run.full = run("full")
    run.trades = pt.trades_frame(run.full[0].results).reset_index(drop=True)
    return run


@pytest.fixture
def realtest(book, tmp_path):
    """Compare a list in RealTest's own columns with a run (the full one unless given)."""
    def compare(trades, against=None, extra=(), days="%m/%d/%y"):
        still_open = trades["exit_kind"].isin(["end_of_data", "eod", "data_ended"])
        money = trades["pnl"].map(lambda value: f"${value:,.2f}" if value >= 0 else f"(${-value:,.2f})")
        table = pd.DataFrame({
            "Trade": range(len(trades)), "Strategy": trades.get("strategy", "Dips"), "Symbol": trades["symbol"], "Side": "Long",
            "DateIn": trades["entry_date"].dt.strftime(days), "TimeIn": "open", "QtyIn": trades["shares"].map("{:g}".format),
            "PriceIn": trades["entry_price"].map("{:.4f}".format), "DateOut": trades["exit_date"].dt.strftime(days), "TimeOut": "open",
            "QtyOut": trades["shares"].map("{:g}".format), "PriceOut": trades["exit_price"].map("{:.4f}".format),
            "Reason": np.where(still_open, "end of test", "exit rule"), "Profit": money})
        pd.concat([table, pd.DataFrame(list(extra))]).to_csv(tmp_path / "trades.csv", index=False)
        result, data = against or book.full
        return pt.compare_trades(result, tmp_path / "trades.csv", data=data)
    return compare


def as_orders(trades):
    """Every order of the trades: what a broker's list holds."""
    closed = trades[~trades["exit_kind"].isin(["end_of_data", "eod", "data_ended"])]
    legs = [pd.DataFrame({"day": part[f"{leg}_date"], "symbol": part["symbol"], "side": side, "qty": part["shares"], "price": part[f"{leg}_price"]})
            for part, leg, side in ((trades, "entry", "buy"), (closed, "exit", "sell"))]
    return pd.concat(legs).sort_values("day", kind="stable").reset_index(drop=True)


@pytest.fixture
def broker(book, tmp_path):
    """Compare a list in the columns of Alpaca's account activities with the full run."""
    def compare(orders, hours="14:30:00Z", more=()):
        table = orders.assign(activity_type="FILL", transaction_time=orders["day"].dt.strftime("%Y-%m-%d") + "T" + hours).drop(columns="day")
        pd.concat([table, pd.DataFrame(list(more))]).to_csv(tmp_path / "activities.csv")
        return pt.compare_trades(book.full[0], tmp_path / "activities.csv", data=book.full[1])
    return compare


def test_the_same_trades(book, realtest):
    skip = {"Strategy": "Dips", "Symbol": "AAA", "Side": "Skip Long", "DateIn": "01/05/24", "QtyIn": "5", "PriceIn": "1", "DateOut": "n/a",
            "PriceOut": "n/a", "Reason": "max positions", "Profit": "$0.00"}
    bench = {**skip, "Strategy": "Bench", "Side": "Long", "DateOut": "01/09/24", "PriceOut": "2"}
    answer = realtest(book.trades, extra=[skip, bench])
    assert answer.first is None and answer.line.startswith("The same trades. All ") and answer.line.endswith("agree in day, shares and price.")
    assert "Left out: Bench of the file, not a strategy of your run." in answer.notes
    assert realtest(book.trades, days="%d/%m/%y").first is None  # the day first: the reading that hits the run's days


def test_a_symbol_whose_prices_end(book, realtest):
    short = book("short", ends="2024-01-31")
    answer = realtest(book.trades, against=short)
    row = answer.orders.iloc[answer.first]
    assert row["symbol"] == "CCC" and np.isnan(row["shares_r"]) and row["day"] == pd.Timestamp("2024-02-02")
    assert "CCC, your run does not. Your prices for CCC end on 31 Jan 2024." in answer.line


def test_other_prices_and_one_order_a_day_later(book, realtest):
    trades = book.trades.assign(entry_price=book.trades["entry_price"] * 1.0033, exit_price=book.trades["exit_price"] * 1.0033)
    assert realtest(trades).first is None
    at = 20
    symbol, day = trades.loc[at, ["symbol", "entry_date"]]
    trades.loc[at, "entry_date"] += pd.offsets.BDay()
    answer = realtest(trades)
    assert answer.line.startswith(f"The same until {day.day} {day:%b %Y}: your run buys {symbol} that day, the file a day later. I cannot tell why.")
    assert any("another split or dividend adjustment" in note and "0.33% higher" in note for note in answer.notes)


def test_other_sizes_from_the_third_week_in_a_brokers_list(book, broker):
    start = pd.Timestamp("2024-01-16")
    larger = as_orders(book.trades.assign(shares=book.trades["shares"] * np.where(book.trades["entry_date"] >= start, 1.5, 1)))
    third = larger["qty"] // 3
    pieces = pd.concat([larger.assign(qty=third), larger.assign(qty=larger["qty"] - third)])
    pieces["price"] *= 1 + np.where(pieces["side"] == "buy", 1, -1) * 3e-4
    answer = broker(pieces, more=[{"activity_type": "DIV", "symbol": "AAA"}, {"activity_type": "FILL", "symbol": "ZZZ", "side": "buy", "qty": 1,
                                                                             "price": 5, "transaction_time": "2024-02-01T15:00:00Z"}])
    row = answer.orders.iloc[answer.first]
    assert row["day"] >= start and row["shares_f"] == 1.5 * row["shares_r"]
    assert "from there on are 1.5 times as large" in answer.line and answer.line.startswith("The same until")
    assert "Left out: 1 fill in ZZZ, which your run never trades." in answer.notes and "The file's fills are 3.0 bp worse than the run's on average." in answer.notes


def test_a_split_between_the_purchase_and_the_sale(book, broker):
    orders = as_orders(book.trades)
    trade = book.trades[book.trades["symbol"] == "AAA"].iloc[5]
    before = (orders["symbol"] == "AAA") & (orders["day"] < trade["exit_date"])
    assert trade["entry_date"] < trade["exit_date"]
    orders.loc[before, "price"] *= 4
    orders.loc[before, "qty"] /= 4
    answer = broker(orders)
    assert answer.first is None and any("AAA up to 4 times yours" in note for note in answer.notes)


def test_an_evening_fill_belongs_to_the_session_in_new_york(book, broker):
    orders = as_orders(book.trades)
    assert broker(orders.assign(day=orders["day"] + pd.Timedelta(days=1)), hours="00:40:00Z").first is None


def test_a_file_that_begins_while_the_run_holds_something(book, broker):
    orders = as_orders(book.trades)
    held = book.trades[(book.trades["entry_date"] < "2024-03-01") & (book.trades["exit_date"] > "2024-03-01")]
    assert len(held)
    answer = broker(orders[orders["day"] >= "2024-03-01"])
    assert answer.first is None and "closing older positions left out" in answer.notes[-1] and "before the file begins" in answer.notes[-1]


def test_a_row_that_cannot_be_read_is_never_the_same(book, broker):
    orders = as_orders(book.trades)
    double = orders.iloc[[0]].assign(price=np.nan)
    answer = broker(pd.concat([orders, double]))
    assert answer.first is None and answer.line.startswith("No difference in the ") and answer.notes[0] == "1 row of the file could not be read (no price: 1)."


@pytest.mark.parametrize("seed", range(3))
def test_chance_is_no_cause(book, realtest, broker, seed):
    chance, trades = np.random.default_rng(seed), book.trades
    sizes = broker(as_orders(trades.assign(shares=(trades["shares"] * chance.uniform(0.5, 1.6, len(trades))).round())))
    assert sizes.line.endswith("I cannot tell why.") or "I cannot tell why. " in sizes.line
    moved = realtest(trades.assign(entry_price=trades["entry_price"] * (1 + chance.normal(0, 0.004, len(trades)))))
    assert "I cannot tell why." in moved.line
    orders = as_orders(trades)
    late = int(chance.integers(0, len(orders)))
    missing = broker(orders.drop(index=late))
    assert missing.orders.iloc[missing.first]["day"] == orders.loc[late, "day"] and "I cannot tell why." in missing.line
    gone = int(chance.integers(0, len(trades)))
    lost = realtest(trades.drop(index=gone))
    row = lost.orders.iloc[lost.first]
    assert (row["symbol"], row["day"]) == tuple(trades.loc[gone, ["symbol", "entry_date"]]) and "I cannot tell why." in lost.line


def test_costs_slippage_and_the_point_of_the_day(book, realtest):
    trades = book.trades
    costs = realtest(trades.assign(pnl=trades["pnl"] - 2))
    assert "closes with $2.00 less at the same shares and prices" in costs.line and "other costs." in costs.line
    slipped = realtest(trades.assign(entry_price=trades["entry_price"] * 1.0005, exit_price=trades["exit_price"] * 0.9995))
    assert "The file's fills are 5.0 bp worse, buys and sells alike: other slippage." in slipped.line
    close = book.full[1]["C"]
    late = trades.assign(entry_price=close.reindex(pd.MultiIndex.from_frame(trades[["entry_date", "symbol"]])).to_numpy())
    assert "The file trades at the close, your run at the open." in realtest(late).line


def test_later_sizes_follow_the_account(book, realtest):
    cheap = book("costly", SCRIPT + "    Commission: 0.02 * Shares\n")
    answer = realtest(book.trades, against=cheap)
    assert "other costs" in answer.line and answer.line.endswith("Later sizes differ because the accounts do.")


def test_the_reason_why_realtest_skipped_a_trade(book, realtest):
    trade = book.trades.iloc[30]
    skip = {"Strategy": "Dips", "Symbol": trade["symbol"], "Side": "Skip Long", "DateIn": f"{trade['entry_date']:%m/%d/%y}", "QtyIn": "5", "PriceIn": "1",
            "DateOut": "n/a", "PriceOut": "n/a", "Reason": "max exposure", "Profit": "$0.00"}
    assert "the file does not. RealTest skipped it: max exposure." in realtest(book.trades.drop(index=30), extra=[skip]).line


def test_two_strategies_in_one_symbol_are_compared_as_a_sum(book, tmp_path):
    result, data = book("two", SCRIPT.replace("Quantity: 30", "Quantity: 10") + SECOND.replace("Quantity: 30", "Quantity: 10"))
    orders = as_orders(pt.trades_frame(result.results)).rename(columns={"day": "Date", "qty": "Shares"})
    for table, start in ((orders, "The same trades."), (orders.drop(index=40), "The same until")):
        table.to_csv(tmp_path / "all.csv", index=False)
        answer = pt.compare_trades(result, tmp_path / "all.csv", data=data)
        assert answer.line.startswith(start) and "and the file names none of them: only their sum was compared." in answer.line


def test_the_command_reads_our_own_list_and_refuses_what_it_does_not_know(book, tmp_path, capsys):
    result, data = book.full
    pt.write_report(result, tmp_path / "report")
    against = ["--against", str(book.folder / "full.rts"), "--data", str(book.folder / "full.csv")]
    assert main(["import-trades", str(tmp_path / "report" / "trades.csv"), *against]) == 0
    assert capsys.readouterr().out.startswith("The same trades. All ")
    assert main(["import-trades", str(tmp_path / "report" / "trades.csv"), *against, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["first"] is None
    (tmp_path / "odd.csv").write_text("Date,Ticker,Amount\n2024-01-05,AAA,3\n")
    assert main(["import-trades", str(tmp_path / "odd.csv"), *against]) == 2
    said = capsys.readouterr().err
    assert "I found the columns Date, Ticker, Amount; missing: buy or sell, the number of shares, a price." in said and "not yet IBKR's files" in said
    (tmp_path / "text.csv").write_text("a,b\n1,2,3\n4,5,6,7\n")
    assert main(["import-trades", str(tmp_path / "text.csv"), *against]) == 2
    assert "no plain table" in capsys.readouterr().err
    (tmp_path / "early.csv").write_text("Date,Symbol,Side,Shares,Price\n1999-01-05,AAA,buy,3,1\n")
    with pytest.raises(ValueError, match="Nothing to compare"):
        pt.compare_trades(result, tmp_path / "early.csv", data=data)
