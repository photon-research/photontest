"""An account in one currency with stocks quoted in others: every number here is worked out by hand from the prices, the
shares and the rates. Prices stay local; money is converted at the rate of its moment: the bar before's until the
close, the bar's own at the close and for its marks."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.data_sources import rates as rates_module
from photontest.engine.run import run_backtest
from photontest.metrics.trade_metrics import TradeMetrics, closed_trades, currency_profit, traded_and_paid

core = pytest.importorskip("photon_rust_core")

DAYS = pd.bdate_range("2026-01-05", periods=10)
USD = [1.10, 1.10, 1.12, 1.15, 1.15, 1.20, 1.18, 1.18, 1.25, 1.25]  # dollars for one euro
A = [100, 100, 102, 104, 103, 110, 108, 112, 111, 115.]  # New York
B = [50, 51, 50, 52, 53, 52, 54, 55, 54, 56.]  # Frankfurt
R = [1 / x for x in USD]
CASH = 100_000.0


@pytest.fixture(autouse=True)
def table(monkeypatch):
    frame = pd.DataFrame({"USD": USD, "GBP": [0.8] * 10, "JPY": [160.0] * 10}, index=DAYS)
    monkeypatch.setattr(rates_module, "ecb_rates", lambda through=None: frame)
    return frame


def panel(closes, days=DAYS, low=.5, **columns):
    parts = []
    for symbol, close in closes.items():
        close = pd.Series(close, days[:len(close)], dtype=float).dropna()
        open_ = close.shift(1).fillna(close.iloc[0])
        part = pd.DataFrame({"O": open_, "H": np.maximum(open_, close) + .5, "L": np.minimum(open_, close) - low, "C": close, "V": 1e6})
        for name, values in columns.items():
            part[name] = pd.Series(values.get(symbol, 0.0), days).reindex(part.index)
        parts.append(part.assign(symbol=symbol).rename_axis("date").set_index("symbol", append=True))
    return pd.concat(parts).sort_index()


def strategy(**fields):
    return AdvancedStrategy(**{"name": "S", "side": "long", "entry_setup": "BarNum = 2", "exit_rule": "BarsHeld >= 4",
                               "qty_type": "percent", "quantity": .4, "max_positions": 4, **fields})


def run(strategies, data, currencies={"A": "USD", "B": "EUR"}, **options):
    """The result row of the account and its closed trades; the account always equals the start and their profits."""
    options = {"timeframe": "1d", "core": "rust_only", "selector_mode": "realtest", "allocator_mode": "realtest",
               "fee_model": "commission", "qty_round_step": 1, "liquidate_on_end": True, "return_portfolio": True, "currency": "EUR",
               "instrument_metadata_by_symbol": {name: {"price_currency": code} for name, code in currencies.items()}, **options}
    rows = run_backtest(strategies, data, CASH, options)
    book = rows[-1] if isinstance(rows, list) else rows
    trades = closed_trades(book)
    if "account_interest_model" not in options:
        assert book["equity_curve"][-1] == pytest.approx(CASH + sum(trade["pnl"] for trade in trades), abs=1e-6)
    return book, trades


def test_hand_case_every_day():
    book, (a, b) = run([strategy()], panel({"A": A, "B": B}))
    cash = CASH - 440 * 100 * R[1] - 784 * 51
    held = [cash + 440 * A[i] * R[i] + 784 * B[i] for i in (2, 3, 4, 5)]
    end = CASH + 440 * (110 * R[5] - 100 * R[1]) + 784
    assert book["equity_curve"] == pytest.approx([CASH, CASH, *held, end, end, end, end])
    assert (a["shares"], b["shares"]) == (440, 784)
    assert a["pnl"] == pytest.approx(440 * (110 * R[5] - 100 * R[1])) and b["pnl"] == pytest.approx(784)
    assert a["gross_pnl"] == pytest.approx(a["pnl"])
    assert (a["entry_rate"], a["exit_rate"]) == pytest.approx((R[1], R[5]))
    assert currency_profit([a]) == pytest.approx(440 * 100 * (R[5] - R[1])) and currency_profit([b]) == 0


def test_stop_inside_the_bar_is_local_and_paid_at_the_rate_before():
    # filled at 100, the stop at 98; the day after next opens at 102 and falls through it
    closes = [100, 100, 102, 97, 96, 95, 95, 95, 95, 95.]
    _, [trade] = run([strategy(exit_stop="FillPrice * 0.98")], panel({"A": closes}))
    assert trade["exit_kind"] == "stop" and trade["exit_price"] == pytest.approx(98)
    assert trade["pnl"] == pytest.approx(trade["shares"] * (98 * R[2] - 100 * R[1]))


def test_half_sold_at_another_rate():
    _, trades = run([strategy(exit_rule="BarsHeld >= 2", exit_qty="if(BarsHeld < 4, 0.5, 1)", quantity=.4)], panel({"A": A}))
    first, rest = trades[0], trades[-1]
    assert first["shares"] == 220 and sum(trade["shares"] for trade in trades) == 440
    row = int(first["exit_date"])
    assert first["pnl"] == pytest.approx(220 * (first["exit_price"] * R[row - 1] - 100 * R[1]))
    row = int(rest["exit_date"])
    assert rest["entry_rate"] == pytest.approx(R[1])
    assert rest["pnl"] == pytest.approx(rest["shares"] * (rest["exit_price"] * R[row - 1] - 100 * R[1]))


def test_an_add_costs_what_both_payments_cost():
    # 440 at 100 on day 2, 440 more at the close of day 3 (104, that day's rate)
    book, [trade] = run([strategy(entry_setup="BarNum >= 2 and BarNum <= 3", qty_type="shares", quantity=440,
                                  allow_pyramid=True, max_pyramid=1)], panel({"A": A}))
    paid = 440 * 100 * R[1] + 440 * 104 * R[3]
    assert trade["shares"] == 880 and trade["entry_value"] == pytest.approx(paid)
    assert trade["entry_price"] == pytest.approx(102)
    assert trade["pnl"] == pytest.approx(880 * trade["exit_price"] * trade["exit_rate"] - paid)
    assert book["equity_curve"][3] == pytest.approx(CASH + 880 * 104 * R[3] - paid)


def test_short_and_its_interest():
    options = {"account_interest_model": "balances_v1", "short_borrow_interest_rate_annual": .10}
    book, [trade] = run([strategy(side="short")], panel({"A": A}), **options)
    plain, [same] = run([strategy(side="short")], panel({"A": A}))
    sold = 440 * 100 * R[1]
    assert same["pnl"] == pytest.approx(sold - 440 * 110 * R[5]) and currency_profit([same]) == pytest.approx(-440 * 100 * (R[5] - R[1]))
    # the sale's money owes 10 % a year for the nights of 01-07 to 01-13: six days
    assert plain["equity_curve"][-1] - book["equity_curve"][-1] == pytest.approx(sold * .10 * 6 / 365.25, rel=.02)


def test_dividend_at_the_rate_of_the_day_before():
    data = panel({"A": A}, dividend={"A": [0, 0, 0, 0, 2.0, 0, 0, 0, 0, 0]})
    options = {"corporate_action_policy": "raw_with_separate_actions", "dividend_policy": "separate_cash_actions"}
    book, [trade] = run([strategy()], data, **options)
    assert trade["dividends"] == pytest.approx(440 * 2 * R[3])
    assert trade["pnl"] == pytest.approx(440 * (110 * R[5] - 100 * R[1]) + 440 * 2 * R[3])


def test_pence_and_yen():
    money = {"L": "GBp", "T": "JPY"}
    _, trades = run([strategy(quantity=.2)], panel({"L": [250.] * 10, "T": [1600.] * 10}), money)
    shares = {trade["symbol"]: trade["shares"] for trade in trades}
    assert shares == {"L": int(20_000 / (250 / 100 / .8)), "T": 20_000 / (1600 / 160)}
    assert [trade["pnl"] for trade in trades] == pytest.approx([0, 0], abs=1e-9)


def test_commission_in_either_money_and_the_cost_of_the_change():
    fee = {"commission": "Max(1, 0.01 * Shares)", "qty_type": "shares", "quantity": 440}
    _, [local] = run([strategy(**fee)], panel({"A": A}))
    assert local["entry_commission"] == pytest.approx(4.4 * R[1]) and local["exit_commission"] == pytest.approx(4.4 * R[5])
    _, [ours] = run([strategy(**fee)], panel({"A": A}), comm_currency="account")
    assert ours["entry_commission"] == pytest.approx(4.4)
    _, (a, b) = run([strategy(qty_type="shares", quantity=100)], panel({"A": A, "B": B}), currency_cost_bps=3)
    assert a["entry_commission"] == pytest.approx(100 * 100 * R[1] * 3e-4) and b["direct_costs"] == 0


def test_rates_on_holidays_before_the_first_and_missing(table):
    late = table.drop(DAYS[[0, 1, 4]])
    rows, notes, sources = rates_module.account_rates("EUR", ["USD"], DAYS, {})
    assert rows[0] == pytest.approx(R) and not notes and sources == ["the European Central Bank"]
    rates_module.ecb_rates = lambda through=None: late
    rows, notes, sources = rates_module.account_rates("EUR", ["USD"], DAYS, {})
    assert rows[0][:5] == pytest.approx([R[2], R[2], R[2], R[3], R[3]])
    assert "before 2026-01-07" in notes[0]
    with pytest.raises(ValueError, match="No exchange rate for TWD"):
        run([strategy()], panel({"A": A}), {"A": "TWD"})
    with pytest.raises(ValueError, match="needs the currency of each symbol, and A have none"):
        run([strategy()], panel({"A": A}), {})


def test_the_scripts_own_pairs_come_first():
    book, trades = run([strategy(symbols=["A"])], panel({"A": A, "EURUSD": [2.0] * 10}, low=.001), {"A": "USD"})
    assert [trade["entry_rate"] for trade in trades] == [.5]


def test_two_markets_and_a_holiday():
    # Frankfurt is shut on day 3: B keeps its close, A trades and its rate moves
    closed = [*B[:3], np.nan, *B[4:]]
    book, trades = run([strategy()], panel({"A": A, "B": closed}))
    cash = CASH - 440 * 100 * R[1] - 784 * 51
    assert book["equity_curve"][3] == pytest.approx(cash + 440 * A[3] * R[3] + 784 * B[2])


def test_hourly_bars_use_the_rate_of_the_day_before():
    hours = pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in DAYS[1:7] for hour in range(15, 21)])
    data = panel({"A": [100.] * 36}, hours, low=.001)
    _, [trade] = run([strategy(entry_setup="BarNum = 14", exit_rule="BarsHeld >= 9", qty_type="shares", quantity=100)], data,
                     timeframe="1h", bars_per_session=6)
    assert (trade["entry_date"], trade["exit_date"]) == (14, 23)  # the third and the fourth day of the data
    assert trade["pnl"] == pytest.approx(100 * 100 * (R[3] - R[2]))


def test_ten_rows_without_a_bar_end_a_position():
    days = pd.bdate_range("2026-01-05", periods=30)
    closed = [50.0] * 8 + [np.nan] * 6 + [50.0] * 16
    hold = strategy(exit_rule="", symbols=["B"])
    _, trades = run([hold], panel({"A": [100.] * 30, "B": closed}, days))
    assert [trade["exit_kind"] for trade in trades] == ["eod"]
    _, trades = run([hold], panel({"A": [100.] * 30, "B": closed}, days), currency=None)
    assert "data_ended" in [trade["exit_kind"] for trade in trades]


# -- the five points of the outside review of the design

def test_close_order_is_sized_and_paid_at_the_rate_of_its_close():
    """Point 2: 10,000 euros at 100 dollars: the rate of that close counts, not the one of the day before."""
    _, [trade] = run([strategy(entry_time="this_close", entry_setup="BarNum = 6", qty_type="money", quantity=10_000,
                               exit_rule="BarsHeld >= 2", exit_time="this_close")], panel({"A": A}))
    assert trade["shares"] == int(10_000 / (110 * R[5])) and trade["entry_rate"] == pytest.approx(R[5])
    row = int(trade["exit_date"])
    assert trade["exit_rate"] == pytest.approx(R[row])


def test_order_decided_before_is_sized_with_that_rate_and_paid_at_the_fill():
    _, [trade] = run([strategy(entry_time="next_close", entry_setup="BarNum = 5", qty_type="money", quantity=10_000,
                               exit_rule="BarsHeld >= 2")], panel({"A": A}))
    assert trade["shares"] == int(10_000 / (103 * R[4])) and trade["entry_rate"] == pytest.approx(R[5])


def test_a_rule_at_the_close_sees_the_rate_of_the_row_before():
    """Point 1: no rule can trade on a rate published after it acts. The jump of the rate comes on day 5 (1.15 to 1.20)."""
    data = panel({"A": [100.] * 10}, low=.001)
    hold = dict(entry_setup="BarNum = 2", qty_type="shares", quantity=100)
    # the loss of the jump, 100 x 100 x (1/1.20 - 1/1.15): first seen by a rule that acts at the close of day 6
    _, [trade] = run([strategy(exit_rule="UnrealizedPnL < -400", exit_time="this_close", **hold)], data)
    assert int(trade["exit_date"]) == 6


@pytest.mark.parametrize("second, taken", [(9_080, True), (9_090, False)])
def test_group_limit_releases_what_was_reserved(second, taken):
    """Point 3: at the close a dead price order (9,000 euros) and the waiting close order give back what they reserved, then all close
    orders are taken again under the group's 10,000. A limit counts at the rate before, 1.15, and the orders are sized at 1.20: 500
    count as 500 x 1.20 / 1.15 = 521.74, so 9,478.26 are left, which is 9,083.33 at this close. A cent not given back would show."""
    common = dict(qty_type="money", symbols=["A"], exit_rule="")
    limit = strategy(name="Limit", entry_setup="BarNum = 5", entry_limit="90", **{**common, "quantity": 9_000})
    closes = [strategy(name=name, entry_setup="BarNum = 6", entry_time="this_close", **{**common, "quantity": quantity, "symbols": [symbol]})
              for name, symbol, quantity in (("First", "A", 500), ("Second", "C", second))]
    data = panel({"A": [100.] * 10, "C": [100.] * 10}, low=.001)
    _, trades = run([limit, *closes], data, {"A": "USD", "C": "USD"}, rt_group_caps=True, entry_order_days=0, qty_round_step=.001,
                    allow_multi_strategy_same_symbol=True, stats_groups=[{"name": "G", "strategies": "ALL", "max_invested": 10_000.0}])
    assert [trade["strategy"] for trade in trades] == ["First", "Second"][:1 + taken]


@pytest.mark.parametrize("rule", ["UnrealizedPnL > 0", "UnrealizedPct > 0", "OwnEquity > 100000"])
def test_open_profit_of_a_flat_price_is_the_currency(table, rule):
    """Point 4: the dollar rises from 1.18 to 1.00 on day 7; a flat holding is worth more, and the rule sees it."""
    table["USD"] = [1.2] * 7 + [1.0] * 3
    _, [trade] = run([strategy(exit_rule=rule, quantity=.4)], panel({"A": [100.] * 10}, low=.001))
    assert int(trade["exit_date"]) == 8 and trade["pnl"] > 0


def test_report_numbers_read_the_cores_money():
    """Point 5: size and return of a yen trade are in euros."""
    book, [trade] = run([strategy(qty_type="shares", quantity=100, exit_rule="BarsHeld >= 4")],
                        panel({"T": [1600, 1600, 1600, 1600, 1600, 1760, 1760, 1760, 1760, 1760.]}), {"T": "JPY"})
    assert trade["entry_value"] == pytest.approx(1000) and trade["exit_value"] == pytest.approx(1100)
    assert trade["pnl"] == pytest.approx(100)
    assert TradeMetrics._trade_pcts([trade]) == pytest.approx([10.0])
    assert traded_and_paid([trade])[0] == pytest.approx(2100)


def test_closed_trade_equity_of_a_script_leaves_out_the_open_currency_gain():
    """Point 5, MarkToMarket: False: the report's equity moves only when a trade closes, also when the rate moves."""
    from photontest.realtest_execution import _rts_closed_equity_reports

    books = {"dividends_requested": True}
    book, [trade] = run([strategy()], panel({"A": A}), _rts_output_capture=books)
    result = {**book, "strategy_name": "S", "trades": [{**trade, "symbol": "A"}]}
    config = {"strategies": [{"name": "S"}], "realtest_source": {"strategies": [{"name": "S", "fields": {"MarkToMarket": "False"}}]}}
    capture = {**books, "investment": np.zeros((10, 1, 2))}
    [report], capture = _rts_closed_equity_reports(config, panel({"A": A}), [result], capture, DAYS)
    assert report["equity_curve"] == pytest.approx([CASH] * 6 + [CASH + trade["pnl"]] * 4)
    assert capture["investment"][2:6, 0, 0] == pytest.approx([440 * 100 * R[1]] * 4)


def test_target_weights_in_two_currencies():
    """Case 9: half in each, rebalanced: fills, episodes, records and account agree."""
    weights = panel({"A": A, "B": B}, w={"A": [0, .5, .5, .5, .2, .2, .2, 0, 0, 0], "B": [0, .5, .5, .5, .5, .5, .5, 0, 0, 0]})
    book, _ = run([AdvancedStrategy(name="W", side="long", position_mode="target", entry_setup="", exit_rule="", quantity_expr="w",
                                    qty_type="weight", quantity=1.0, entry_time="next_open", exit_time="next_open")], weights)
    target = book["target"]
    first = [fill for fill in target["fills"] if fill["bar_index"] == 2]
    assert {f["symbol"]: f["signed_quantity"] for f in first} == {"A": int(50_000 / (100 * R[1])), "B": int(50_000 / 51)}
    cash, held, curve = CASH, {"A": 0, "B": 0}, []
    for i in range(10):
        for f in (f for f in target["fills"] if f["bar_index"] == i):
            rate = R[i - 1] if f["symbol"] == "A" else 1.0
            assert f["point_value"] == pytest.approx(rate)
            cash -= f["signed_quantity"] * f["execution_price"] * rate
            held[f["symbol"]] += f["signed_quantity"]
        curve.append(cash + held["A"] * A[i] * R[i] + held["B"] * B[i])
    assert book["equity_curve"] == pytest.approx(curve)
    assert sum(e["net_pnl"] for e in target["trade_episodes"]) == pytest.approx(curve[-1] - CASH)
    for e in target["trade_episodes"]:
        assert e["gross_pnl"] == pytest.approx(e["exit_value"] - e["entry_value"])


def test_target_weights_for_the_next_close_are_sized_with_the_rate_of_their_decision():
    """Decided on day 4 (103 dollars, 1.15), filled at the close of day 5 (110 dollars, 1.20)."""
    book, _ = run([AdvancedStrategy(name="W", side="long", position_mode="target", entry_setup="", exit_rule="", quantity_expr="w",
                                    qty_type="weight", quantity=1.0, entry_time="next_close", exit_time="next_close")],
                  panel({"A": A}, w={"A": [0, 0, 0, 0, .5, .5, .5, .5, .5, .5]}))
    fill = book["target"]["fills"][0]
    assert fill["bar_index"] == 5 and fill["signed_quantity"] == int(50_000 / (103 * R[4]))
    assert fill["point_value"] == pytest.approx(R[5])
    assert book["equity_curve"][5] == pytest.approx(CASH)


# -- scripts, reports and what is refused

def write_script(folder, settings="Currency: EUR", body="", **facts):
    import csv

    data = panel({"A": A, "B": B}).reset_index()[["symbol", "date", "O", "H", "L", "C", "V"]]
    data.columns = ["Symbol", "Date", "Open", "High", "Low", "Close", "Volume"]
    data.to_csv(folder / "bars.csv", index=False)
    with open(folder / "info.csv", "w", newline="") as stream:
        csv.writer(stream).writerows([["Symbol", "Currency"], *{"A": "USD", "B": "EUR", **facts}.items()])
    script = folder / "s.rts"
    script.write_text(f"""Import:
    DataSource: CSV
    CSVFile: bars.csv
    SymInfoFile: info.csv
    StartDate: Earliest
    EndDate: Latest
Settings:
    AccountSize: 100000
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
    {settings}
Strategy: Hold
    Side: Long
    EntrySetup: BarNum = 2
    ExitRule: BarsHeld >= 4
    Quantity: 40
    QtyType: Percent
{body}""")
    return script


def test_script_report_file_and_totals_agree(tmp_path):
    from photontest.cli_results import build_report, report_lines, write_result_files
    from photontest.realtest_execution import run_rts

    result = run_rts(write_script(tmp_path), engine_options={"core": "rust_only"})
    report = build_report(result.results)
    gain, change = 440 * (110 * R[5] - 100 * R[1]), 440 * 100 * (R[5] - R[1])
    assert report["book"]["net_profit"] == pytest.approx(gain + 784)
    assert f"The account counts in EUR. Exchange rates made {change:,.2f} of the closed trades' profit. Rates: the European Central Bank." in report_lines(report)
    assert not any("counted as dollars" in note for note in result.notes)
    files = write_result_files(report, result.results, tmp_path / "out", page={"title": "t", "script": "", "core": "rust", "data": "", "held": None})
    trades = pd.read_csv(files["trades"]).set_index("symbol")
    assert trades["pnl"].sum() == pytest.approx(gain + 784) and trades["fx_pnl"].sum() == pytest.approx(change)
    assert list(trades["currency"]) == ["USD", "EUR"] and trades.loc["A", "exit_rate"] == pytest.approx(R[5])
    assert "The account counts in EUR" in (tmp_path / "out" / "report.html").read_text()


def test_fxratio_sizes_shares_and_is_one_without_currency(tmp_path):
    from photontest.realtest_execution import run_rts

    body = "    QtyType: Shares\n    Quantity: 10000 / (C * FxRatio)\n"
    script = write_script(tmp_path)
    text = script.read_text().replace("    Quantity: 40\n    QtyType: Percent\n", body)
    script.write_text(text)
    shares = {t["symbol"]: t["shares"] for t in run_rts(script, engine_options={"core": "rust_only"}).results[0]["trades"]}
    assert shares == {"A": pytest.approx(int(10_000 / (100 * R[0]))), "B": int(10_000 / 51)}
    script.write_text(text.replace("    Currency: EUR\n", ""))
    shares = {t["symbol"]: t["shares"] for t in run_rts(script, engine_options={"core": "rust_only"}).results[0]["trades"]}
    assert shares == {"A": 100, "B": int(10_000 / 51)}


@pytest.mark.parametrize("settings, message", [
    ("Currency: Euro", "three letters"), ("CommCurrency: Account", "needs a Currency line"),
    ("Currency: EUR\n    CommCurrency: Dollar", "Instrument or Account"), ("Currency: EUR\n    CurrencyCost: cheap", "basis points")])
def test_words_are_checked(tmp_path, settings, message):
    from photontest.realtest_execution import run_rts

    with pytest.raises(ValueError, match=message):
        run_rts(write_script(tmp_path, settings), engine_options={"core": "rust_only"})


def test_symbol_file_keeps_pence_apart_from_pounds(tmp_path):
    from photontest.realtest_execution import run_rts

    result = run_rts(write_script(tmp_path, "Currency: EUR\n    CommCurrency: Account\n    CurrencyCost: 3", B="GBp"), engine_options={"core": "rust_only"})
    [trade] = [trade for trade in result.results[0]["trades"] if trade["symbol"] == "B"]
    assert trade["entry_rate"] == pytest.approx(1 / .8 / 100)
    assert trade["entry_commission"] == pytest.approx(trade["entry_value"] * 3e-4)


def test_same_close_across_markets_is_said():
    late = strategy(entry_time="this_close")
    book, _ = run([late], panel({"A": A, "B": B}))
    assert any("looks ahead" in event["message"] for event in book["warning_events"])
    book, _ = run([strategy()], panel({"A": A, "B": B}))
    assert not any("looks ahead" in event["message"] for event in book["warning_events"])


def test_yahoo_prices_in_several_currencies_are_said():
    from photontest.data import mixed_currency_note

    data = panel({"A": A, "B": B})
    data.attrs["symbol_currency"] = {"A": "USD", "B": "EUR"}
    assert "A (USD), B (EUR). Write Currency: USD" in mixed_currency_note(data)
    data.attrs["symbol_currency"] = {"A": "EUR", "B": "EUR"}
    assert mixed_currency_note(data) is None


def test_the_benchmark_is_in_the_accounts_money():
    from photontest.metrics.trade_metrics import in_account_money

    data = panel({"A": A, "B": B})
    book, _ = run([strategy()], data)
    closes = data["C"].xs("A", level="symbol").rename("A")
    assert list(in_account_money(closes, book["currency"])) == pytest.approx([x * r for x, r in zip(A, R)])


def test_a_core_without_currencies_refuses_by_name(monkeypatch):
    monkeypatch.delattr(core, "supports_currency")
    with pytest.raises(Exception, match="Settings Currency needs a newer Rust core build"):
        run([strategy()], panel({"A": A}))


# -- futures quoted in another currency: no principal changes money, only the gain and the costs

FUTURE = {"A": {"price_currency": "USD", "asset_class": "future", "point_value": 50.0}}


def test_a_futures_gain_is_changed_at_the_rate_of_the_day():
    book, [trade] = run([strategy(qty_type="shares", quantity=4)], panel({"A": A}), instrument_metadata_by_symbol=FUTURE)
    held = [CASH + 4 * 50 * (A[i] - 100) * R[i] for i in (2, 3, 4, 5)]
    end = CASH + 4 * 50 * 10 * R[5]
    assert book["equity_curve"] == pytest.approx([CASH, CASH, *held, end, end, end, end])
    assert trade["pnl"] == pytest.approx(4 * 50 * 10 * R[5]) == pytest.approx(trade["gross_pnl"]) and currency_profit([trade]) == 0


def test_a_flat_future_earns_nothing_from_the_rate():
    for side in ("long", "short"):
        rule = strategy(side=side, qty_type="shares", quantity=4, exit_rule="UnrealizedPnL != 0", commission="2 * Shares")
        book, [trade] = run([rule], panel({"A": [100.] * 10}, low=.001), instrument_metadata_by_symbol=FUTURE)
        assert trade["exit_kind"] == "eod" and trade["pnl"] == pytest.approx(-8 * (R[1] + R[9]))
        assert book["equity_curve"][1:9] == pytest.approx([CASH, *[CASH - 8 * R[1]] * 7])


def test_futures_parts_adds_stops_and_same_closes_keep_the_books():
    data = panel({"A": A, "B": B})
    facts = {**FUTURE, "B": {"price_currency": "EUR"}}
    for fields in (dict(exit_rule="BarsHeld >= 2", exit_qty="if(BarsHeld < 4, 0.5, 1)"),
                   dict(entry_setup="BarNum >= 2 and BarNum <= 3", allow_pyramid=True, max_pyramid=1), dict(exit_stop="FillPrice * 1.01", side="short"),
                   dict(entry_time="this_close", exit_time="this_close", exit_rule="BarsHeld >= 2", futures_margin="1000")):
        _, trades = run([strategy(qty_type="shares", quantity=4, **fields)], data, instrument_metadata_by_symbol=facts)
        future = [trade for trade in trades if trade["symbol"] == "A"]
        assert future and all(trade["pnl"] == pytest.approx(trade["shares"] * 50 * (trade["exit_price"] - trade["entry_price"])
                              * trade["exit_rate"] * (1 if trade["side"] == "long" else -1)) for trade in future)


def test_futures_in_target_weights_are_refused():
    weights = panel({"A": A}, w={"A": [.5] * 10})
    book = AdvancedStrategy(name="W", side="long", position_mode="target", entry_setup="", exit_rule="", quantity_expr="w",
                            qty_type="weight", quantity=1.0, entry_time="next_open", exit_time="next_open")
    with pytest.raises(ValueError, match="not supported in a strategy of target weights"):
        run([book], weights, instrument_metadata_by_symbol=FUTURE)


# -- a rate is out only after the closes of its day: no decision of that day may know it (outside review of the join)

def weights(**fields):
    return AdvancedStrategy(**{"name": "W", "side": "long", "position_mode": "target", "entry_setup": "", "exit_rule": "",
                               "qty_type": "shares", "quantity": 1.0, "entry_time": "this_close", "exit_time": "this_close", **fields})


@pytest.mark.parametrize("rule", ["if(Equity < 95000, 0, 500)", "if(FxRatio < 0.009, 0, 500)"])
def test_a_target_rule_at_the_close_sees_the_rate_before(table, rule):
    table["JPY"] = [100.] * 4 + [125.] * 6
    book, _ = run([weights(quantity_expr=rule)], panel({"T": [10_000.] * 10}), {"T": "JPY"})
    fills = book["target"]["fills"]
    assert [(fill["bar_index"], fill["signed_quantity"]) for fill in fills] == [(0, 500), (5, -500)]


def test_the_first_bar_sees_the_rate_of_the_day_before_it(table):
    table["USD"] = [1.0, 2.0] + [2.0] * 8  # the data begin on the second day
    data = panel({"A": A[1:]}, DAYS[1:])
    rule = strategy(entry_setup="FxRatio > 0.9 and BarNum = 1", entry_time="this_close", qty_type="money", quantity=10_000)
    _, [trade] = run([rule], data)
    assert trade["entry_date"] == 0 and trade["shares"] == 200 and trade["entry_rate"] == .5


LIMITS = {"account": {"max_invested": 95_000.0}, "group": {"stats_groups": [{"name": "G", "strategies": "ALL", "max_invested": 95_000.0}], "rt_group_caps": True},
          "sequential": {"max_invested": 95_000.0, "selector_mode": "sequential", "allocator_mode": "sequential"}}


@pytest.mark.parametrize("quantity, bought", [(40_000, True), (46_000, False)])
@pytest.mark.parametrize("limit", LIMITS)
def test_a_limit_at_the_close_counts_at_the_rate_before(table, limit, quantity, bought):
    """50,000 dollars held were 50,000 euros the day before (62,500 at this close): 40,000 more make 90,000 and fit under 95,000,
    46,000 make 96,000 and do not."""
    table["USD"] = [1.0] * 4 + [.8] * 6
    hold = strategy(name="Hold", qty_type="shares", quantity=500, exit_rule="", symbols=["A"], entry_setup="BarNum = 1")
    buy = strategy(name="Buy", qty_type="money", quantity=quantity, exit_rule="", symbols=["B"], entry_time="this_close", entry_setup="BarNum = 5")
    _, trades = run([hold, buy], panel({"A": [100.] * 10, "B": [50.] * 10}, low=.001), **LIMITS[limit])
    assert ("Buy" in [trade["strategy"] for trade in trades]) == bought


@pytest.mark.parametrize("rate", [1.0, .8])
@pytest.mark.parametrize("shares, second, bought", [(500, 30_000, True), (100, 86_000, False)])
@pytest.mark.parametrize("limit", LIMITS)
def test_two_buys_at_one_close_meet_the_limit_as_without_a_rate_change(table, limit, shares, second, bought, rate):
    """500 shares at 100 dollars and 30,000 euros: 50,000 (62,500 paid at the close) and 30,000 fit under 95,000. 10,000 and 86,000 do not."""
    table["USD"] = [1.0] * 4 + [rate] * 6
    first = strategy(name="First", qty_type="shares", quantity=shares, exit_rule="", symbols=["A"], entry_time="this_close", entry_setup="BarNum = 5")
    then = strategy(name="Then", qty_type="money", quantity=second, exit_rule="", symbols=["B"], entry_time="this_close", entry_setup="BarNum = 5")
    _, trades = run([first, then], panel({"A": [100.] * 10, "B": [50.] * 10}, low=.001), **LIMITS[limit])
    assert [trade["strategy"] for trade in trades] == ["First", "Then"][:1 + bought]
    assert trades[0]["entry_value"] == pytest.approx(shares * 100 / rate)


@pytest.mark.parametrize("quantity, bought", [(50_000, True), (56_000, False)])
def test_a_waiting_order_keeps_its_cash_at_the_rate_before(table, quantity, bought):
    """500 at 90 dollars wait: they hold 45,000 euros of 100,000 at the rate before this close, so 55,000 are free."""
    table["USD"] = [1.0] * 4 + [.8] * 6
    wait = strategy(name="Wait", qty_type="shares", quantity=500, symbols=["A"], entry_setup="BarNum = 3", entry_limit="90")
    buy = strategy(name="Buy", qty_type="money", quantity=quantity, exit_rule="", symbols=["B"], entry_time="this_close", entry_setup="BarNum = 5")
    _, trades = run([wait, buy], panel({"A": [100.] * 10, "B": [50.] * 10}, low=.001), entry_order_days=9, rt_group_caps=True,
                    stats_groups=[{"name": "G", "strategies": "ALL", "min_free_cash": 0.0}])
    assert [trade["strategy"] for trade in trades] == ["Buy"] * bought


def test_a_close_buy_spends_no_more_than_the_cash_at_its_own_rate(table):
    table["USD"] = [1.0] * 4 + [.8] * 6
    buy = strategy(qty_type="shares", quantity=1_000, exit_rule="", entry_time="this_close", entry_setup="BarNum = 5")
    book, [trade] = run([buy], panel({"A": [100.] * 10}, low=.001))
    assert trade["shares"] == 800 and min(book["equity_curve"]) >= CASH - 1e-6


@pytest.mark.parametrize("cap, held", [(.55, 500), (.45, 450)])
def test_target_limits_at_the_close_count_at_the_rate_before(table, cap, held):
    """500 shares at 100 dollars are half of the account at the rate before, whatever this close's rate."""
    table["USD"] = [1.0] * 4 + [.8] * 6
    book, _ = run([weights(quantity_expr="if(BarNum < 5, 0, 500)")], panel({"A": [100.] * 10}, low=.001), max_gross_exposure=cap,
                  exposure_mode="weight")
    assert book["target"]["fills"][0]["signed_quantity"] == held and book["target"]["fills"][0]["bar_index"] == 4


def test_worst_and_best_point_are_in_the_accounts_money(table):
    """100 shares bought and sold at 100 dollars: 10,000 euros paid, 8,000 back; inside a bar the rate of the bar before."""
    table["USD"] = [1.0] * 4 + [1.25] * 6
    from photontest.metrics.trade_metrics import trade_facts
    _, [trade] = run([strategy(qty_type="shares", quantity=100)], panel({"A": [100.] * 10}), track_excursions=True)
    facts = trade_facts(trade)
    assert trade["pnl"] == pytest.approx(-2_000)
    assert facts["worst_point"] == pytest.approx(100 * (99.5 * .8 - 100)) and facts["best_point"] == pytest.approx(50)


KINDS = {
    "unrealized": [dict(exit_rule="UnrealizedPnL > 2000", exit_time="this_close")],
    "own equity": [dict(exit_rule="OwnEquity > 102000", exit_time="this_close")],
    "account equity": [dict(symbols=["A"], exit_rule=""), dict(name="New", symbols=["C"], entry_time="this_close", entry_setup="BarNum = 7",
                                                               quantity_expr="if(AccountEquity > 102000, 0, 100)")],
    "cash after another close sale": [dict(name="First", symbols=["A"], exit_rule="BarNum = 7", exit_time="this_close"),
                                      dict(name="Second", symbols=["C"], exit_rule="Cash > 82000", exit_time="this_close")],
    "equity after another close sale": [dict(name="First", symbols=["A"], exit_rule="BarNum = 7", exit_time="this_close"),
                                        dict(name="Second", symbols=["C"], exit_rule="OwnEquity > 54000", exit_time="this_close")],
    "cash at a close fill": [dict(name="First", symbols=["A"], exit_rule="BarNum = 7", exit_time="this_close"),
                             dict(name="New", symbols=["C"], entry_time="this_close", entry_setup="BarNum = 7", entry_skip="Cash > 102000")],
    "a stop that reads the profit": [dict(exit_stop="if(UnrealizedPnL > 2000, 200, 1)")],
    "a skip that reads the exposure": [dict(symbols=["A"], exit_rule=""),
                                       dict(name="New", symbols=["C"], entry_time="this_close", entry_setup="BarNum = 7", setup_skip="NetExp > 0.42",
                                            quantity=200)],
    "a score that reads the rate": [dict(entry_time="this_close", entry_setup="BarNum = 7", setup_score="if(FxRatio > 1.2, C, -C)", max_positions=1)],
    "a quantity that reads the rate": [dict(entry_time="this_close", entry_setup="BarNum = 7", quantity_expr="if(FxRatio > 1.2, 0, 100)")],
    "target equity": [dict(quantity_expr="if(Equity > 102000, 0, 200)")], "target cash": [dict(name="First", symbols=["A"], quantity_expr="if(BarNum >= 6, 0, 200)", entry_time="next_close", exit_time="next_close"),
                    dict(name="Second", symbols=["C"], quantity_expr="if(Cash > 82000 and BarNum > 6, 0, 200)")],
    "a futures sale": [dict(name="First", symbols=["A"], exit_rule="BarNum = 7", exit_time="this_close"),
                       dict(name="Second", symbols=["C"], exit_rule="Cash > 82000", exit_time="this_close")],
    "target exposure": [dict(quantity_expr="if(NetExp > 0.45, 0, 200)")],
}


@pytest.mark.parametrize("kind", KINDS)
def test_no_decision_of_a_day_moves_with_its_rate(table, kind):
    """Two histories that differ in the rate of day 6 alone (1.0, or 0.8 with everything after): the trades of day 6 are the same,
    in what is bought and sold, not in the money."""
    seen, made = [], weights if kind.startswith("target") else strategy
    for rate in (1.0, .8):
        table["USD"] = [1.0] * 6 + [rate] * 4
        book, trades = run([made(**{"qty_type": "shares", **({"quantity": 200} if made is strategy else {}), **fields}) for fields in KINDS[kind]],
                           panel({"A": [100.] * 10, "C": [101.] * 10}, low=.001), {"A": "USD", "C": "USD"}, allow_multi_strategy_same_symbol=True,
                           **({"instrument_metadata_by_symbol": {**FUTURE, "C": {"price_currency": "USD"}}} if "futures" in kind else {}))
        seen.append(sorted((trade.get("strategy"), trade["symbol"], leg, trade[f"{leg}_date"]) for trade in trades for leg in ("entry", "exit")
                           if trade[f"{leg}_date"] <= 6))
    assert seen[0] == seen[1] and seen[0]


def test_the_cost_of_changing_money_is_for_money_that_is_changed():
    """A pound account: pence are pounds, dollars are changed, and of a dollar future only the gain is. No rate is named for pence alone."""
    from photontest.cli_results import build_report

    cost = dict(currency="GBP", currency_cost_bps=3)
    _, trades = run([strategy(qty_type="shares", quantity=100)], panel({"L": A, "A": A}), {"L": "GBp", "A": "USD"}, **cost)
    paid = {trade["symbol"]: trade["direct_costs"] for trade in trades}
    assert paid["L"] == 0 and paid["A"] > 0
    _, [future] = run([strategy(qty_type="shares", quantity=4)], panel({"A": A}), instrument_metadata_by_symbol=FUTURE, **cost)
    assert future["direct_costs"] == 0
    book, _ = run([strategy()], panel({"L": A, "P": A}), {"L": "GBp", "P": "GBP"}, **cost)
    assert "Rates" not in build_report([book])["currency"]


def test_robust_compares_with_the_benchmark_in_the_accounts_money():
    from photontest.research.robust import _benchmark

    data = panel({"A": A, "B": B})
    book, _ = run([strategy()], data)
    name, closes = _benchmark("A", (), {"trackers": {}, "currency": book["currency"]}, data)
    assert name == "A" and list(closes) == pytest.approx([x * r for x, r in zip(A, R)])


def test_a_shared_results_folder_counts_a_trade_in_the_accounts_money():
    from photontest.share import _trade_summary

    trades = pd.DataFrame({"symbol": ["L"], "side": ["long"], "entry_price": [200.0], "exit_price": [210.0], "quantity": [1000], "pnl": [125.0],
                           "entry_rate": [.0125], "exit_rate": [.0125]})
    assert _trade_summary(trades, pd.Series(CASH, DAYS), False)["avg_trade_net"] == pytest.approx(125 / 2500)


def test_the_cost_steps_raise_the_cost_of_changing_money():
    from photontest.research.cost_ladder import scale_costs, script_has_costs

    options = {"currency": "EUR", "currency_cost_bps": 3.0}
    assert script_has_costs({"strategies": [], "engine_options": options})
    data, spent = panel({"A": A}), []
    for times in (0, 1, 2):
        _, [trade] = run([strategy(qty_type="shares", quantity=100)], data, **scale_costs(options, times))
        spent.append(trade["direct_costs"])
    assert spent[0] == 0 and spent[2] == pytest.approx(2 * spent[1]) and spent[1] > 0


def test_robust_names_the_currency_and_no_dollar():
    from photontest.research.robust import _money, _timing, run_facts

    days = pd.bdate_range("2024-01-02", periods=40)
    data = panel({"A": [100.] * 40}, days)
    book, _ = run([strategy(entry_setup="BarNum % 5 = 1", exit_rule="BarsHeld >= 2")], data)
    facts = run_facts([book], fills=True)
    assert _timing(facts, data)["notes"] == ["Not for an account in another currency (Currency)."]
    said = str(_money(facts, data, {"strategies": [], "realtest_source": {"strategies": []}}))
    # 40% of 100,000 euros buys 440 shares at 1.10 dollars, of a million a day: 1% of the day at 2.3 million
    assert "EUR 2.3 million" in said and "'EUR 100,000'" in said and "$" not in said


@pytest.mark.parametrize("section, item", [("Data", "Rate: FxRatio"), ("Library", "Rate: MA(FxRatio, 1)")])
def test_fxratio_in_data_and_library_is_the_one_in_a_rule(tmp_path, section, item):
    from photontest.realtest_execution import run_rts

    script = write_script(tmp_path)
    text = script.read_text().replace("    Quantity: 40\n    QtyType: Percent\n", "    QtyType: Shares\n    Quantity: 10000 / (C * FxRatio)\n")
    shares = []
    for text in (text, text.replace("C * FxRatio", "C * Rate").replace("Strategy: Hold", f"{section}:\n    {item}\nStrategy: Hold")):
        script.write_text(text)
        shares.append([t["shares"] for t in run_rts(script, engine_options={"core": "rust_only"}).results[0]["trades"]])
    assert shares[0] == shares[1] and len(shares[0]) == 2


def test_offsets_with_a_currency_write_their_files(tmp_path):
    from photontest.cli_results import build_report, write_result_files
    from photontest.realtest_execution import run_rts

    times = pd.DatetimeIndex([t for day in DAYS for t in pd.date_range(day + pd.Timedelta("9h40min"), day + pd.Timedelta("16h"), freq="10min")])
    price = 100 + np.sin(np.arange(len(times)) / 9) * 3
    pd.DataFrame({"Date": times.strftime("%Y-%m-%d"), "Time": times.strftime("%H:%M"), "Symbol": "A", "Open": price, "High": price + .1,
                  "Low": price - .1, "Close": price, "Volume": 1e5}).to_csv(tmp_path / "bars.csv", index=False)
    (tmp_path / "info.csv").write_text("Symbol,Currency\nA,USD\n")
    (tmp_path / "s.rts").write_text("""Import:
    DataSource: CSV
    CSVFile: bars.csv
    SymInfoFile: info.csv
    BarSize: 10m
    BarTimes: End
    StartDate: Earliest
    EndDate: Latest
Settings:
    AccountSize: 100000
    BarSize: Hourly
    Currency: EUR
Offsets:
    m00: Weight = 0.5
    m30: Weight = 0.5
Strategy: B
    Side: Long
    EntrySetup: C > C[1]
    ExitRule: BarsHeld >= 3
    Quantity: 20
    QtyType: Percent
""")
    results = run_rts(tmp_path / "s.rts", trial_log=False).results
    report = build_report(results)
    files = write_result_files(report, results, tmp_path / "out")
    assert set(pd.read_csv(files["trades"])["currency"]) == {"USD"} and "counts in EUR" in report["currency"]
