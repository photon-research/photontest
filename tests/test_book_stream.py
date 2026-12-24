"""Book stream export: the four plain files a combiner reads, built from a finished run result.

Every case but the mixed runs is hand-built: a synthetic (date, symbol) panel and hand-written trade
records, so no engine, Rust core or numba is needed. ``_problems`` is a local reimplementation of the
combiner's acceptance check (PhotonTest must not depend on the combiner package), and every stream
these tests produce must pass it.
"""
from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.research.book_stream import (
    POSITION_COLUMNS, book_stream_tables, fills_table, positions_table, session_closes,
    write_book_stream,
)

ZERO = Decimal(0)
SESSIONS = ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]


# --- the local acceptance check (the combiner's, reimplemented over the written files) ----------


def _problems(directory: Path) -> list[str]:
    """Everything the combiner would reject, read back from the files exactly as it reads them."""
    meta = json.loads((directory / "meta.json").read_text())
    rows = {name: list(csv.DictReader((directory / f"{name}.csv").read_text().splitlines()))
            for name in ("daily", "fills", "positions")}
    out: list[str] = []
    sessions = [r["session"] for r in rows["daily"]]
    if not sessions:
        return ["daily.csv is empty"]
    if sessions != sorted(set(sessions)):
        out.append("daily.csv sessions are not in order, or repeat one")
    for session in sessions:
        if not meta["start"] <= session <= meta["end"]:
            out.append(f"session {session} is outside the window")
    if Decimal(rows["daily"][0]["capital"]) != Decimal(meta["capital"]):
        out.append("the first session's capital is not the meta's capital")
    known = set(sessions)
    for f in rows["fills"]:
        if f["session"] not in known:
            out.append(f"a fill on {f['session']}, which daily.csv has no row for")
        settled = f["reducing"] == "true" and f["event"] == "other"  # a delisting may pay nothing
        if Decimal(f["price"]) < 0 or (Decimal(f["price"]) == 0 and not settled):
            out.append(f"{f['session']} {f['symbol']}: a fill price of {f['price']}")
        if Decimal(f["qty"]) == 0:
            out.append(f"{f['session']} {f['symbol']}: a fill of no quantity")
        if Decimal(f["cost"]) < 0:
            out.append(f"{f['session']} {f['symbol']}: a negative cost {f['cost']}")
        if f["event"] not in ("open_auction", "close_auction", "other"):
            out.append(f"unknown event {f['event']!r}")
        if f["kind"] not in ("market", "limit"):
            out.append(f"unknown kind {f['kind']!r}")
        if f["reducing"] not in ("true", "false"):
            out.append(f"unreadable reducing {f['reducing']!r}")
    stamps = [f["ts"] for f in rows["fills"]]
    if stamps != sorted(stamps):
        out.append("fills.csv is not in time order")
    said: dict[str, dict[str, Decimal]] = {}
    for h in rows["positions"]:
        if h["session"] not in known:
            out.append(f"a position on {h['session']}, which daily.csv has no row for")
        if Decimal(h["mark"]) <= 0:
            out.append(f"{h['session']} {h['symbol']}: a mark of {h['mark']}")
        if Decimal(h["qty"]) == 0:
            out.append(f"{h['session']} {h['symbol']}: a position row of no quantity")
        said.setdefault(h["session"], {})[h["symbol"]] = Decimal(h["qty"])
    folded: dict[str, Decimal] = {}
    for session in sessions:
        for f in (r for r in rows["fills"] if r["session"] == session):
            folded[f["symbol"]] = folded.get(f["symbol"], ZERO) + Decimal(f["qty"])
        held = {k: v for k, v in folded.items() if v}
        at = said.get(session, {})
        for symbol in sorted(set(held) | set(at)):
            if held.get(symbol, ZERO) != at.get(symbol, ZERO):
                out.append(f"{session} {symbol}: positions.csv says {at.get(symbol, ZERO)}, "
                           f"the fills add up to {held.get(symbol, ZERO)}")
    return out


# --- hand-built fixtures ------------------------------------------------------------------------


def _panel() -> pd.DataFrame:
    """Four daily bars of three synthetic symbols. CCC's open equals its close on every bar."""
    dates = pd.to_datetime(SESSIONS)
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB", "CCC"]], names=["date", "symbol"])
    bars = {"AAA": ([9.0, 10.0, 11.0, 12.0], [10.0, 11.0, 12.0, 13.0]),
            "BBB": ([50.0, 51.0, 52.0, 53.0], [51.0, 52.0, 53.0, 54.0]),
            "CCC": ([20.0, 21.0, 22.0, 23.0], [20.0, 21.0, 22.0, 23.0])}
    opens = [bars[symbol][0][i] for i in range(4) for symbol in ("AAA", "BBB", "CCC")]
    closes = [bars[symbol][1][i] for i in range(4) for symbol in ("AAA", "BBB", "CCC")]
    return pd.DataFrame({"O": opens, "C": closes}, index=index)


def _results(trades, *, equity=None) -> list[dict]:
    """One PORTFOLIO row, as ``build_results`` shapes it: an account curve plus round-trip trades."""
    return [{
        "strategy_name": "PORTFOLIO",
        "equity_curve": list(equity or [100000.0, 100100.0, 100250.0, 100400.0]),
        "equity_curve_role": "account",
        "bar_dates": list(pd.to_datetime(SESSIONS)),
        "initial_capital": 100000.0,
        "trading_days_per_year": 252,
        "account_summary": {"initial_equity": 100000.0, "final_equity": 100400.0,
                            "free_cash": 100400.0, "position_mark_value": 0.0,
                            "closure_status": "closed"},
        "trades": list(trades),
    }]


def _long_aaa(**extra) -> dict:
    # Entered at bar 1's close (11.0), exited at bar 3's open (12.0).
    trade = {"strategy": "A", "symbol": "AAA", "side": "long", "shares": 100.0,
             "entry_date": 1, "exit_date": 3, "entry_price": 11.0, "exit_price": 12.0,
             "raw_entry_price": 11.0, "raw_exit_price": 12.0,
             "entry_commission": 1.0, "exit_commission": 1.0,
             "entry_kind": "market", "exit_kind": "market", "point_value": 1.0}
    trade.update(extra)
    return trade


def _short_bbb(**extra) -> dict:
    # Sold short at bar 0's close (51.0), bought back at bar 2's close (53.0).
    trade = {"strategy": "B", "symbol": "BBB", "side": "short", "shares": 20.0,
             "entry_date": 0, "exit_date": 2, "entry_price": 51.0, "exit_price": 53.0,
             "raw_entry_price": 51.0, "raw_exit_price": 53.0,
             "entry_commission": 0.2, "exit_commission": 0.2,
             "entry_kind": "market", "exit_kind": "market", "point_value": 1.0}
    trade.update(extra)
    return trade


def _written(tmp_path, trades, **kwargs) -> Path:
    directory = tmp_path / "stream"
    write_book_stream(_results(trades), _panel(), directory, **kwargs)
    return directory


# --- the golden case ----------------------------------------------------------------------------


def test_golden_hand_case(tmp_path):
    trades = [_long_aaa(), _short_bbb()]
    stream = book_stream_tables(_results(trades), _panel())

    assert stream["meta"] == {"engine": "photontest", "capital": "100000.0",
                              "start": "2025-01-02", "end": "2025-01-07", "commit": "",
                              "data_snapshot": "", "cost_model": "commission_only",
                              "currency": "USD", "sessions_per_year": 252,
                              "fills_cost_basis": "commission charged on that leg; slippage is in "
                                                  "daily.csv equity only",
                              "slippage_total": "0.0",
                              "open_position_mark_value": "0.0",
                              "closure_status": "closed"}

    fills = stream["fills"].to_dict("records")
    assert [(f["session"], f["symbol"], f["qty"], f["event"]) for f in fills] == [
        ("2025-01-02", "BBB", "-20", "close_auction"),
        ("2025-01-03", "AAA", "100", "close_auction"),
        ("2025-01-06", "BBB", "20", "close_auction"),
        ("2025-01-07", "AAA", "-100", "open_auction"),
    ]
    assert [(f["price"], f["cost"], f["reducing"], f["kind"]) for f in fills] == [
        ("51.0", "0.2", "false", "market"), ("11.0", "1.0", "false", "market"),
        ("53.0", "0.2", "true", "market"), ("12.0", "1.0", "true", "market"),
    ]
    assert [f["ts"] for f in fills] == [f"{s}T00:00:00" for s in SESSIONS]

    assert stream["positions"].to_dict("records") == [
        {"session": "2025-01-02", "symbol": "BBB", "qty": "-20", "mark": "51.0"},
        {"session": "2025-01-03", "symbol": "AAA", "qty": "100", "mark": "11.0"},
        {"session": "2025-01-03", "symbol": "BBB", "qty": "-20", "mark": "52.0"},
        {"session": "2025-01-06", "symbol": "AAA", "qty": "100", "mark": "12.0"},
    ]

    assert stream["daily"].to_dict("records") == [
        {"session": "2025-01-02", "equity": "100000.0", "capital": "100000.0",
         "fees": "0.2", "gross": "1020.0"},
        {"session": "2025-01-03", "equity": "100100.0", "capital": "100000.0",
         "fees": "1.2", "gross": "2140.0"},
        {"session": "2025-01-06", "equity": "100250.0", "capital": "100000.0",
         "fees": "1.4", "gross": "1200.0"},
        {"session": "2025-01-07", "equity": "100400.0", "capital": "100000.0",
         "fees": "2.4", "gross": "0.0"},
    ]


def test_written_stream_is_accepted(tmp_path):
    directory = _written(tmp_path, [_long_aaa(), _short_bbb()])
    assert sorted(p.name for p in directory.iterdir()) == ["daily.csv", "fills.csv", "meta.json",
                                                           "positions.csv"]
    assert _problems(directory) == []


def test_short_round_trip_is_signed_and_nets_to_flat(tmp_path):
    stream = book_stream_tables(_results([_short_bbb()]), _panel())
    qty = [Decimal(f["qty"]) for f in stream["fills"].to_dict("records")]
    assert qty == [Decimal("-20.0"), Decimal("20.0")]
    assert sum(qty) == ZERO
    held = {h["session"]: h["qty"] for h in stream["positions"].to_dict("records")}
    assert held == {"2025-01-02": "-20", "2025-01-03": "-20"}
    assert _problems(_written(tmp_path, [_short_bbb()])) == []


# --- partial exits ------------------------------------------------------------------------------


def test_partial_exit_counts_the_entry_once(tmp_path):
    # One 100-share entry, exited 40 at bar 2 and the remaining 60 at bar 3. Both records carry
    # qty_in = 100, the ORIGINAL size, so a naive exporter would enter 200 shares.
    partial = _long_aaa(shares=40.0, qty_out=40.0, qty_in=100.0, partial=True, exit_date=2,
                        exit_price=12.0, raw_exit_price=12.0, entry_commission=0.4,
                        exit_commission=0.4)
    rest = _long_aaa(shares=60.0, qty_out=60.0, qty_in=100.0, partial=False, exit_date=3,
                     exit_price=13.0, raw_exit_price=13.0, entry_commission=0.6,
                     exit_commission=0.6)
    stream = book_stream_tables(_results([partial, rest]), _panel())
    fills = stream["fills"].to_dict("records")

    entries = [f for f in fills if f["reducing"] == "false"]
    assert len(entries) == 1
    assert entries[0]["qty"] == "100"
    assert entries[0]["session"] == "2025-01-03"
    # The entry commission of both pieces belongs to the one entry leg.
    assert entries[0]["cost"] == "1.0"
    assert [(f["session"], f["qty"]) for f in fills if f["reducing"] == "true"] == [
        ("2025-01-06", "-40"), ("2025-01-07", "-60")]

    assert [(h["session"], h["qty"]) for h in stream["positions"].to_dict("records")] == [
        ("2025-01-03", "100"), ("2025-01-06", "60")]
    assert _problems(_written(tmp_path, [partial, rest])) == []


def test_reentry_after_a_full_close_is_a_second_episode(tmp_path):
    first = _long_aaa(entry_date=0, exit_date=1, entry_price=10.0, raw_entry_price=10.0,
                      exit_price=11.0, raw_exit_price=11.0)
    second = _long_aaa(entry_date=2, exit_date=3, entry_price=12.0, raw_entry_price=12.0,
                       exit_price=13.0, raw_exit_price=13.0)
    fills = fills_table([first, second], _panel(), pd.to_datetime(SESSIONS)).to_dict("records")
    assert [f["qty"] for f in fills if f["reducing"] == "false"] == ["100", "100"]
    assert _problems(_written(tmp_path, [first, second])) == []


def test_position_open_at_the_end_keeps_the_unexited_entry(tmp_path):
    # Only 40 of the 100 shares ever exit; the stream must still hold the other 60 at the end.
    partial = _long_aaa(shares=40.0, qty_out=40.0, qty_in=100.0, partial=True, exit_date=2,
                        exit_price=12.0, raw_exit_price=12.0)
    stream = book_stream_tables(_results([partial]), _panel())
    held = {h["session"]: h["qty"] for h in stream["positions"].to_dict("records")}
    assert held == {"2025-01-03": "100", "2025-01-06": "60", "2025-01-07": "60"}
    assert _problems(_written(tmp_path, [partial])) == []


# --- the open / close / other classification ----------------------------------------------------


def test_event_classification(tmp_path):
    at_open = _long_aaa(entry_date=1, entry_price=10.0, raw_entry_price=10.0)
    at_close = _long_aaa(strategy="B", entry_date=1, entry_price=11.0, raw_entry_price=11.0)
    intrabar = _long_aaa(strategy="C", entry_date=1, entry_price=10.5, raw_entry_price=10.5)
    stamped = _long_aaa(strategy="D", entry_date=1, entry_price=11.0, raw_entry_price=11.0,
                        entry_timestamp="2025-01-03T15:45:00")
    flat_bar = _long_aaa(strategy="E", symbol="CCC", entry_date=1, entry_price=21.0,
                         raw_entry_price=21.0, exit_price=23.0, raw_exit_price=23.0)
    trades = [at_open, at_close, intrabar, stamped, flat_bar]
    fills = fills_table(trades, _panel(), pd.to_datetime(SESSIONS)).to_dict("records")
    entries = [f for f in fills if f["reducing"] == "false"]
    # Fills of one session are ordered open, then intrabar, then close; the entry price names the
    # leg: 10.0 is bar 1's open, 11.0 its close, 10.5 neither, 21.0 a bar whose open == close.
    assert [(f["price"], f["event"]) for f in entries] == [
        ("10.0", "open_auction"), ("10.5", "other"), ("21.0", "other"),
        ("11.0", "close_auction"), ("11.0", "other"),
    ]
    # An explicitly stamped fill keeps its own time; a bar-timed fill gets the bar's.
    assert [f["ts"] for f in entries] == ["2025-01-03T00:00:00"] * 4 + ["2025-01-03T15:45:00"]
    assert _problems(_written(tmp_path, trades)) == []


def test_limit_orders_are_marked(tmp_path):
    trade = _long_aaa(entry_kind="limit", exit_kind="stop")
    fills = fills_table([trade], _panel(), pd.to_datetime(SESSIONS)).to_dict("records")
    assert [f["kind"] for f in fills] == ["limit", "market"]


# --- positions fold exactly from the fills ------------------------------------------------------


def test_positions_fold_from_the_fills_alone():
    panel, dates = _panel(), pd.to_datetime(SESSIONS)
    fills = fills_table([_long_aaa(), _short_bbb()], panel, dates)
    closes = session_closes(panel, dates, SESSIONS)
    positions = positions_table(fills, closes, SESSIONS)
    folded: dict[str, Decimal] = {}
    for session in SESSIONS:
        for f in fills[fills["session"] == session].to_dict("records"):
            folded[f["symbol"]] = folded.get(f["symbol"], ZERO) + Decimal(f["qty"])
        said = {h["symbol"]: Decimal(h["qty"])
                for h in positions[positions["session"] == session].to_dict("records")}
        assert said == {k: v for k, v in folded.items() if v}


def test_fractional_quantities_fold_to_exactly_flat(tmp_path):
    # 1.1 entered and 0.5 + 0.3 + 0.3 exited: in floats that leaves a crumb at every step
    # (1.1 - 0.5 == 0.6000000000000001), while the decimals a combiner reads add up exactly.
    pieces = [_long_aaa(shares=q, qty_out=q, qty_in=1.1, partial=bar < 3, entry_date=0,
                        entry_price=10.0, raw_entry_price=10.0, exit_date=bar, exit_price=price,
                        raw_exit_price=price)
              for q, bar, price in ((0.5, 1, 11.0), (0.3, 2, 12.0), (0.3, 3, 13.0))]
    stream = book_stream_tables(_results(pieces), _panel())
    assert [(h["session"], h["qty"]) for h in stream["positions"].to_dict("records")] == [
        ("2025-01-02", "1.1"), ("2025-01-03", "0.6"), ("2025-01-06", "0.3")]
    directory = _written(tmp_path, pieces)
    assert _problems(directory) == []
    rows = list(csv.DictReader((directory / "fills.csv").read_text().splitlines()))
    assert sum(Decimal(r["qty"]) for r in rows) == ZERO


def test_a_float_share_count_is_rounded_to_nine_decimals(tmp_path):
    # A percent-sized position: 100 shares exited in three pieces of 100/3, which the engine
    # carries as floats of fifteen decimals. A combiner refuses a quantity finer than 1E-9.
    third = 100 / 3
    pieces = [_long_aaa(shares=q, qty_out=q, qty_in=100.0, partial=bar < 3, entry_date=0,
                        entry_price=10.0, raw_entry_price=10.0, exit_date=bar, exit_price=price,
                        raw_exit_price=price)
              for q, bar, price in ((third, 1, 11.0), (third, 2, 12.0),
                                    (100.0 - third - third, 3, 13.0))]
    directory = _written(tmp_path, pieces)
    fills = list(csv.DictReader((directory / "fills.csv").read_text().splitlines()))
    positions = list(csv.DictReader((directory / "positions.csv").read_text().splitlines()))

    # The entry is what the rounded exits add up to, not the engine's qty_in: a position that
    # closed entered exactly what it exited.
    assert [r["qty"] for r in fills] == ["99.999999999", "-33.333333333", "-33.333333333",
                                         "-33.333333333"]
    assert [r["qty"] for r in positions] == ["99.999999999", "66.666666666", "33.333333333"]
    # No quantity anywhere is finer than one billionth of a share.
    assert all(-Decimal(r["qty"]).as_tuple().exponent <= 9 for r in fills + positions)
    # positions.csv is still exactly what the fills add up to, which is what a combiner checks.
    assert _problems(directory) == []
    # The three rows above are all of them: the book is flat after the last exit, with no lot
    # of stock left behind to hold a phantom position and report gross exposure for ever.
    assert Decimal(positions[-1]["qty"]) + Decimal(fills[-1]["qty"]) == 0


def test_a_whole_share_count_has_no_decimal_tail(tmp_path):
    directory = _written(tmp_path, [_long_aaa(), _short_bbb()])
    fills = list(csv.DictReader((directory / "fills.csv").read_text().splitlines()))
    positions = list(csv.DictReader((directory / "positions.csv").read_text().splitlines()))
    assert [r["qty"] for r in fills] == ["-20", "100", "20", "-100"]
    assert [r["qty"] for r in positions] == ["-20", "100", "-20", "100"]
    assert all("." not in r["qty"] for r in fills + positions)


def test_a_sub_microshare_quantity_is_written_in_plain_form(tmp_path):
    # Decimal's own str() switches to exponent form below a millionth. Both files write
    # format(..., "f") instead, so the contract reads the same to a reader that is not Python.
    directory = _written(tmp_path, [_long_aaa(shares=1e-7, qty_out=1e-7)])
    fills = list(csv.DictReader((directory / "fills.csv").read_text().splitlines()))
    positions = list(csv.DictReader((directory / "positions.csv").read_text().splitlines()))
    assert [r["qty"] for r in fills] == ["0.0000001", "-0.0000001"]
    assert [r["qty"] for r in positions] == ["0.0000001", "0.0000001"]
    assert all("E" not in r["qty"] for r in fills + positions)
    assert _problems(directory) == []


def test_the_local_check_catches_a_broken_stream(tmp_path):
    # The acceptance check above must not be vacuous: a position off by one finest lot, which is
    # what a quantity rounded on the wrong side would write, has to be reported. The break is
    # made by rewriting the parsed rows, so it can never silently match nothing.
    directory = _written(tmp_path, [_long_aaa()])
    path = directory / "positions.csv"
    rows = list(csv.DictReader(path.read_text().splitlines()))
    # Held at the closes of bars 1 and 2; the break below must hit a real quantity.
    assert [r["qty"] for r in rows] == ["100", "100"]
    rows[0]["qty"] = "100.000000001"
    path.write_text("\n".join([",".join(POSITION_COLUMNS)]
                              + [",".join(r[c] for c in POSITION_COLUMNS) for r in rows]) + "\n")
    assert any("the fills add up to" in problem for problem in _problems(directory))


# --- costs --------------------------------------------------------------------------------------


def test_costs_are_positive_money_and_sum_into_fees(tmp_path):
    directory = _written(tmp_path, [_long_aaa(), _short_bbb()])
    fills = list(csv.DictReader((directory / "fills.csv").read_text().splitlines()))
    daily = list(csv.DictReader((directory / "daily.csv").read_text().splitlines()))
    assert all(Decimal(f["cost"]) >= 0 for f in fills)
    assert sum(Decimal(f["cost"]) for f in fills) == Decimal("2.4")  # the commissions, in money
    assert [Decimal(d["fees"]) for d in daily] == [Decimal("0.2"), Decimal("1.2"),
                                                   Decimal("1.4"), Decimal("2.4")]


def test_slippage_stays_out_of_cost_and_is_reported_in_meta():
    # Executed 0.02 worse than the raw price on each leg: 2.00 of slippage on 100 shares.
    slipped = _long_aaa(raw_entry_price=10.98, raw_exit_price=12.02, slippage=-4.0)
    stream = book_stream_tables(_results([slipped]), _panel())
    assert [f["cost"] for f in stream["fills"].to_dict("records")] == ["1.0", "1.0"]
    assert stream["meta"]["slippage_total"] == "-4.0"
    assert stream["meta"]["cost_model"] == "commission_only"


def test_a_negative_commission_is_refused():
    with pytest.raises(ValueError, match="negative"):
        book_stream_tables(_results([_long_aaa(exit_commission=-0.5)]), _panel())


# --- what is left out --------------------------------------------------------------------------


def test_tracker_trades_are_skipped(tmp_path):
    tracker = _long_aaa(strategy="T", symbol="CCC", tracker=True, entry_price=21.0,
                        raw_entry_price=21.0, exit_price=23.0, raw_exit_price=23.0)
    stream = book_stream_tables(_results([_long_aaa(), tracker]), _panel())
    assert set(stream["fills"]["symbol"]) == {"AAA"}
    assert set(stream["positions"]["symbol"]) == {"AAA"}
    assert _problems(_written(tmp_path, [_long_aaa(), tracker])) == []


def test_an_attribution_curve_is_refused():
    results = _results([_long_aaa()])
    results[0]["equity_curve_role"] = "strategy_attribution"
    with pytest.raises(ValueError, match="account"):
        book_stream_tables(results, _panel())


def test_a_fill_outside_the_sessions_is_refused():
    with pytest.raises(ValueError, match="bar"):
        book_stream_tables(_results([_long_aaa(exit_date=9)]), _panel())


def test_capital_is_constant_and_can_be_overridden():
    stream = book_stream_tables(_results([_long_aaa()]), _panel(), capital=250000.0)
    assert stream["meta"]["capital"] == "250000.0"
    assert set(stream["daily"]["capital"]) == {"250000.0"}


def test_meta_cannot_contradict_the_files():
    # A meta capital that daily.csv does not repeat would be rejected by the combiner.
    with pytest.raises(ValueError, match="meta cannot set capital"):
        book_stream_tables(_results([_long_aaa()]), _panel(), meta={"capital": "1.0"})
    stream = book_stream_tables(_results([_long_aaa()]), _panel(), meta={"commit": "abc1234"})
    assert stream["meta"]["commit"] == "abc1234"


# --- a weights book beside rules ----------------------------------------------------------------


def _mixed_run() -> tuple[list[dict], pd.DataFrame]:
    """Rules and a long and short weights book on the same symbols, with costs; one symbol stops trading."""
    pytest.importorskip("photon_rust_core")
    import photontest as pt
    from photontest import tree as t
    from photontest.data_sources.public_demo import daily_demo

    data = daily_demo("2021-01-04", "2021-06-30")
    dates, symbols = (data.index.get_level_values(level) for level in (0, 1))
    data = data[~((symbols == "IWM") & (dates > "2021-05-03"))]

    def trend(bars):
        up = bars.C > bars.C.rolling(20).mean()
        return up * 0.2 - ~up * 0.1

    def strong(bars):
        place = (bars.C - bars.L) / (bars.H - bars.L)
        return (place.rank(axis=1) == 3) * 0.3

    book = pt.weights("Core", t.book(t.node("trend", t.leaf(trend, warmup=20), slot="close_to_close"),
                                     t.node("night", t.leaf(strong), slot="overnight")), trackers=True)
    rules = pt.AdvancedStrategy(name="Dip", side="long", entry_setup="C < MA(C, 10)", exit_rule="bars_held >= 5",
                                max_positions=2, qty_type="percent", quantity=0.1)
    options = {"core": "rust_only", "fee_model": "commission", "commission_rate": 5.0, "slippage_bps": 3.0}
    return pt.run_backtest_advanced_fast([book, rules], data, initial_capital=1e6, options=options), data


def test_a_mixed_run_ends_at_the_runs_own_positions_cash_and_fees(tmp_path):
    results, data = _mixed_run()
    account = results[-1]
    assert account["trades"] and account["target"]["external_fills"]
    write_book_stream(results, data, tmp_path / "stream")
    assert _problems(tmp_path / "stream") == []

    stream = book_stream_tables(results, data)
    summary, last = account["account_summary"], stream["daily"].iloc[-1]
    fills = stream["fills"].astype({"qty": float, "price": float, "cost": float})
    ended = stream["positions"][stream["positions"]["session"] == last["session"]].astype({"qty": float, "mark": float})
    assert set(ended["symbol"]) == {"SPY", "QQQ"}  # IWM stopped trading and was closed
    assert (ended["qty"] * ended["mark"]).sum() == pytest.approx(summary["position_mark_value"], abs=0.01)
    paid = (fills["qty"] * fills["price"]).sum() + fills["cost"].sum()
    assert 1e6 - paid == pytest.approx(summary["free_cash"], abs=0.01)
    assert float(last["fees"]) == pytest.approx(fills["cost"].sum())

    book = {(f["session"], f["symbol"], f["event"]) for f in stream["fills"].to_dict("records")}
    dates = [str(pd.Timestamp(day).date()) for day in account["bar_dates"]]
    events = {"next_open": "open_auction", "this_close": "close_auction"}
    assert {(dates[f["bar_index"]], f["symbol"], events[f["execution_boundary"]])
            for f in account["target"]["external_fills"]} <= book


def _weights_fill(bar: int, quantity: float, boundary: str = "this_close", **extra) -> dict:
    return {"symbol": "AAA", "bar_index": bar, "signed_quantity": quantity, "execution_price": 10.0,
            "formula_price": 10.0, "commission": 0.5, "execution_boundary": boundary, "point_value": 1.0,
            "record_type": "target_external_fill", **extra}


def _weights_rows(fills: list[dict], other: list[dict] = (), labels=None) -> list[dict]:
    return fills_table([], _panel(), pd.to_datetime(SESSIONS), session_labels=labels,
                       target={"external_fills": fills, "fills": list(other)}).to_dict("records")


def test_a_weights_fill_only_reduces_when_it_does_not_cross_zero():
    rows = _weights_rows(
        [_weights_fill(0, 10.0), _weights_fill(1, -4.0), _weights_fill(1, -16.0, "next_open"), _weights_fill(2, 5.0)],
        [_weights_fill(3, 5.0, "data_ended", record_type=None),
         _weights_fill(0, 10.0, record_type="target_attribution_fill")])  # the same shares by strategy: not counted
    assert [(f["session"][-2:], f["qty"], f["event"], f["reducing"]) for f in rows] == [
        ("02", "10", "close_auction", "false"), ("03", "-16", "open_auction", "false"),
        ("03", "-4", "close_auction", "false"), ("06", "5", "close_auction", "true"), ("07", "5", "other", "true")]


def test_no_fill_of_an_intraday_run_is_an_auction():
    labels = [20250102, 20250102, 20250103, 20250103]
    fills = [_weights_fill(bar, 1.0, boundary) for bar in range(4) for boundary in ("next_open", "this_close")]
    assert {row["event"] for row in _weights_rows(fills, labels=labels)} == {"other"}
    rule = _long_aaa(entry_date=0, entry_price=9.0, raw_entry_price=9.0, exit_date=1, exit_price=11.0,
                     raw_exit_price=11.0)  # a session's first open and its last close
    rows = fills_table([rule], _panel(), pd.to_datetime(SESSIONS), session_labels=labels)
    assert list(rows["event"]) == ["other", "other"]


def test_fractional_weights_fills_end_flat():
    rows = _weights_rows([_weights_fill(bar, 1 / 3) for bar in range(3)] + [_weights_fill(3, -1.0)])
    assert sum(Decimal(row["qty"]) for row in rows) == ZERO and rows[-1]["reducing"] == "true"


def _ends_right(results, data, tmp_path) -> list[dict]:
    """The export is accepted and ends at the account's cash and positions; its fills."""
    account = results[-1] if isinstance(results, list) else results
    write_book_stream([account], data, tmp_path / "stream")
    assert _problems(tmp_path / "stream") == []
    stream, summary = book_stream_tables([account], data), account["account_summary"]
    fills = stream["fills"].astype({"qty": float, "price": float, "cost": float})
    assert summary["initial_equity"] - (fills["qty"] * fills["price"]).sum() - fills["cost"].sum() == pytest.approx(
        summary["free_cash"], abs=0.05)
    held = stream["positions"][stream["positions"]["session"] == stream["daily"].iloc[-1]["session"]]
    assert (held["qty"].astype(float) * held["mark"].astype(float)).sum() == pytest.approx(
        summary["position_mark_value"], abs=0.05)
    return stream["fills"].to_dict("records")


def test_a_minute_run_is_exported_by_its_sessions(tmp_path):
    pytest.importorskip("photon_rust_core")
    import photontest as pt
    from photontest import tree as t
    from photontest.data_sources.public_demo import intraday_demo

    data = intraday_demo("2024-02-20", "2024-02-23")
    rules = pt.AdvancedStrategy(name="Rules", side="long", entry_setup="C > O", exit_rule="bars_held >= 5",
                                max_positions=1, qty_type="percent", quantity=0.2)
    part = pt.weights("Part", t.book(t.node("n", t.leaf(lambda bars: bars.C.notna() * 0.1),
                                            slot=t.times("09:35", "15:50"))))
    # trades at every bar's close, the session's last one too
    every = pt.weights("Every", t.book(t.node("n", t.leaf(lambda bars: bars.C * 0 + 0.1 * (
        np.arange(len(bars.C)) % 2)[:, None]), slot="close_to_close")))
    options = {"core": "rust_only", "calendar": "XNYS", "bar_label": "start"}
    for number, strategies in enumerate(([rules], [rules, part], [every])):
        results = pt.run_backtest_advanced_fast(strategies, data, initial_capital=1e6, options=options)
        fills = _ends_right(results, data, tmp_path / str(number))
        assert {fill["session"] for fill in fills} == {"2024-02-20", "2024-02-21", "2024-02-22", "2024-02-23"}
        assert {fill["event"] for fill in fills} == {"other"}


def test_a_forced_sale_on_the_last_bar_follows_that_bars_buy(tmp_path):
    pytest.importorskip("photon_rust_core")
    import photontest as pt
    from photontest import tree as t
    from photontest.data_sources.public_demo import daily_demo

    data = daily_demo("2024-01-02", "2024-01-12")
    last = data.index.get_level_values(0).max()
    book = t.book(t.node("n", t.leaf(lambda bars: (bars.C > 0) * (0.1 + 0.2 * (bars.C.index == last)[:, None])),
                         slot="close_to_close"))
    results = pt.run_backtest_advanced_fast(pt.weights("Core", book), data, initial_capital=1e6,
                                            options={"core": "rust_only", "liquidate_on_end": True})
    fills = [fill for fill in _ends_right(results, data, tmp_path) if fill["symbol"] == "SPY"][-2:]
    assert [(fill["qty"][0] == "-", fill["event"], fill["reducing"]) for fill in fills] == [
        (False, "close_auction", "false"), (True, "other", "true")]


@pytest.mark.parametrize("rules", [False, True])
def test_a_delisting_that_pays_nothing_is_exported(tmp_path, rules):
    pytest.importorskip("photon_rust_core")
    import photontest as pt
    from photontest import tree as t
    from photontest.data_sources.public_demo import daily_demo

    data = daily_demo("2024-01-02", "2024-02-09")
    dates, symbols = (data.index.get_level_values(level) for level in (0, 1))
    data = data[~((symbols == "IWM") & (dates > "2024-01-19"))]
    strategy = (pt.AdvancedStrategy(name="Rules", side="long", entry_setup="C > 0", exit_rule="bars_held >= 100",
                                    max_positions=3, qty_type="percent", quantity=0.2) if rules else
                pt.weights("Core", t.book(t.node("n", t.leaf(lambda bars: bars.C.notna() * 0.2), slot="close_to_close"))))
    options = {"core": "rust_only", "liquidate_on_end": rules, "instrument_metadata_by_symbol": {
        "IWM": {"price_currency": "USD", "point_value": 1, "delist_date": "2024-01-22", "delist_price": 0.0}}}
    results = pt.run_backtest_advanced_fast(strategy, data, initial_capital=1e6, options=options)
    paid = [(fill["price"], fill["reducing"]) for fill in _ends_right(results, data, tmp_path) if fill["symbol"] == "IWM"]
    assert paid[-1] == ("0.0", "true")


def test_a_fill_at_zero_that_is_no_settlement_is_refused():
    with pytest.raises(ValueError, match="fill price of 0"):
        _weights_rows([_weights_fill(0, 1.0, execution_price=0.0)])
    with pytest.raises(ValueError, match="fill price of 0"):
        fills_table([_long_aaa(exit_price=0.0)], _panel(), pd.to_datetime(SESSIONS))
