"""The weights sleeve (``pt.weights``) on the Rust core: a ``photontest.tree`` book traded by one target owner at
the open and the close (``target_events``), its look-ahead checks through a real run, and the RTS fields
``TargetNextOpen`` / ``TargetThisClose`` / ``QtyType: Weight``. Synthetic bars, textbook books, hand checks."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest import columns
from photontest.causal_check import CausalCheckError
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV
from photontest.engine.run import run_backtest
from photontest.feature_providers import FeatureProviderError
from tests.engine_default_fixtures import real_engine_default  # noqa: F401  (a fixture)

pytest.importorskip("photon_rust_core")

FIXTURES = "tests.weight_sleeve_fixtures"
CAPITAL = 100_000.0
N = 40
# AAA moves +1 %, -1 %, +2 % in turn from 100; BBB moves half as much plus 0.1 % (beta 0.5 to AAA); each open is
# the previous close plus 0.1 %.
_MOVES = np.array([0.0] + [(0.01, -0.01, 0.02)[i % 3] for i in range(N - 1)])
CLOSE = {"AAA": 100.0 * np.cumprod(1 + _MOVES), "BBB": 50.0 * np.cumprod(1 + 0.5 * _MOVES + np.r_[0, [0.001] * (N - 1)])}


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, FIXTURES)
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())


def _frame(late: dict | None = None) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=N)
    parts = []
    for symbol, close in CLOSE.items():
        open_ = np.r_[close[0], close[:-1] * 1.001]
        part = pd.DataFrame({"O": open_, "H": np.maximum(open_, close) + 0.5, "L": np.minimum(open_, close) - 0.5,
                             "C": close, "V": 1e6}, index=pd.MultiIndex.from_product([dates, [symbol]],
                                                                                    names=["date", "symbol"]))
        if late and symbol in late:
            part = part.iloc[late[symbol]:]
        parts.append(part)
    return pd.concat(parts).sort_index()


def _run(book: str, frame=None, *, extra=(), trackers=False, causal_check=None, **options):
    strategies, specs = pt.weights("Book", f"{FIXTURES}:{book}", trackers=trackers, causal_check=causal_check)
    result = run_backtest(strategies + list(extra), _frame() if frame is None else frame, CAPITAL,
                          {"core": "rust_only", "feature_providers": specs, **options})
    rows = result if isinstance(result, list) else [result]
    assert all(row.get("core_path") == "rust" for row in rows)
    return rows


def _target(rows):
    rows = sorted(rows, key=lambda row: row.get("strategy_name") != "PORTFOLIO")
    return next(row["target"] for row in rows if row.get("target"))


def _fills(rows, symbol=None):
    """(bar, boundary, symbol, signed shares, price, commission) of the account's target fills."""
    return [(f["bar_index"], f["execution_boundary"], f["symbol"], f["signed_quantity"], f["execution_price"],
             f["commission"]) for f in _target(rows)["external_fills"] if symbol in (None, f["symbol"])]


def _curve(rows):
    return np.asarray(rows[0]["equity_curve"] if len(rows) == 1 else rows[0]["portfolio_equity_curve"], dtype=float)


def test_the_sleeve_is_one_owner_reading_the_book_events():
    strategies, specs = pt.weights("Core", f"{FIXTURES}:HOLD")
    (owner,) = strategies
    assert owner.position_mode == "target" and owner.qty_type == "weight" and not owner.is_tracker
    assert owner.target_events == {"next_open": "Core_book_open", "this_close": "Core_book_close"}
    assert [spec["config"]["alias"] for spec in specs] == ["Core_book_open", "Core_book_close"]
    with_params, specs = pt.weights("Core", f"{FIXTURES}:HOLD", hold__size=0.25)
    assert {spec["config"]["params"]["hold__size"] for spec in specs} == {0.25}
    names = [s.name for s in pt.weights("Core", f"{FIXTURES}:SLOTS", trackers=True)[0]]
    assert names == ["Core", "Core_hold", "Core_night", "Core_gap"]
    with pytest.raises(ValueError, match="not a weights book"):
        pt.weights("Core", f"{FIXTURES}:plain_column")


def test_a_close_to_close_holding_trades_only_at_closes():
    rows = _run("HOLD")
    fills = _fills(rows)
    assert fills and {boundary for _, boundary, *_ in fills} == {"this_close"}  # NaN at every open: held
    # first fill: 50 % of the capital at the first close, whole shares
    assert fills[0][:4] == (0, "this_close", "AAA", float(math.trunc(0.5 * CAPITAL / CLOSE["AAA"][0])))


def test_a_rebalanced_node_with_a_weight_trades_on_its_dates_only():
    """70 % of the account in two symbols, renewed at each week's end: in between nothing trades but a share of rounding."""
    from photontest import tree as t
    from tests.weight_sleeve_fixtures import everywhere

    book = t.book(t.node("hold", t.leaf(everywhere, size=0.5), slot="close_to_close", weight=0.7,
                         overlays=[t.rebalance("week_end")]))
    fills = _fills([run_backtest([pt.weights("Core", book)], _frame(), CAPITAL * 100, {"core": "rust_only"})])
    dates = pd.bdate_range("2024-01-02", periods=N)
    bought = fills[0][0]  # the first bar after the warm-up: the weights of the Friday before, as they have drifted
    later = [dates[bar].day_name() for bar, _, _, shares, *_ in fills if bar > bought and abs(shares) > 1]
    assert set(later) == {"Friday"} and len(later) == 12


def test_overnight_and_day_slots_trade_one_net_order_per_open():
    rows = _run("SLOTS")
    fills = _fills(rows, "AAA")
    opens = [f for f in fills if f[1] == "next_open"]
    assert opens and len({f[0] for f in opens}) == len(opens)  # one order per open
    # row 0 decides 0.5 + 0.3 at the close and 0.5 + 0.2 for the next open: the open sells the 0.1 difference,
    # sized from the close of bar 0 (equity = capital, no costs)
    held = math.trunc(0.8 * CAPITAL / CLOSE["AAA"][0])
    assert fills[0][:4] == (0, "this_close", "AAA", float(held))
    assert opens[0][:4] == (1, "next_open", "AAA", float(math.trunc(0.7 * CAPITAL / CLOSE["AAA"][0] - held)))


def test_zero_net_turnover_at_the_open_sends_no_open_orders():
    fills = _fills(_run("NETTED"))
    assert fills and {boundary for _, boundary, *_ in fills} == {"this_close"}


def _cut_notes(rows):
    return [item["message"] for item in rows[0].get("build_warning_details") or () if item["handler"] == "weights_cut"]


def test_a_split_on_raw_prices_is_named_once():
    """Blocks and leaves read the closes as they are, so a 2 for 1 split on raw prices looks like a loss of half."""
    from photontest import tree as t
    from tests.weight_sleeve_fixtures import everywhere

    frame = _frame()
    at = frame.index.get_level_values(0) >= frame.index.get_level_values(0).unique()[10]
    raw = frame.assign(split_ratio=1.0)
    raw.loc[at & (raw.index.get_level_values(1) == "AAA"), ["O", "H", "L", "C"]] /= 2
    raw.loc[(raw.index.get_level_values(0).unique()[10], "AAA"), "split_ratio"] = 2.0
    book = t.book(t.node("hold", t.leaf(everywhere, size=0.4), slot="close_to_close", overlays=[t.rebalance("week_end")]))
    options = {"core": "rust_only", "corporate_action_policy": "raw_with_separate_actions"}

    def notes(data, **more):
        rows = run_backtest([pt.weights("Core", book)], data, CAPITAL, {**options, **more})
        rows = rows if isinstance(rows, list) else [rows]
        return rows, [item["message"] for item in rows[0]["build_warning_details"] if item["handler"] == "weights_split"]

    rows, (note,) = notes(raw)
    assert "'Core_book_open'" in note and "AAA on " in note and "split-adjusted" in note and note in pt.summary(rows)
    assert notes(raw.assign(split_ratio=1.0))[1] == []
    assert notes(raw, corporate_action_policy="none")[1] == []  # the column is no split of the run


def test_weights_above_what_the_account_may_hold_are_named_once():
    """150 % in AAA on a cash account holds 100 %: one info line with the size asked, the limit and the options."""
    rows = _run("LEVERED")
    (note,) = _cut_notes(rows)
    assert "'Book' asked for up to 150 % of the account" in note and "at most 100 %" in note
    assert "enable_leverage" in note and "max_leverage" in note and note in pt.summary(rows)
    assert "at most 120 %" in _cut_notes(_run("LEVERED", enable_leverage=True, max_leverage=1.2))[0]
    # a holding through the open counts at the open event: 80 % and, by day, 50 % more
    from photontest import tree as t
    from tests.weight_sleeve_fixtures import fixed

    def run(*nodes, **options):
        return [run_backtest([pt.weights("Core", t.book(*nodes))], _frame(), CAPITAL, {"core": "rust_only", **options})]

    hold = t.node("hold", t.leaf(fixed, size=0.8), slot="close_to_close")
    assert "up to 130 %" in _cut_notes(run(hold, t.node("day", t.leaf(fixed, symbol="BBB", size=0.5), slot="day")))[0]
    # nothing to say: within the limit, the whole account with costs, a short that pays for the rest
    assert not _cut_notes(_run("LEVERED", enable_leverage=True, max_leverage=2.0))
    full = t.node("full", t.leaf(fixed, size=1.0), slot="close_to_close")
    assert not _cut_notes(run(full, fee_model="commission", commission_rate=5.0))
    assert not _cut_notes(run(full, t.node("short", t.leaf(fixed, symbol="BBB", size=-0.3), slot="close_to_close"),
                              t.node("more", t.leaf(fixed, size=0.3), slot="close_to_close")))


def test_commissions_and_financing_follow_the_fills():
    rows = _run("LEVERED", fee_model="commission", commission_rate=10.0, account_type="margin",
                allow_negative_free_cash=True, enable_leverage=True, max_leverage=2.0,
                account_interest_model="balances_v1", margin_interest_rate_annual=0.08)
    fills = _fills(rows, "AAA")
    for _bar, _boundary, _symbol, quantity, price, commission in fills:
        assert commission == pytest.approx(0.001 * abs(quantity) * price)  # 10 bp
    # 150 % long at the first close: 1,500 shares at 100, so cash is 100,000 - 150,000 - 150 commission = -50,150,
    # which pays 8 % a year for the one calendar day to bar 1 (interest per day = rate / 365.25)
    assert fills[0][:5] == (0, "this_close", "AAA", 1500.0, 100.0)
    interest = np.asarray(rows[0]["account_interest_curve"], dtype=float)  # cumulative
    assert interest[1] == pytest.approx(-50_150.0 * 0.08 / 365.25)
    # the account reconciles on bar 1: cash after the fills, commissions and interest, plus the position at the close
    by_bar = [f for f in fills if f[0] <= 1]
    cash = CAPITAL - sum(q * p + c for _, _, _, q, p, c in by_bar) + interest[1]
    held = sum(q for _, _, _, q, _, _ in by_bar)
    assert _curve(rows)[1] == pytest.approx(cash + held * CLOSE["AAA"][1])


def test_summary_has_one_row_per_strategy_and_node_with_fills_and_trades():
    dip = pt.AdvancedStrategy(name="Dip", side="long", entry_setup="C < C[1]", exit_rule="bars_held >= 2",
                              max_positions=1, qty_type="percent", quantity=0.1)
    rows = _run("SLOTS", extra=(dip,), trackers=True)
    by_name = {row["strategy_name"]: row for row in rows}
    lines = pt.summary(rows).splitlines()
    assert lines[0].split("  ")[0] == "strategy" and lines[0].endswith("percentages of")
    shown = {line.split("  ")[0]: line for line in lines[1:]}
    nodes = [name for name, row in by_name.items() if row.get("is_tracker")]
    assert nodes and {"Book", "Dip", "whole account", *(f"{name} (tracker)" for name in nodes)} <= set(shown)
    assert f"{by_name['Book']['target']['metrics']['fill_count']:,} fills" in shown["Book"]
    assert f"{len(by_name['Dip']['trades'])} trades" in shown["Dip"] and " trades" not in shown["Book"]
    assert "trades, " in shown["whole account"] and shown["whole account"].endswith("the account")
    assert all(shown[f"{name} (tracker)"].endswith("its allocation") for name in nodes)
    for name in ("Book", "Dip"):
        stats = pt.calculate_metrics(by_name[name])
        for text in (f"{stats['ROR'] * 100:.2f}", f"{abs(stats['MaxDD']):.2f}", f"{stats['Sharpe']:.3f}",
                     f"{stats['NetProfit']:,.2f}", f"{stats['AvgExp']:.1f}", "the account"):
            assert text in shown[name], (name, text)
    assert "No static entry signals" not in pt.summary(rows)


def test_summary_of_one_book_counts_its_fills():
    (row,) = _run("SLOTS")
    table, *notes = pt.summary(row).split("\n\n")
    assert all(note.startswith("info: look-ahead was not checked") for note in notes)  # no "no entry signals" hint
    printed = dict(line.split() for line in table.splitlines()[2:])
    assert float(printed["Fills"]) == row["target"]["metrics"]["fill_count"] > 0 and "Trades" not in printed


def test_summary_prints_that_a_book_was_cut():
    rows = _run("SLOTS", trackers=True)
    note = {"stage": "info", "handler": "weights_cut", "message": "'Book' was cut"}
    for row in rows:
        row["build_warning_details"] = [*(row.get("build_warning_details") or ()), note]
    assert pt.summary(rows).count("info: 'Book' was cut") == 1 and "info: 'Book' was cut" in pt.summary(rows[0])


def test_a_hedge_adds_the_hedge_symbol_to_the_orders():
    rows = _run("HEDGED")  # the leaf holds only BBB (beta 0.5 to AAA); the hedge sells AAA
    hedge = _fills(rows, "AAA")
    # beta is known from row 5 (five returns); the book's warm-up (the hedge's 5 + 1) masks rows 0 to 5, so the first
    # AAA order is at the close of bar 6, -0.5 of the equity
    bar, boundary, _symbol, quantity, price, _fee = hedge[0]
    assert (bar, boundary) == (6, "this_close") and price == pytest.approx(CLOSE["AAA"][6])
    assert abs(quantity - (-0.5 * _curve(rows)[6] / CLOSE["AAA"][6])) <= 1.0


@pytest.mark.parametrize("book, test", [("PEEK", "cut test"), ("OPEN_LEAK", "cut test")])
def test_a_leak_in_a_leaf_stops_the_run(book, test):
    """(a) a planted shift(-1) and (b) a day weight reading the open it trades at, through a real run."""
    with pytest.raises(CausalCheckError, match=test):
        _run(book, causal_check="on")


def test_a_parameter_the_book_does_not_have_is_refused_with_the_ones_it_has():
    from photontest import tree as t
    from tests.weight_sleeve_fixtures import fixed

    def refused(book, **params):
        with pytest.raises(FeatureProviderError) as caught:
            run_backtest([pt.weights("Core", book, **params)], _frame(), CAPITAL, {"core": "rust_only"})
        return str(caught.value)

    book = t.book(t.node("hold", t.leaf(fixed, size=0.5), slot="close_to_close", overlays=[t.vol_target(0.1, 5)]))
    assert ("does not take hold__sise; it takes hold__size, hold__vol_target__lookback, hold__vol_target__max_scale, "
            "hold__vol_target__target, weight") in refused(book, hold__sise=0.4)
    big = t.book(*(t.node(f"n{i}", t.leaf(fixed, size=0.01), slot="close_to_close") for i in range(40)))
    text = refused(big, n33_size=0.4)  # a long list starts with the names nearest to the wrong one
    assert "it takes n33__size, " in text and text.endswith("and 21 more")


def test_a_failed_check_names_the_first_part_that_reads_ahead():
    """The leaf's own node before the nodes above it and the book, with a symbol the leaf holds (never the hedge)."""
    from photontest import tree as t
    from tests.weight_sleeve_fixtures import fixed

    def ahead(bars):  # BBB on days before a rise
        return (bars.C[["BBB"]].shift(-1) > bars.C[["BBB"]]).astype(float) * 0.5

    def ahead_overlay(weights, returns, bars):
        return weights.mul((returns.shift(-1) > 0).astype(float), axis=0)

    def ahead_event(slots, bars):
        return {name: weights.mul(bars.C["AAA"].shift(-1) / bars.C["AAA"], axis=0) for name, weights in slots.items()}

    def failure(leaf, overlays=(), events=()):
        book = t.book(t.node("top", t.node("fast", t.leaf(fixed)), t.node("slow", leaf), slot="close_to_close",
                             overlays=[*overlays, t.gross_cap(1.0)]), event_overlays=[*events, t.hedge("AAA", lookback=5)])
        with pytest.raises(CausalCheckError) as caught:
            run_backtest([pt.weights("Core", book)], _frame(), CAPITAL, {"core": "rust_only", "check_columns": True})
        return caught.value

    leak = failure(t.leaf(ahead))
    assert leak.cell["output"] == "slow_close" and leak.cell["symbol"] == "BBB"
    assert "first part that fails the look-ahead check is node 'slow' (leaf ahead)" in str(leak)
    leak = failure(t.leaf(fixed), overlays=[ahead_overlay])
    assert "first part that fails the look-ahead check is node 'top' (ahead_overlay, gross_cap)" in str(leak)
    leak = failure(t.leaf(fixed, symbol="BBB"), events=[ahead_event])
    assert "an event overlay fails it (ahead_event, hedge)" in str(leak)


def test_the_sleeve_runs_beside_a_rules_sleeve():
    rules = pt.AdvancedStrategy(name="Dip", side="long", entry_setup="C < MA(C, 5)", exit_rule="bars_held >= 3",
                                max_positions=1, qty_type="percent", quantity=0.2)
    rows = _run("HOLD", extra=[rules])
    names = {row.get("strategy_name") for row in rows}
    assert {"Book", "Dip"} <= names
    assert _fills(rows)


def _run_script(tmp_path, data: str, strategy: str):
    """Run an .rts script on the test bars (written as CSV) with ``data`` Data items and one ``strategy``."""
    from photontest.realtest_execution import run_rts

    out = _frame().reset_index().rename(columns={"date": "Date", "symbol": "Symbol", "O": "Open", "H": "High",
                                                 "L": "Low", "C": "Close", "V": "Volume"})
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    out.to_csv(tmp_path / "bars.csv", index=False)
    script = tmp_path / "book.rts"
    script.write_text(
        "Settings:\n    DataFile: bars.csv\n    StartDate: Earliest\n    EndDate: Latest\n    BarSize: Daily\n"
        f"    AccountSize: {CAPITAL:.0f}\n\n" + (f"Data:\n{data}\n" if data else "") + strategy)
    result = run_rts(str(script), mode="test", output_dir=tmp_path / "out", engine_options={"core": "rust_only"})
    assert result.core_path == "rust"
    return result.results


_BOOK_ITEMS = (f'    BookOpen: Column("{FIXTURES}:SLOTS", out = "book_open")\n'
               f'    BookClose: Column("{FIXTURES}:SLOTS", out = "book_close")\n')


def test_the_rts_fields_give_the_same_fills_as_the_python_sleeve(tmp_path):
    scripted = _fills(_run_script(tmp_path, _BOOK_ITEMS, "Strategy: Book\n    DynamicSizing: True\n"
                                  "    QtyType: Weight\n    TargetNextOpen: BookOpen\n    TargetThisClose: BookClose\n"))
    python = _fills(_run("SLOTS"))
    assert len(scripted) == len(python)
    for a, b in zip(scripted, python):
        # the script's prices are rounded to the cent, so a whole-share size can differ by one share
        assert a[:3] == b[:3] and abs(a[3] - b[3]) <= 1.0 and a[4] == pytest.approx(b[4], abs=0.006)


def test_rts_percent_targets_are_divided_by_100(tmp_path):
    def fills(qty_type, open_, close):
        return _fills(_run_script(tmp_path, "", f"Strategy: Book\n    DynamicSizing: True\n    QtyType: {qty_type}\n"
                                  f"    TargetNextOpen: {open_}\n    TargetThisClose: {close}\n"))

    weight = fills("Weight", "IIF(BarNum % 2 = 0, 0.25, 0.1)", "0.25")
    assert weight and weight == fills("Percent", "IIF(BarNum % 2 = 0, 25, 10)", "25")


def test_rts_event_formulas_keep_a_missing_value_as_hold(tmp_path):
    """RTS Max(0, x) keeps a missing x missing, as for Quantity: the close-to-close book holds through every open."""
    items = (f'    HoldOpen: Column("{FIXTURES}:HOLD", out = "book_open")\n'
             f'    HoldClose: Column("{FIXTURES}:HOLD", out = "book_close")\n')
    fills = _fills(_run_script(tmp_path, items, "Strategy: Book\n    DynamicSizing: True\n    QtyType: Weight\n"
                               "    TargetNextOpen: Max(0, HoldOpen)\n    TargetThisClose: Max(0, HoldClose)\n"))
    assert fills and {boundary for _, boundary, *_ in fills} == {"this_close"}


@pytest.mark.parametrize("fields, message", [
    ("    TargetNextOpen: 0\n", "both or neither"),
    ("    TargetNextOpen: 0\n    TargetThisClose: 0\n    Quantity: 1\n", "Quantity is not used"),
    ("    TargetNextOpen: 0\n    TargetThisClose: 0\n    EntryTime: ThisClose\n", "EntryTime is not used"),
])
def test_the_rts_target_fields_are_checked(fields, message, tmp_path):
    assert any(message in m for m in _import_errors(tmp_path, "Strategy: Book\n    DynamicSizing: True\n"
                                                               f"    QtyType: Weight\n{fields}"))


def _import_errors(tmp_path, strategy: str) -> list[str]:
    from photontest.rts_import import import_rts

    script = tmp_path / "case.rts"
    script.write_text("Settings:\n    DataFile: bars.csv\n\n" + strategy)
    return [note.message for note in import_rts(script, read_bars=False)[1] if note.level == "error"]


def test_rts_checks_read_the_event_formulas(tmp_path):
    errors = _import_errors(tmp_path, "Strategy: Book\n    DynamicSizing: True\n    QtyType: Weight\n"
                                      "    TargetNextOpen: NoSuchFunction(C)\n    TargetThisClose: Extern(@Nobody, C)\n")
    assert any("Unknown function 'nosuchfunction'" in m for m in errors), errors
    assert any("unknown strategy reference '@nobody'" in m for m in errors), errors


def test_rts_target_fields_and_weight_need_dynamic_sizing(tmp_path):
    text = ("Strategy: Rules\n    Side: Long\n    EntrySetup: 1\n    ExitRule: 1\n    Quantity: 1\n    QtyType: Weight\n"
            "    TargetNextOpen: 0\n    TargetThisClose: 0\n")
    messages = _import_errors(tmp_path, text)
    assert any("TargetNextOpen needs DynamicSizing" in m for m in messages)
    assert any("QtyType: Weight is a PhotonTest extension" in m for m in messages)


def test_the_examples_run(tmp_path, monkeypatch, capsys, real_engine_default):
    """examples/weight_books: the Python run, the data file and the .rts script."""
    import runpy
    import shutil
    from pathlib import Path

    from photontest.realtest_execution import run_rts

    folder = Path(__file__).resolve().parents[1] / "examples" / "weight_books"
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "sample_book")
    runpy.run_path(str(folder / "run_sample_book.py"), run_name="__main__")
    assert "Core   fills" in capsys.readouterr().out
    for name in ("make_sample_data.py", "sample_book.rts", "sample_book_parts.rts"):
        shutil.copy(folder / name, tmp_path / name)
    runpy.run_path(str(tmp_path / "make_sample_data.py"), run_name="__main__")
    result = run_rts(str(tmp_path / "sample_book.rts"), mode="test", output_dir=tmp_path / "out",
                     engine_options={"core": "rust_only"})
    assert result.core_path == "rust"
    assert {row.get("strategy_name") for row in result.results} >= {"Core", "Dip"}
    # the script's Node sections are the Python book: the same targets as its Column items
    text = (folder / "sample_book.rts").read_text()
    head, _, rest = text.partition("Include: sample_book_parts.rts")
    rest = rest[rest.index("Strategy: Core"):]
    (tmp_path / "column_book.rts").write_text(
        head + 'Data:\n    CoreOpen: Column("sample_book:SAMPLE_BOOK", out = "book_open")\n'
        '    CoreClose: Column("sample_book:SAMPLE_BOOK", out = "book_close")\n\n'
        + rest.replace("Weights: Core\n", "DynamicSizing: True\n    QtyType: Weight\n    TargetNextOpen: CoreOpen\n"
                       "    TargetThisClose: CoreClose\n"))
    python = run_rts(str(tmp_path / "column_book.rts"), mode="test", output_dir=tmp_path / "out2",
                     engine_options={"core": "rust_only"})

    def fills(rows):
        owner = next(row["target"] for row in rows if row.get("strategy_name") == "Core" and row.get("target"))
        return [(f["bar_index"], f["execution_boundary"], f["symbol"], f["signed_quantity"])
                for f in owner["external_fills"]]

    assert fills(result.results) and fills(result.results) == fills(python.results)


def test_the_sample_account_is_split_60_40_in_python_and_in_the_script(tmp_path, monkeypatch):
    """The split of examples/weight_books: the first fill of each sleeve by hand, and the same in both forms."""
    import runpy
    import shutil
    from pathlib import Path

    from photontest.realtest_execution import run_rts

    folder = Path(__file__).resolve().parents[1] / "examples" / "weight_books"
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "sample_book")
    from sample_book import SAMPLE_BOOK

    for name in ("make_sample_data.py", "sample_book.rts", "sample_book_parts.rts"):
        shutil.copy(folder / name, tmp_path / name)
    data = runpy.run_path(str(tmp_path / "make_sample_data.py"), run_name="__main__")["made_up_data"]()
    data = data.round(4)  # as the file has it
    script = {row.get("strategy_name"): row for row in
              run_rts(str(tmp_path / "sample_book.rts"), engine_options={"core": "rust_only"}).results}
    core = pt.weights("Core", SAMPLE_BOOK, weight=0.6)
    dip = pt.AdvancedStrategy(name="Dip", side="long", entry_setup="C < MA(C, 20) and C > MA(C, 200) and C[199] > 0",
                              entry_limit="C * 0.99", exit_rule="bars_held >= 5", max_positions=2, max_per_turn=1,
                              qty_type="percent", quantity=0.4 * 0.5)  # full averages and one entry a day, as a script
    python = {row["strategy_name"]: row for row in run_backtest([core, dip], data, CAPITAL, {"core": "rust_only"})}
    dates = pd.DatetimeIndex(python["Core"]["bar_dates"])

    # 40 %: here a dip is two positions of 50 % of it, so 20 % of the account at the limit, 1 % under the setup's close
    trade = python["Dip"]["trades"][0]
    entry = int(trade["entry_date"])
    limit = 0.99 * data.loc[(dates[entry - 1], trade["symbol"]), "C"]
    account = np.asarray(python["Dip"]["portfolio_equity_curve"], dtype=float)[entry - 1]
    assert trade["shares"] * limit == pytest.approx(0.4 * 0.5 * account, rel=0.001)
    assert trade["entry_price"] == pytest.approx(min(limit, data.loc[(dates[entry], trade["symbol"]), "O"]))
    # 60 %: the first close the book trades, its own weight (before the split) times 0.6, in shares at that close
    first = python["Core"]["target"]["external_fills"][0]
    day = dates[first["bar_index"]]
    assert first["execution_boundary"] == "this_close"
    own = pt.latest_weights(pt.weights("Core", SAMPLE_BOOK), data.loc[:day])["this_close"][first["symbol"]]
    assert own != 0 and first["signed_quantity"] == pytest.approx(
        0.6 * own * CAPITAL / data.loc[(day, first["symbol"]), "C"], rel=0.01)

    def near(rows):
        return [(*row[:-1], pytest.approx(row[-1], abs=2)) for row in rows]

    fills = [sorted((fill["bar_index"], fill["execution_boundary"], fill["symbol"], fill["signed_quantity"])
                    for fill in rows["Core"]["target"]["external_fills"])[:200] for rows in (script, python)]
    dips = [[(row["entry_date"], row["symbol"], row["shares"]) for row in rows["Dip"]["trades"]][:1]
            for rows in (script, python)]
    assert len(fills[0]) == 200 and fills[0] == near(fills[1]) and dips[0] == near(dips[1])


# --- trackers and late listings on the Rust target path (stage 1b-B) ------------------------------------------------

def test_node_trackers_run_on_their_own_books_and_leave_the_account_unchanged():
    alone = _run("SLOTS")
    tracked = _run("SLOTS", trackers=True)
    # the account is unchanged with trackers on: its fills (shares, prices, commissions) and its equity curve
    assert _fills(tracked) == _fills(alone)
    np.testing.assert_allclose(np.asarray(tracked[0]["portfolio_equity_curve"], dtype=float),
                               np.asarray(alone[0]["portfolio_equity_curve"], dtype=float), rtol=0, atol=1e-9)
    names = {row.get("strategy_name") for row in tracked}
    assert {"Book_hold", "Book_night", "Book_gap"} <= names


def test_a_symbol_listed_late_joins_the_book_after_its_warmup():
    rows = _run("HOLD_BOTH", _frame(late={"BBB": 10}))
    first_bbb = min(bar for bar, _, symbol, *_ in _fills(rows) if symbol == "BBB")
    assert first_bbb >= 10


# --- weight: the part of the account a sleeve trades ----------------------------------------------------------------


def test_weight_is_the_part_of_the_account_the_sleeve_trades():
    from photontest import tree as t
    from tests.weight_sleeve_fixtures import fixed

    book = t.book(t.node("hold", t.leaf(fixed, size=0.8), slot="close_to_close"),
                  t.node("night", t.leaf(fixed, symbol="BBB", size=0.6), slot="overnight"),
                  event_overlays=[t.interval_cap(overnight=1.0, day=1.0)])
    core = pt.weights("Core", book, weight=0.45, trackers=True)
    rows = run_backtest([core], _frame(), CAPITAL, {"core": "rust_only"})
    # by hand: the cap works on the book's own 140 % and cuts it to 100 %, then the sleeve takes 45 % of that:
    # AAA 0.8 / 1.4 * 45 % = 25.71 % of 100,000 at 100.00, BBB 19.29 % at 50.00
    fills = rows[0]["target"]["external_fills"]
    assert [(f["symbol"], f["signed_quantity"]) for f in fills[:2]] == [("AAA", 257.0), ("BBB", 385.0)]
    latest = pt.latest_weights(core, _frame())
    assert latest.loc["AAA"].tolist() == pytest.approx([0.8 / 1.4 * 0.45] * 2)
    assert latest.loc["BBB"].tolist() == pytest.approx([0.6 / 1.4 * 0.45, 0.0])
    # a tracker is its node alone, before any weight
    night = next(row for row in rows if row["strategy_name"] == "Core_night")
    assert night["target"]["fills"][0]["signed_quantity"] == 1200.0


def test_a_column_of_a_book_takes_no_weight_that_a_sleeve_would_lose():
    """``pt.weights`` takes the book out of a ``t.column``; the weight is said to ``pt.weights`` or stands in a spec."""
    from photontest import tree as t
    from tests.weight_sleeve_fixtures import fixed

    book = t.book(t.node("hold", t.leaf(fixed, size=0.5), slot="close_to_close"))
    with pytest.raises(TypeError, match="weight"):
        t.column(book, weight=0.45)
    sleeve = pt.weights("Core", t.column(book), weight=0.45)
    assert pt.latest_weights(sleeve, _frame()).loc["AAA"].tolist() == pytest.approx([0.225] * 2)


def test_weight_keeps_the_shares_of_a_rebalanced_node():
    """Between rebalance dates no order goes out: the drift counts the part of the account the node really is."""
    from photontest import tree as t
    from tests.weight_sleeve_fixtures import everywhere

    book = t.book(t.node("hold", t.leaf(everywhere, size=0.5), slot="close_to_close", overlays=[t.rebalance("week_end")]))
    fills = _fills([run_backtest([pt.weights("Core", book, weight=0.45)], _frame(), CAPITAL * 100, {"core": "rust_only"})])
    dates = pd.bdate_range("2024-01-02", periods=N)
    later = {dates[bar].day_name() for bar, _, _, shares, *_ in fills if bar > fills[0][0] and abs(shares) > 1}
    assert later == {"Friday"}


@pytest.mark.parametrize("weight", [0, -0.5, float("nan"), "half", True])
def test_a_weight_that_is_no_part_of_the_account_is_refused(weight):
    """By ``pt.weights`` itself; and by the run for a column a config lists, also beside a good sleeve of that book."""
    from photontest import tree as t
    from tests.weight_sleeve_fixtures import fixed

    book, refused = t.book(t.node("hold", t.leaf(fixed, size=0.5), slot="close_to_close")), "weight, the part of the account"
    with pytest.raises(ValueError, match=refused):
        pt.weights("Core", book, weight=weight)
    good, other = pt.weights("Good", book), pt.weights("Bad", book)
    for spec in other.columns:
        spec["config"]["params"] = {"weight": weight}
    with pytest.raises(FeatureProviderError, match=refused):
        run_backtest([good, other], _frame(), CAPITAL, {"core": "rust_only"})
