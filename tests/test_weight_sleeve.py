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


def _run(book: str, frame=None, *, extra=(), trackers=False, **options):
    strategies, specs = pt.weights("Book", f"{FIXTURES}:{book}", trackers=trackers)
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
        _run(book)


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


def test_the_examples_run(tmp_path, monkeypatch, capsys):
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
    for name in ("make_sample_data.py", "sample_book.rts"):
        shutil.copy(folder / name, tmp_path / name)
    runpy.run_path(str(tmp_path / "make_sample_data.py"), run_name="__main__")
    result = run_rts(str(tmp_path / "sample_book.rts"), mode="test", output_dir=tmp_path / "out",
                     engine_options={"core": "rust_only"})
    assert result.core_path == "rust"
    assert {row.get("strategy_name") for row in result.results} >= {"Core", "Dip"}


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
