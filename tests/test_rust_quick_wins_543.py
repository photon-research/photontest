"""543 W1 quick wins: shapes the Rust core refused (or ran differently) where the Python loop runs.

- 50i rt_rank_mode="realtest": rank ties by symbol name; lowering and core had it, only the option gate refused.
- 66f qty_type="fraction": the order's dollars are the sizing cash (shared or the strategy's own) times Quantity.
- 66h HVol on a symbol with a single bar: no return, so missing (Rust used to stop the run).
- 65 accrue_funding on perpetuals without a funding_rate column: the Python engine's ValueError, raised once.
- 70(a) S.Number, S.StartEquity and S.Exposure in trading fields on intraday bars (Python runs them).
Parity is Rust (core="rust_only") == Python loop, exact.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.core.corpus import _frame
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from photontest.normalize import normalize_expression

pytest.importorskip("photon_rust_core")


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _run(strategies, frame, options, core, capital=100000.):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategies, frame.copy(), capital, {**options, "core": core, "bar_core": "off"})


def _equal_on_rust(strategies, frame, options, capital=100000.):
    loop = _run(strategies, frame, options, "python", capital)
    rust = _run(strategies, frame, options, "rust_only", capital)
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    report = compare_results(loop, rust, kind="case", exact=True)
    assert report.passed, report.text()
    return loop, rust


def _trades(result):
    rows = [row for row in _rows(result) if row.get("strategy_name") == "PORTFOLIO"] or _rows(result)
    return sorted((str(t.get("strategy") or rows[0].get("strategy_name")), t["symbol"], int(t["entry_date"]),
                   float(t["shares"])) for t in rows[0].get("trades") or [])


# ---------------------------------------------------------------- 50i rt_rank_mode realtest

def _tied_frame():
    """Four symbols; T00 is a copy of S00 and T01 of S01, so every rank has ties broken only by the mode."""
    base = _frame(np.random.default_rng(5431), pd.bdate_range("2024-01-02", periods=60), 2, gaps=False,
                  nan_fields=False)
    twins = base.rename(index=lambda s: "T" + s[1:] if isinstance(s, str) and s.startswith("S") else s, level="symbol")
    return pd.concat([base, twins]).sort_index()


def _ranked_book():
    return [AdvancedStrategy(name="R", side="long", entry_setup=normalize_expression("#Rank(ROC(C, 3)) <= 1",
                                                                                     source="realtest"),
                             setup_score="1", exit_rule="BarsHeld >= 2", qty_type="shares", quantity=10,
                             max_positions=2)]


def test_realtest_rank_mode_runs_on_rust_equal_to_python():
    options = {"rt_rank_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True}
    loop, _ = _equal_on_rust(_ranked_book(), _tied_frame(), options)
    # the tie rule decides the trades: rank 1 goes to the first name (S..), the default mode's average rank (1.5)
    # takes no one
    assert _trades(loop) and {t[1][0] for t in _trades(loop)} == {"S"}
    default = _run(_ranked_book(), _tied_frame(), {**options, "rt_rank_mode": "default"}, "python")
    assert _trades(default) != _trades(loop)


# ---------------------------------------------------------------- 66f qty_type fraction

def _fraction_book(entry_time="next_open"):
    common = dict(qty_type="fraction", entry_time=entry_time, max_positions=2)
    return [
        AdvancedStrategy(name="A", side="long", entry_setup="bar_num % 5 == 1", exit_rule="BarsHeld >= 3",
                         quantity=0.3, **common),
        AdvancedStrategy(name="B", side="short", entry_setup="bar_num % 4 == 2", exit_rule="BarsHeld >= 2",
                         quantity=0.25, **common),
        AdvancedStrategy(name="C", side="long", entry_setup="bar_num % 3 == 0", exit_rule="BarsHeld >= 1",
                         quantity_expr=normalize_expression("If(C > O, 0.2, 0.4)", source="realtest"), **common),
    ]


def _fraction_frame():
    return _frame(np.random.default_rng(5432), pd.bdate_range("2024-03-04", periods=50), 3, gaps=True,
                  nan_fields=False)


@pytest.mark.parametrize("shared_cash", [True, False], ids=["shared", "separate"])
@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
def test_fraction_quantity_runs_on_rust_equal_to_python(shared_cash, entry_time):
    options = {"selector_mode": "realtest", "shared_cash": shared_cash, "liquidate_on_end": True,
               "fee_model": "commission", "commission_fixed": 1.0}
    loop, _ = _equal_on_rust(_fraction_book(entry_time), _fraction_frame(), options)
    assert {t[0] for t in _trades(loop)} == {"A", "B", "C"}


def test_fraction_quantity_under_the_sequential_selector_stays_refused_on_rust():
    # [PY] the sequential selector sizes each order at its fill from the cash left after the bar's earlier fills
    # (_fill_scheduled_py); the core sizes at allocation, so a fraction order would buy more there
    options = {"selector_mode": "sequential", "liquidate_on_end": True}
    with pytest.raises(RustFallbackRefused, match="QtyType fraction with the sequential selector"):
        _run(_fraction_book(), _fraction_frame(), options, "rust_only")


def test_fraction_quantity_with_qty_final_and_fill_price_resizing():
    book = _fraction_book()
    book[0] = AdvancedStrategy(**{**book[0].__dict__, "qty_final": normalize_expression("Shares / 2",
                                                                                       source="realtest")})
    book[1] = AdvancedStrategy(**{**book[1].__dict__, "qty_price": "fill_price"})
    options = {"selector_mode": "realtest", "shared_cash": True, "liquidate_on_end": True}
    _equal_on_rust(book, _fraction_frame(), options)


def test_fraction_pyramid_adds_stay_refused_on_rust():
    # [PY] sizes a pyramid add from the cash at the add; the Rust add path sizes percent/shares/money only (row 47)
    strategy = AdvancedStrategy(name="P", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 4",
                                qty_type="fraction", quantity=0.2, allow_pyramid=True, max_pyramid=2,
                                max_positions=1)
    with pytest.raises(RustFallbackRefused, match="QtyType fraction with pyramiding"):
        _run([strategy], _fraction_frame(), {"selector_mode": "realtest", "liquidate_on_end": True}, "rust_only")


def test_fraction_quantity_on_a_strategy_clock_stays_refused_on_rust():
    # [PY] the compiler accepts only shares/percent entries on a scheduled clock and raises; Rust must not run it
    strategy = AdvancedStrategy(name="D", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1",
                                qty_type="fraction", quantity=0.2, max_positions=2, decision_timeframe="1d",
                                entry_time="next_open")
    with pytest.raises(ValueError, match="scheduled clock execution currently supports"):
        _run([strategy], _hourly_frame(), _HOURLY, "python")
    with pytest.raises(RustFallbackRefused, match="QtyType fraction on a strategy clock"):
        _run([strategy], _hourly_frame(), _HOURLY, "rust_only")


# ---------------------------------------------------------------- 66h HVol on a one-bar symbol

def _one_bar_symbol_frame():
    frame = _frame(np.random.default_rng(5433), pd.bdate_range("2024-01-02", periods=40), 3, gaps=False,
                   nan_fields=False)
    last = frame.xs("S00", level="symbol").iloc[-1:].copy()
    last["symbol"] = "NEW"
    return pd.concat([frame, last.set_index("symbol", append=True)]).sort_index()


def test_hvol_on_a_one_bar_symbol_is_missing_on_both_cores():
    from photontest.engine.rust.evalcheck import check_expressions
    checks = check_expressions(["HVOL(20)", "HVOL(C, 5)"], _one_bar_symbol_frame(), rel=0.0)
    unequal = {text: check for text, check in checks.items()
               if not (check.passed and check.nan_positions_agree and check.max_relative_difference == 0.0)}
    assert not unequal, unequal
    # a close entry: NEW's only bar (the last) decides an entry there, so its HVol value counts (0 would enter it)
    strategy = AdvancedStrategy(name="H", side="long", entry_setup="HVOL(5) < 80", setup_score="-HVOL(5)",
                                exit_rule="BarsHeld >= 1", qty_type="shares", quantity=5, max_positions=3,
                                entry_time="this_close")
    _equal_on_rust([strategy], _one_bar_symbol_frame(), {"liquidate_on_end": True})


# ---------------------------------------------------------------- 65 funding without funding_rate

_PERP_META = {symbol: {"asset_class": "crypto_linear_perp"} for symbol in ("S00", "S01")}


def _funding_case():
    strategy = AdvancedStrategy(name="F", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2",
                                qty_type="shares", quantity=1, max_positions=1)
    frame = _frame(np.random.default_rng(5434), pd.bdate_range("2024-01-02", periods=20), 2, gaps=False,
                   nan_fields=False)
    return [strategy], frame


@pytest.mark.parametrize("perp", [{"asset_class": "crypto_linear_perp"}, {"instrument_metadata_by_symbol": _PERP_META}],
                         ids=["asset-class", "metadata"])
def test_funding_without_a_funding_rate_column_raises_the_python_error_on_rust(perp, monkeypatch):
    # the Rust path raises the Python engine's own ValueError; no Python run follows
    import photontest.engine.run as run_module
    strategies, frame = _funding_case()
    with pytest.raises(ValueError, match="accrue_funding=True requires a 'funding_rate' matrix"):
        _run(strategies, frame, {"accrue_funding": True, **perp}, "python")
    calls = []
    original = run_module.run_simulation
    monkeypatch.setattr(run_module, "run_simulation", lambda *a, **k: calls.append(1) or original(*a, **k))
    for core in ("rust_only", "rust"):
        with pytest.raises(ValueError, match="accrue_funding=True requires a 'funding_rate' matrix"):
            _run(strategies, frame, {"accrue_funding": True, **perp}, core)
    assert not calls


def test_funding_checks_the_account_first_and_reads_a_library_funding_rate_as_python():
    from photontest.account_models import AccountModelError
    strategies, frame = _funding_case()
    # an account model that refuses the asset class: Python's account error, not the funding one, on every core
    for core in ("python", "rust_only"):
        with pytest.raises(AccountModelError, match="does not support asset_class"):
            _run(strategies, frame, {"accrue_funding": True, "account_model": "usdt_crypto_linear_perp"}, core)
    # a Library funding_rate item is the funding matrix Python reads: the Rust core leaves it to Python
    options = {"accrue_funding": True, "asset_class": "crypto_linear_perp", "library": {"funding_rate": "0.001"}}
    loop = _run(strategies, frame, options, "python")
    with pytest.raises(RustFallbackRefused, match="computed funding_rate matrix"):
        _run(strategies, frame, options, "rust_only")
    fallback = _run(strategies, frame, options, "rust")
    assert all(row.get("core_path") == "python" for row in _rows(fallback))
    assert compare_results(loop, fallback, kind="case", exact=True).passed


# ---------------------------------------------------------------- 70(a) intraday Number / StartEquity / Exposure

def _hourly_frame():
    rows = []
    for day in (6, 7, 8, 9, 10):
        for hour in (10, 11, 12, 13):
            for k, symbol in enumerate(("AAA", "BBB", "CCC")):
                c = 100.0 + day + hour / 10 + 3 * k + (0.7 if (day + hour + k) % 3 == 0 else 0.0)
                rows.append({"date": pd.Timestamp(f"2025-01-{day:02d} {hour}:00"), "symbol": symbol,
                             "O": c - 0.2, "H": c + 0.5, "L": c - 0.5, "C": c, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    # a held symbol's malformed bar: its close is missing (the mark carries)
    frame.loc[(pd.Timestamp("2025-01-08 11:00"), "BBB"), "C"] = np.nan
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


_HOURLY = {"timeframe": "1h", "bars_per_session": 4, "selector_mode": "realtest", "liquidate_on_end": True,
           "data_validation_mode": "off", "time_index_guard": "off"}
INTRADAY_FORMS = {"number": "100 + S.Number", "startequity": "S.StartEquity - 99900",
                  "exposure": "10 + 1000 * S.Exposure", "combined": "10 + 1000 * Combined(S.Exposure)"}


def _intraday_book(form):
    rt = lambda text: normalize_expression(text, source="realtest")  # noqa: E731
    # two fills a date on BBB (BarsHeld >= 2 on four bars a day), held over its missing close
    return [
        AdvancedStrategy(name="H", side="long", symbols=["BBB"], entry_setup="True", exit_rule="BarsHeld >= 2",
                         qty_type="shares", quantity=50, max_positions=1),
        AdvancedStrategy(name="Q", side="long", entry_setup="bar_num % 3 == 1", exit_rule="BarsHeld >= 4",
                         qty_type="shares", quantity_expr=rt(INTRADAY_FORMS[form]), max_positions=3),
    ]


@pytest.mark.parametrize("form", sorted(INTRADAY_FORMS))
def test_intraday_number_startequity_exposure_run_on_rust_equal_to_python(form):
    loop, _ = _equal_on_rust(_intraday_book(form), _hourly_frame(), _HOURLY)
    shares = {t[3] for t in _trades(loop) if t[0] == "Q"}
    if form == "startequity":
        assert shares == {100.0}  # the strategy's starting equity, 100,000 (not 0: the read happened)
    else:
        assert len(shares) > 1, shares  # the statistic is read, not a constant


def test_intraday_exposure_on_a_held_symbols_missing_close_equal_to_python():
    # R3.7: Q decides once, on the bar of BBB's missing close (held by G there): Python marks BBB at its fill price
    # on that formula row, not at the carried close
    book = _intraday_book("combined")
    book.insert(1, AdvancedStrategy(name="G", side="long", symbols=["BBB"], entry_setup="True",
                                    exit_rule="BarsHeld >= 12", qty_type="shares", quantity=30, max_positions=1))
    book[2] = AdvancedStrategy(**{**book[2].__dict__, "entry_setup": "bar_num == 10"})
    loop, _ = _equal_on_rust(book, _hourly_frame(), _HOURLY)
    sizes = {t[3] for t in _trades(loop) if t[0] == "Q"}
    assert len(sizes) == 1 and sizes != {10.0}, sizes  # one decision, and the exposure it read is not zero


@pytest.mark.parametrize("form", ["S.Entries", "S.WinPct", "S.Exits"])
def test_intraday_trade_count_statistics_stay_refused_on_both_cores(form):
    # 70(b) NATIVE-PENDING: RealTest's intraday period for trade counts is not measured
    book = _intraday_book("number")
    book[1] = AdvancedStrategy(**{**book[1].__dict__, "quantity_expr": normalize_expression(
        f"10 + {form}", source="realtest")})
    with pytest.raises(ValueError, match="intraday trading fields are unsettled"):
        _run(book, _hourly_frame(), _HOURLY, "python")
    with pytest.raises(RustFallbackRefused, match="daily data"):
        _run(book, _hourly_frame(), _HOURLY, "rust_only")


def _pacific_hourly_frame():
    """Naive hourly bars ending 15:00-19:00, declared America/Los_Angeles in the frame metadata only: each session
    crosses UTC midnight (16:00 PST)."""
    rows = []
    for day in (6, 7, 8, 9, 10):
        for hour in (15, 16, 17, 18, 19):
            for k, symbol in enumerate(("AAA", "BBB")):
                c = 100.0 + day + hour / 10 + 3 * k
                rows.append({"date": pd.Timestamp(f"2025-01-{day:02d} {hour}:00"), "symbol": symbol,
                             "O": c - 0.2, "H": c + 0.5, "L": c - 0.5, "C": c, "V": 1e6})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end", timezone="America/Los_Angeles")
    return frame


def _pacific_book(quantity, exit_rule="BarsHeld >= 1"):
    return [
        AdvancedStrategy(name="D", side="long", symbols=["BBB"], entry_setup="C > 0", exit_rule="BarsHeld >= 1",
                         qty_type="shares", quantity=10, max_positions=1, decision_timeframe="1d",
                         entry_time="next_open"),
        AdvancedStrategy(name="Q", side="long", symbols=["AAA"], entry_setup="bar_num % 3 == 1",
                         exit_rule=normalize_expression(exit_rule, source="realtest"), qty_type="shares", entry_time="this_close", max_positions=1,
                         quantity_expr=normalize_expression(quantity, source="realtest")),
    ]


_PACIFIC = {"timeframe": "1h", "liquidate_on_end": True, "data_validation_mode": "off", "time_index_guard": "off"}


@pytest.mark.parametrize("quantity, exit_rule", [("100 + S.Number", "BarsHeld >= 1"),
                                                ("100 + S.WinAmt", "BarsHeld >= 1"),
                                                ("100 + Combined(S.WinAmt)", "BarsHeld >= 1"),
                                                ("10", "RTBarDate > EntryDate")])
def test_intraday_day_count_on_a_metadata_timezone_stays_refused_on_rust(quantity, exit_rule):
    # Codex final: [PY] counts the local (Los Angeles) dates of the bar ends, the core UTC dates: a session crossing
    # UTC midnight is two days on the core. Refused up front; core="rust" falls back to the Python loop.
    book, frame = _pacific_book(quantity, exit_rule), _pacific_hourly_frame()
    with pytest.raises(RustFallbackRefused, match="bar ending on another day"):
        _run(book, frame, _PACIFIC, "rust_only")
    loop, fallback = _run(book, frame, _PACIFIC, "python"), _run(book, frame, _PACIFIC, "rust")
    assert all(row.get("core_path") == "python" for row in _rows(fallback))
    assert compare_results(loop, fallback, kind="case", exact=True).passed


@pytest.mark.parametrize("quantity", ["100 + S.StartEquity / 100000", "10 + 1000 * S.Exposure"])
def test_intraday_startequity_exposure_on_a_metadata_timezone_run_on_rust_equal_to_python(quantity):
    # no day count: the same values on both cores
    _equal_on_rust(_pacific_book(quantity), _pacific_hourly_frame(), _PACIFIC)
