"""``Settings MinOrder: specs``: entries below the exchange minimum are refused.

The rule reads the ``specs`` minimums bound at each entry's decision bar (``sv__specs__min_qty``,
``sv__specs__market_min_qty``, ``sv__specs__min_notional``). A market order uses ``market_min_qty`` when present, every
other order ``min_qty``; both use ``min_notional`` with the order's limit, else stop, else decision close. An entry or a
pyramid add below a minimum is refused (``below_exchange_minimum``); exits and partial reductions never are. A
missing minimum checks nothing and warns once. Engine cases run on both cores and must agree.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import photontest.data_sources.datasets as datasets
from photontest.data_sources.datasets import MIN_ORDER_COLUMNS
from tests.test_dataset_binding import FakeProvider, _row

CORES = ("python", "rust_only")
DATES = pd.date_range("2025-01-01", periods=30, freq="D")
QTY, MARKET_QTY, NOTIONAL = MIN_ORDER_COLUMNS


def _frame(min_qty=np.nan, market_min_qty=np.nan, min_notional=np.nan, symbols=("AAA",)):
    """Flat daily bars (O = C = 10, H 11, L 8.5) with the bound specs columns; a minimum may be one value or one value
    per bar."""
    frames = []
    for symbol in symbols:
        index = pd.MultiIndex.from_product([DATES, [symbol]], names=["date", "symbol"])
        frames.append(pd.DataFrame({
            "O": 10.0, "H": 11.0, "L": 8.5, "C": 10.0, "V": 1e6,
            QTY: np.broadcast_to(np.asarray(min_qty, dtype=float), len(DATES)),
            MARKET_QTY: np.broadcast_to(np.asarray(market_min_qty, dtype=float), len(DATES)),
            NOTIONAL: np.broadcast_to(np.asarray(min_notional, dtype=float), len(DATES))}, index=index))
    frame = pd.concat(frames).sort_index()
    frame.attrs["timeframe"] = "1d"
    return frame


def _strategy(**fields):
    import photontest as pt

    base = dict(name="S", side="long", entry_setup="BarNum = 5", exit_rule="BarsHeld >= 3", max_positions=1,
                qty_type="shares", quantity=5, entry_time="next_open")
    return pt.AdvancedStrategy(**{**base, **fields})


def _run(strategy, frame, core, rule=True, capital=100_000, **options):
    import photontest as pt

    # The RealTest selector, as RTS scripts run (the Rust core runs NextOpen price orders only there).
    options = {"core": core, "timeframe": "1d", "include_refused_entries": True, "selector_mode": "realtest",
               **options}
    if rule:
        options.setdefault("min_order", "specs")
    result = pt.run_backtest_advanced_fast(strategy, frame, initial_capital=capital, options=options)
    assert core != "rust_only" or result.get("core_path") == "rust"
    return result


def _trades(result):
    return [(int(t["entry_date"]), int(t["exit_date"]), round(float(t["entry_price"]), 6),
             round(float(t["shares"]), 6)) for t in result["trades"]]


def _refused(result):
    return [row["cap_name"] for row in result.get("refused_entries") or () if "cap_name" in row]


def _both(strategy, frame, **options):
    out = {core: _run(strategy, frame, core, **options) for core in CORES}
    assert _trades(out["python"]) == _trades(out["rust_only"])
    assert _refused(out["python"]) == _refused(out["rust_only"])
    return out["rust_only"]


# -- the boundaries -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("quantity,fills", [(5, True), (4, False)])
def test_a_quantity_equal_to_the_minimum_passes_and_one_step_below_is_refused(quantity, fills):
    result = _both(_strategy(quantity=quantity, qty_round="1"), _frame(min_qty=5.0))
    assert bool(_trades(result)) is fills
    assert _refused(result) == ([] if fills else ["below_exchange_minimum"])


@pytest.mark.parametrize("quantity,fills", [(5, True), (4.9, False)])
def test_a_notional_equal_to_the_minimum_passes_and_below_is_refused(quantity, fills):
    # 5 x 10 = 50 is the minimum notional; 4.9 x 10 = 49 is below it.
    result = _both(_strategy(quantity=quantity), _frame(min_notional=50.0))
    assert bool(_trades(result)) is fills
    assert _refused(result) == ([] if fills else ["below_exchange_minimum"])


def test_a_market_order_reads_the_market_minimum_and_a_limit_order_the_normal_one():
    frame = _frame(min_qty=1.0, market_min_qty=10.0)
    market = _both(_strategy(), frame)
    assert _trades(market) == [] and _refused(market) == ["below_exchange_minimum"]
    limit = _both(_strategy(entry_limit="10.5"), frame)
    assert len(_trades(limit)) == 1 and _refused(limit) == []
    # Without a market minimum a market order reads min_qty.
    fallback = _both(_strategy(quantity=0.5), _frame(min_qty=1.0))
    assert _trades(fallback) == [] and _refused(fallback) == ["below_exchange_minimum"]


def test_the_notional_of_a_limit_and_a_stop_order_is_taken_at_its_own_price():
    # NextOpen price orders fill at the open (10) or not at all; the notional uses the order's own price.
    frame = _frame(min_notional=50.0)
    # A buy limit at 10.5 fills at the open 10: 4.9 x 10.5 = 51.45 passes (at the decision close it would be 49).
    limit = _both(_strategy(quantity=4.9, entry_limit="10.5"), frame)
    assert [(price, shares) for _, _, price, shares in _trades(limit)] == [(10.0, 4.9)] and _refused(limit) == []
    # A buy stop at 9.5 fills at the open 10: 5.2 x 9.5 = 49.4 is below 50 (at the decision close it would be 52).
    stop = _both(_strategy(quantity=5.2, entry_stop="9.5"), frame)
    assert _trades(stop) == [] and _refused(stop) == ["below_exchange_minimum"]
    assert len(_trades(_run(_strategy(quantity=5.2, entry_stop="9.5"), frame, "rust_only", rule=False))) == 1
    # A market order takes its decision close: 4.9 x 10 = 49.
    market = _both(_strategy(quantity=4.9), frame)
    assert _trades(market) == [] and _refused(market) == ["below_exchange_minimum"]


# -- the submission snapshot ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("before,after,fills", [(1.0, 100.0, True), (100.0, 1.0, False)])
def test_the_snapshot_at_the_decision_bar_decides_not_the_fill_bar(before, after, fills):
    control = _trades(_run(_strategy(), _frame(), "rust_only", rule=False))
    entry = control[0][0]  # the fill bar; the decision bar is the one before it
    minimum = np.where(np.arange(len(DATES)) < entry, before, after)
    result = _both(_strategy(), _frame(min_qty=minimum))
    assert bool(_trades(result)) is fills
    if fills:
        assert _trades(result) == control


def test_missing_history_checks_nothing_and_warns_once_naming_the_symbols():
    strategy = _strategy(entry_setup="BarNum = 5 or BarNum = 20")
    control = _trades(_run(strategy, _frame(), "rust_only", rule=False))
    assert len(control) == 2
    # No snapshot before bar 15 (NaN), then a minimum the order is below: the first entry is not checked.
    minimum = np.where(np.arange(len(DATES)) < 15, np.nan, 100.0)
    for core in CORES:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _run(strategy, _frame(min_qty=minimum), core)
        messages = [str(item.message) for item in caught if "MinOrder" in str(item.message)]
        assert len(messages) == 1 and messages[0].endswith(": AAA"), messages
        assert _trades(result) == control[:1] and _refused(result) == ["below_exchange_minimum"]


def test_a_symbol_not_in_specs_is_not_checked():
    frame = _frame(min_qty=100.0, symbols=("AAA", "BBB"))
    frame.loc[(slice(None), "BBB"), QTY] = np.nan
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _both(_strategy(max_positions=2, entry_setup="BarNum = 5"), frame)
    messages = {str(item.message) for item in caught if "MinOrder" in str(item.message)}
    assert len(messages) == 1 and messages.pop().endswith("are not checked: BBB")
    assert len(_trades(result)) == 1 and _refused(result) == ["below_exchange_minimum"]


# -- exits are never blocked ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("core", CORES)
def test_an_exit_below_the_opening_minimum_still_exits_in_full_and_a_partial_reduce_is_not_blocked(core):
    control = _trades(_run(_strategy(), _frame(), core, rule=False))
    entry = control[0][0]
    # The minimum rises above the position right after the entry decision: 5 shares are below 100 from then on.
    minimum = np.where(np.arange(len(DATES)) < entry, 1.0, 100.0)
    result = _run(_strategy(), _frame(min_qty=minimum, min_notional=np.where(minimum > 1, 1e6, 1.0)), core)
    assert _trades(result) == control  # the whole position exits
    partial = _strategy(exit_rule="BarsHeld = 1 or BarsHeld = 3", exit_qty="0.4", exit_time="next_open")
    plain = _trades(_run(partial, _frame(), core, rule=False))
    assert len(plain) == 2 and plain[0][3] == 2  # a 2-share reduce, then 40 % of the 3 left
    assert _trades(_run(partial, _frame(min_qty=minimum), core)) == plain


def test_a_pyramid_add_below_the_minimum_is_refused_and_the_entry_kept():
    strategy = _strategy(entry_setup="BarNum >= 5 and BarNum <= 8", exit_rule="BarsHeld >= 10", allow_pyramid=True,
                         max_pyramid=3, quantity=5)
    plain = _run(strategy, _frame(), "rust_only", rule=False)
    assert [t[3] for t in _trades(plain)] == [20]
    entry = _trades(plain)[0][0]
    minimum = np.where(np.arange(len(DATES)) < entry, 1.0, 100.0)  # every add is decided at or after the entry bar
    result = _both(strategy, _frame(min_qty=minimum))
    assert [t[3] for t in _trades(result)] == [5]
    # Each refused add is reported with the refused entries, on both cores (_both compares them).
    assert _refused(result) == ["below_exchange_minimum"] * 3


# -- review fixes (codex_p7b_review.md) -----------------------------------------------------------------------------


@pytest.mark.parametrize("core", CORES)
def test_same_bar_open_entries_are_refused(core):
    """Finding 1: an open fill on the decision row comes before that row's close-only specs."""
    with pytest.raises(ValueError, match="does not apply to same-bar open entries"):
        _run(_strategy(entry_time=None), _frame(), core, use_prev_bar_for_entries=False)
    assert len(_trades(_run(_strategy(), _frame(min_qty=1.0), core, use_prev_bar_for_entries=False))) == 1


HOURS = pd.date_range("2025-01-01 00:00", periods=20 * 24, freq="h")


def _hourly(drop=None, **minimums):
    """24/7 start-labelled hourly bars (O = C = 10, H 11, L 8.5) of AAA and BBB with the bound specs columns, as
    FlexData's crypto bars; ``drop`` removes one AAA bar."""
    index = pd.MultiIndex.from_product([HOURS, ["AAA", "BBB"]], names=["date", "symbol"])
    frame = pd.DataFrame({"O": 10.0, "H": 11.0, "L": 8.5, "C": 10.0, "V": 1e6,
                          QTY: minimums.get("min_qty", np.nan), MARKET_QTY: np.nan,
                          NOTIONAL: minimums.get("min_notional", np.nan)}, index=index)
    if drop is not None:
        frame = frame.drop(index=(drop, "AAA"))
    frame.attrs.update(timeframe="1h", bar_label="start")
    return frame


@pytest.mark.parametrize("minimums", [{"min_qty": 100.0}, {"min_notional": 60.0}])
def test_a_daily_order_whose_decision_day_misses_its_last_hourly_bar_keeps_the_known_minimum(minimums):
    """Finding 2: the rule reads the symbol's last known minimum and close, not the empty hourly cell."""
    strategy = _strategy(symbols=["AAA"], decision_timeframe="1d", entry_setup="BarNum = 5", exit_rule="BarsHeld >= 2")
    run = lambda frame, core, rule=True: _run(strategy, frame, core, rule, timeframe="1h",  # noqa: E731
                                              bars_per_session=24, bar_label="start")
    control = run(_hourly(), "rust_only", rule=False)
    assert len(_trades(control)) == 1
    entry = HOURS[_trades(control)[0][0]]  # the next day's first bar (00:00)
    last_bar = entry - pd.Timedelta(hours=1)  # the decision day's last hourly bar (23:00)
    gapped = _hourly(drop=last_bar, **minimums)
    assert _trades(run(gapped, "rust_only", rule=False)) == _trades(control)
    for core in CORES:
        result = run(gapped, core)
        assert _trades(result) == [] and _refused(result) == ["below_exchange_minimum"], core


@pytest.mark.parametrize("minimum,shares", [(100.0, None), (99.0, 99.0)])
def test_an_order_the_fee_clip_cuts_below_the_minimum_is_refused(minimum, shares):
    """Finding 3: 100 shares meet a 100-share minimum, the fee clip leaves 99 (1,000 cash, a 1.0 commission)."""
    strategy = _strategy(quantity=100.0, qty_round="1")
    options = dict(capital=1_000.0, fee_model="commission", commission_fixed=1.0, allow_negative_free_cash=False)
    for core in CORES:
        assert [t[3] for t in _trades(_run(strategy, _frame(), core, rule=False, **options))] == [99.0]
    result = _both(strategy, _frame(min_qty=minimum), **options)
    assert [t[3] for t in _trades(result)] == ([] if shares is None else [shares])
    assert _refused(result) == (["below_exchange_minimum"] if shares is None else [])


def test_a_refused_working_order_is_cancelled_at_once():
    """Finding 4: the stop rests from bar 5 (no cancel would keep it re-refused at each touch, holding the only slot);
    cancelled, it frees the slot and the bar 12 signal (a 1-share minimum) fills."""
    strategy = _strategy(entry_setup="BarNum = 5 or BarNum = 12", entry_time="intraday", entry_stop="10.5",
                         exit_rule="BarsHeld >= 3")
    minimum = np.where(np.arange(len(DATES)) < 10, 10.0, 1.0)
    plain = _trades(_run(strategy, _frame(), "rust_only", rule=False, entry_order_days=20))
    assert len(plain) == 2
    result = _both(strategy, _frame(min_qty=minimum), entry_order_days=20)
    assert _trades(result) == plain[1:]
    assert _refused(result) == ["below_exchange_minimum"]


def test_a_latent_market_order_below_the_minimum_does_not_hold_the_latent_slot():
    """Finding 6 (fill_latency_bars runs on the Python core only): the bar 5 order is refused at submission, so the
    bar 6 order (a 1-share minimum) takes the slot and fills."""
    strategy = _strategy(entry_setup="BarNum = 5 or BarNum = 6", exit_rule="BarsHeld >= 3")
    plain = _trades(_run(strategy, _frame(), "python", rule=False, fill_latency_bars=2))
    assert len(plain) == 1
    minimum = np.where(np.arange(len(DATES)) < 5, 10.0, 1.0)  # BarNum 5 is row 4
    result = _run(strategy, _frame(min_qty=minimum), "python", fill_latency_bars=2)
    assert len(_trades(result)) == 1 and _trades(result)[0][0] == plain[0][0] + 1
    assert _refused(result) == ["below_exchange_minimum"]


# -- fix check (codex_p7b_fixcheck.md) ------------------------------------------------------------------------------


def test_the_same_bar_guard_reads_options_and_strategies_as_the_engine_does():
    """Fix-check item 1: use_prev_bar_for_entries=0 is False to the engine; a strategy dict's entry_time counts."""
    with pytest.raises(ValueError, match="does not apply to same-bar open entries"):
        _run(_strategy(entry_time=None), _frame(), "python", use_prev_bar_for_entries=0)
    as_dict = dict(name="S", side="long", entry_setup="BarNum = 5", exit_rule="BarsHeld >= 3", max_positions=1,
                   qty_type="shares", quantity=5, entry_time="next_open")
    for core in CORES:
        assert len(_trades(_run(as_dict, _frame(min_qty=1.0), core, use_prev_bar_for_entries=False))) == 1


def _group_frame():
    """AAA (H 10.2: a 10.5 buy stop rests until row 7, H 11) with a 10-share minimum; BBB without one."""
    frame = _frame(min_qty=10.0, symbols=("AAA", "BBB"))
    frame.loc[(slice(None), "AAA"), "H"] = 10.2
    frame.loc[(DATES[7], "AAA"), "H"] = 11.0
    frame.loc[(slice(None), "BBB"), QTY] = 1.0
    return frame


def test_a_cancelled_working_order_frees_its_group_slot_for_a_this_close_entry():
    """Fix-check item 4: R's stop rests from row 5 and is refused at its row 7 touch; T (ThisClose on BBB, row 7)
    takes the one-position group's slot in the release pass, on both cores."""
    import photontest as pt

    rest = pt.AdvancedStrategy(name="R", side="long", entry_setup="BarNum = 5", exit_rule="BarsHeld >= 20",
                               entry_time="intraday", entry_stop="10.5", qty_type="shares", quantity=5,
                               max_positions=1, symbols=["AAA"])
    close = pt.AdvancedStrategy(name="T", side="long", entry_setup="BarNum = 8", exit_rule="BarsHeld >= 20",
                                entry_time="this_close", qty_type="shares", quantity=5, max_positions=1,
                                symbols=["BBB"])
    options = dict(core="python", timeframe="1d", include_refused_entries=True, allocator_mode="realtest",
                   entry_order_days=20, liquidate_on_end=True, min_order="specs",
                   stats_groups={"G": {"strategies": ["R", "T"], "max_positions": 1}})
    from tests.engine_corpus import result_items

    out = {}
    for core in CORES:
        result = pt.run_backtest_advanced_fast([rest, close], _group_frame(), initial_capital=100_000,
                                               options={**options, "core": core})
        out[core] = sorted((item.get("strategy_name"), int(t["entry_date"])) for item in result_items(result)
                           if item.get("strategy_name") != "PORTFOLIO" for t in item["trades"])
    assert out["python"] == out["rust_only"] == [("T", 7)], out


def test_a_pyramid_add_is_checked_before_its_volume_cap():
    """Fix-check item 8: a 100-share add meets a 100-share minimum; the volume cap fills 60 of it, as an entry."""
    strategy = _strategy(entry_setup="BarNum >= 5 and BarNum <= 6", exit_rule="BarsHeld >= 10", allow_pyramid=True,
                         max_pyramid=1, quantity=100.0, qty_round="1")
    frame = _frame(min_qty=100.0)
    frame["V"] = 600.0
    result = _both(strategy, frame, max_volume_participation=0.1)
    assert [t[3] for t in _trades(result)] == [120.0] and _refused(result) == []


def test_fill_feedback_partial_fill_books_the_reported_part():
    """Fix-check item 9: the 100-share order meets its 100-share minimum; the broker filled 60, so 60 are booked."""
    from photontest.engine.orders_mode import emit_next_bar_orders
    from photontest.engine.step_inputs import order_key
    from tests.engine_corpus import result_items

    strategy = _strategy(quantity=100.0, qty_round="1")
    entry = _trades(_run(strategy, _frame(), "rust_only", rule=False))[0][0]
    fills = [{"order_key": order_key("S", "AAA", DATES[entry], "entry", "buy", "market"), "filled_quantity": 60.0,
              "average_fill_price": 10.0}]
    booked = {}
    for core in CORES:  # fill feedback is an Orders replay input (the Rust core takes it in Orders mode)
        orders = emit_next_bar_orders([strategy], _frame(min_qty=100.0), 100_000.0, dict(
            core=core, timeframe="1d", selector_mode="realtest", min_order="specs", fill_corrections=fills))
        item, = [item for item in result_items(orders.result) if item.get("strategy_name") != "PORTFOLIO"]
        assert core == "python" or item.get("core_path") == "rust"
        booked[core] = [float(t["shares"]) for t in item["trades"]]
    assert booked["python"] == booked["rust_only"] == [60.0], booked


# -- without MinOrder -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("core", CORES)
def test_without_min_order_the_columns_change_nothing(core):
    strategy = _strategy(entry_setup="BarNum = 5 or BarNum = 12 or BarNum = 20")
    plain = _frame().drop(columns=list(MIN_ORDER_COLUMNS))
    reference = _run(strategy, plain, core, rule=False)
    bound = _run(strategy, _frame(min_qty=100.0, min_notional=1e6), core, rule=False)
    assert _trades(reference) == _trades(bound) and len(_trades(reference)) == 3
    np.testing.assert_array_equal(np.asarray(reference["equity_curve"]), np.asarray(bound["equity_curve"]))
    # MinOrder with minimums every entry meets is the same run too.
    met = _run(strategy, _frame(min_qty=1.0, min_notional=1.0), core)
    assert _trades(met) == _trades(reference) and _refused(met) == []


def test_bad_options_and_inputs_are_refused():
    with pytest.raises(ValueError, match="the only form is Settings MinOrder: specs"):
        _run(_strategy(), _frame(), "rust_only", rule=False, min_order="yes")
    with pytest.raises(ValueError, match="the data has no sv__specs__min_qty"):
        _run(_strategy(), _frame().drop(columns=[QTY]), "rust_only")
    import photontest as pt

    target = pt.AdvancedStrategy(name="T", side="long", exit_rule="0", position_mode="target", entry_setup="1",
                                 quantity=0.5, qty_type="percent")
    with pytest.raises(ValueError, match="does not apply to target"):
        _run(target, _frame(), "rust_only")


# -- RTS scripts ----------------------------------------------------------------------------------------------------


RTS_TIMES = pd.date_range("2025-01-01 00:00", periods=120, freq="h")
SPEC_FIELDS = ["tick_size", "lot_step", "min_qty", "max_qty", "market_lot_step", "market_min_qty", "market_max_qty",
               "min_notional", "onboard_date", "delivery_date"]


def _specs(rows):
    """specs records: (symbol, time, min_qty, market_min_qty, min_notional)."""
    out = pd.DataFrame([{"symbol": symbol, "time_end": pd.Timestamp(time), "available_at": pd.Timestamp(time),
                         "tick_size": 0.01, "lot_step": 0.001, "min_qty": qty, "max_qty": 1e6,
                         "market_lot_step": 0.001, "market_min_qty": market, "market_max_qty": 1e6,
                         "min_notional": notional, "onboard_date": np.nan, "delivery_date": np.nan}
                        for symbol, time, qty, market, notional in rows])
    return out


@pytest.fixture
def rts(tmp_path, monkeypatch):
    rows = []
    for symbol, base in (("AAAUSDT", 100.0), ("BBBUSDT", 0.5)):
        for k, t in enumerate(RTS_TIMES):
            close = base * (1 + 0.01 * np.sin(k / 3))
            rows.append([t.strftime("%Y-%m-%d"), t.strftime("%H:%M"), symbol, close, close * 1.01, close * 0.99,
                         close, 1000])
    pd.DataFrame(rows).to_csv(tmp_path / "bars.csv", index=False, header=False)
    # AAAUSDT: min notional 100 from the start (a 2,000 account at 4 % buys 80 USDT: refused); BBBUSDT: 5 USDT.
    specs = _specs([("AAAUSDT", "2024-12-01", 0.001, 0.001, 100.0), ("BBBUSDT", "2024-12-01", 1.0, 1.0, 5.0)])
    fake = FakeProvider([_row("specs", "point", "1d", "3650d", SPEC_FIELDS)], {"specs": specs})
    monkeypatch.setattr(datasets, "_PROVIDER", fake)
    return tmp_path


HEAD = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume
    BarSize: Hourly
    BarTimes: Start

Settings:
    StartDate: Earliest
    EndDate: Latest
    BarSize: Hourly
    AccountSize: 2000
"""

BODY = """
Strategy: P
    Side: Long
    EntrySetup: C > C[1]
    ExitRule: BarsHeld >= 3
    MaxPositions: 2
    QtyType: Percent
    Quantity: 4
    QtyRound: 0.001
"""

SCRIPT = HEAD + "    MinOrder: specs\n" + BODY


def _script(folder: Path, text: str, name: str = "s.rts") -> Path:
    path = folder / name
    path.write_text(text)
    return path


def _rts_trades(result):
    rows = [r for r in result.results if r.get("strategy_name") != "PORTFOLIO"][0]["trades"]
    return [(t["symbol"], int(t["entry_date"]), round(float(t["shares"]), 4)) for t in rows]


def _rts_refused(result):
    rows = result.refused_entries or []
    return sorted({(row["symbol"], row["cap_name"]) for row in rows if "cap_name" in row})


def test_rts_min_order_refuses_entries_below_min_notional_on_both_cores(rts):
    from photontest.realtest_execution import run_rts

    path = _script(rts, SCRIPT)
    results = {core: run_rts(path, engine_options={"core": core}, include_refused_entries=True) for core in CORES}
    assert results["rust_only"].core_path == "rust" and results["python"].core_path == "python"
    trades = _rts_trades(results["rust_only"])
    assert trades and trades == _rts_trades(results["python"])
    assert {symbol for symbol, _, _ in trades} == {"BBBUSDT"}
    assert _rts_refused(results["rust_only"]) == _rts_refused(results["python"]) == [
        ("AAAUSDT", "below_exchange_minimum")]
    plain = run_rts(_script(rts, HEAD + BODY, "plain.rts"), engine_options={"core": "rust_only"})
    assert {symbol for symbol, _, _ in _rts_trades(plain)} == {"AAAUSDT", "BBBUSDT"}


def test_import_binds_the_specs_minimums_and_sets_the_option(rts):
    from photontest.rts_import import import_rts

    config, notes = import_rts(_script(rts, SCRIPT))
    assert config["engine_options"]["min_order"] == "specs"
    assert config["datasets"]["requests"] == [["specs", "market_min_qty"], ["specs", "min_notional"],
                                              ["specs", "min_qty"]]
    assert set(config["engine_options"]["dataset_columns"]) == set(MIN_ORDER_COLUMNS)
    assert any("MinOrder: specs is a PhotonTest extension" in note.message for note in notes)
    plain, _ = import_rts(_script(rts, HEAD + BODY, "plain.rts"))
    assert "min_order" not in plain["engine_options"] and "datasets" not in plain


def test_check_accepts_min_order_and_lists_the_addition(rts):
    from photontest.rts_check import check_rts_with_additions

    path = _script(rts, SCRIPT)
    diagnostics, used, _ = check_rts_with_additions(path)
    assert not [d for d in diagnostics if d.severity == "error"], diagnostics
    assert "MinOrder" in [row.name for row, _ in used]
    diagnostics, _, _ = check_rts_with_additions(path, realtest=True)
    assert any("MinOrder is a PhotonTest addition" in d.message for d in diagnostics)


def test_a_bad_min_order_value_is_refused_at_check_and_import(rts):
    from photontest.rts_check import check_rts
    from photontest.rts_import import import_rts

    path = _script(rts, HEAD + "    MinOrder: yes\n" + BODY)
    assert any("the only form is Settings MinOrder: specs" in d.message for d in check_rts(path)
               if d.severity == "error"), check_rts(path)
    with pytest.raises(ValueError, match="the only form is Settings MinOrder: specs"):
        import_rts(path)


def test_min_order_with_a_dynamic_sizing_strategy_is_refused(rts):
    from photontest.rts_import import import_rts

    text = SCRIPT.replace("    QtyType: Percent\n", "    DynamicSizing: True\n    QtyType: Percent\n")
    _, notes = import_rts(_script(rts, text))
    assert any(note.level == "error" and "does not apply to DynamicSizing" in note.message for note in notes), notes


def test_runs_with_and_without_min_order_never_share_a_result(rts):
    from photontest.rts_variants import reusable_data_used

    assert reusable_data_used(_script(rts, SCRIPT)) is None  # a dataset read always runs again
