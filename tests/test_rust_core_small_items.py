"""PhotonTest item 5 (smaller items, 2026-11-27): forms lifted or fixed on the Rust core, with explicit cores
(core="python" vs core="rust_only", core_path asserted) and hand-checked values."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")


def _rows(result):
    return result if isinstance(result, list) else [result]


def _daily(closes, symbols=("A",)):
    dates = pd.bdate_range("2024-01-02", periods=len(closes))
    parts = []
    for sym in symbols:
        c = np.asarray(closes, dtype=float)
        parts.append(pd.DataFrame(dict(date=dates, symbol=sym, O=c, H=c + .5, L=c - .5, C=c, V=1e6)))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1d"
    return frame


def _both(strategies, frame, options, capital=10_000.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = run_backtest(strategies(), frame, capital, {**options, "core": "python"})
        candidate = run_backtest(strategies(), frame, capital, {**options, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" for row in _rows(candidate))
    assert all(row.get("core_path") != "rust" for row in _rows(reference))
    return reference, candidate


def _entries(result):
    return sorted((t["symbol"], t["entry_date"], t["exit_date"]) for row in _rows(result) for t in row["trades"])


# ---- item 1: MOD and floor division ------------------------------------------------------------------------------

_CLOSE_OPTIONS = dict(timeframe="1d", selector_mode="realtest", use_prev_bar_for_entries=False, liquidate_on_end=True)
# closes 100, 103, 107, 112, 111, 120, 121, 126: C // 5 = 20, 20, 21, 22, 22, 24, 24, 25
_CLOSES = [100., 103., 107., 112., 111., 120., 121., 126.]


@pytest.mark.parametrize("setup, exit_rule, expected", [
    # the bucket C // 5 rises on bars 2, 3, 5 and 7; a one-bar hold exits at the next close, where the cell is still
    # held, so the bar-3 setup does not enter
    ("(C // 5) > (C[1] // 5)", "BarsHeld >= 1", [("A", 2, 3), ("A", 5, 6), ("A", 7, 7)]),
    # computed operand: (C - C[2]) // 3 is 2, 3, 1, 2, 3, 2 on bars 2..7 (7, 9, 4, 8, 10, 6 // 3): setups on bars
    # 2, 3, 5, 6 and 7; the bar-3 and bar-6 ones meet the held cell
    ("((C - C[2]) // 3) >= 2", "BarsHeld >= 1", [("A", 2, 3), ("A", 5, 6), ("A", 7, 7)]),
    # floor division of a position value: BarsHeld // 2 reaches 1 two bars after the entry
    ("BarNum == 1", "(BarsHeld // 2) >= 1", [("A", 0, 2)]),
    # RealTest MOD keeps the dividend's sign: BarNum MOD 3 == 0 on BarNum 3 and 6 (bars 2 and 5)
    ("(BarNum MOD 3) == 0", "BarsHeld >= 1", [("A", 2, 3), ("A", 5, 6)]),
])
def test_floor_division_and_mod_run_on_rust(setup, exit_rule, expected):
    def strategies():
        return [AdvancedStrategy(name="a", side="long", entry_setup=setup, entry_time="this_close",
                                 exit_rule=exit_rule, exit_time="this_close", qty_type="shares", quantity=1,
                                 max_positions=2)]
    reference, candidate = _both(strategies, _daily(_CLOSES), _CLOSE_OPTIONS)
    assert _entries(candidate) == expected
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


def test_floor_division_in_a_self_referencing_library_item_runs_on_rust():
    # counter = counter[1] + (C // 10) - (C[1] // 10): the running change of the tens bucket, 0 at the start;
    # buckets 10, 10, 10, 11, 11, 12, 12, 12: counter 0, 0, 0, 1, 1, 2, 2, 2, so counter == 1 first on bar 3
    def strategies():
        return [AdvancedStrategy(name="a", side="long", entry_setup="counter == 1", entry_time="this_close",
                                 exit_rule="BarsHeld >= 1", exit_time="this_close", qty_type="shares", quantity=1,
                                 max_positions=1)]
    options = {**_CLOSE_OPTIONS, "library": {
        "counter": "If(IsNaN(counter[1]), 0, counter[1] + (C // 10) - (C[1] // 10))"}}
    reference, candidate = _both(strategies, _daily(_CLOSES), options)
    assert _entries(candidate) == [("A", 3, 4)]
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


# ---- item 2: BarTime on a late-listing symbol ---------------------------------------------------------------------

def _hourly_late(label, late=31, n=72):
    starts = pd.date_range("2024-01-02 00:00", periods=n, freq="1h")
    stamps = starts if label == "start" else starts + pd.Timedelta("1h")
    parts = []
    for j, sym in enumerate(["A", "B"]):
        idx = stamps[late:] if sym == "B" else stamps
        c = 100. + j * 10 + np.arange(len(idx)) * 0.1
        parts.append(pd.DataFrame(dict(date=idx, symbol=sym, O=c, H=c + 1, L=c - 1, C=c, V=1000.)))
    frame = pd.concat(parts).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label=label)
    return frame


@pytest.mark.parametrize("session", [False, True])
@pytest.mark.parametrize("label", ["start", "end"])
def test_bar_time_on_a_late_listing_symbol(label, session):
    # B lists at 07:00 on January 3 (grid row 31). BarTime is the bar's end (the bar's start on start-labelled bars
    # without a session, B4_OWN_BAR_LOOKBACK_DESIGN): the bar ending (starting) at 13:00 reads 1300 and the entry
    # fills at the next bar's open, grid rows 13, 37 and 61 (14, 38, 62); B's first is its 7th (8th) bar.
    # Could not reproduce a wrong BarTime on current main (plain, named session, timezone, 4h clock, calendar): this
    # pins the right answer.
    def strategies():
        return [AdvancedStrategy(name="T", side="long", entry_setup="BarTime = 1300", exit_rule="BarsHeld >= 1",
                                 qty_type="shares", quantity=1., max_positions=5,
                                 **({"session": "day"} if session else {}))]
    options = dict(timeframe="1h", bar_label=label, selector_mode="realtest", liquidate_on_end=True,
                   time_index_guard="off", bar_core="off",
                   **({"sessions": {"day": "8:00 - 16:00"}} if session else {}))
    reference, candidate = _both(strategies, _hourly_late(label), options)
    entries = sorted((t["symbol"], t["entry_date"], round(t["entry_price"], 4)) for t in candidate["trades"])
    if label == "start" and not session:
        assert entries == [("A", 14, 101.4), ("A", 38, 103.8), ("A", 62, 106.2), ("B", 38, 110.7), ("B", 62, 113.1)]
    else:
        assert entries == [("A", 13, 101.3), ("A", 37, 103.7), ("A", 61, 106.1), ("B", 37, 110.6), ("B", 61, 113.0)]
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


# ---- item 3: same-close exit cash release -------------------------------------------------------------------------

def _release_frame():
    """A and B flat at 100. A's setup on bar 0; A's static exit and B's setup on bar 2."""
    frame = _daily([100.] * 6, symbols=("A", "B"))
    dates = frame.index.get_level_values("date").unique()
    frame["sigA"], frame["sigB"], frame["exA"] = 0., 0., 0.
    frame.loc[(dates[0], "A"), "sigA"] = 1.
    frame.loc[(dates[2], "A"), "exA"] = 1.
    frame.loc[(dates[2], "B"), "sigB"] = 1.
    return frame


@pytest.mark.parametrize("quantity, commission, a_shares, b_rust, b_python", [
    # A buys 900 (90% of 100,000) and leaves 10,000 cash. At the bar-2 close A's static ThisClose exit releases its
    # slot and B's ThisClose entry asks for 900: Rust sizes it against 10,000 + A's 90,000 proceeds and buys 900;
    # [PY] clips it to the 10,000 held before the exit and buys 100.
    (.9, None, 900., 900., 100.),
    # All in with a $10 commission: A buys 999 (99,900 + 10 fits 100,000) and leaves 90; A's exit brings
    # 99,900 - 10, so cash is 99,980 at B's fill and B buys 999 (the fill's fee clip on the live cash takes the exit's
    # commission, which the allocation did not know); [PY] has 90 at allocation and buys none.
    (1., "10", 999., 999., None),
])
def test_same_close_exit_proceeds_size_the_released_entries(quantity, commission, a_shares, b_rust, b_python):
    def strategies():
        return [AdvancedStrategy(name="S", side="long", entry_setup="sigA or sigB", entry_time="this_close",
                                 exit_rule="exA", exit_time="this_close", qty_type="percent", quantity=quantity,
                                 max_positions=1, **({"commission": commission} if commission else {}))]
    options = dict(timeframe="1d", selector_mode="realtest", allocator_mode="realtest", liquidate_on_end=True,
                   use_prev_bar_for_entries=False, qty_round_step=1., fee_model="commission",
                   stats_groups={"all": {"members": ["ALL"], "max_positions": 5}})  # a group cap turns the release on
    reference, candidate = _both(strategies, _release_frame(), options, capital=100_000.0)

    def trades(result):
        return [(t["symbol"], t["entry_date"], t["exit_date"], t["shares"]) for t in _rows(result)[0]["trades"]]
    assert trades(candidate) == [("A", 0, 2, a_shares), ("B", 2, 5, b_rust)]
    assert trades(reference)[0] == ("A", 0, 2, a_shares)
    assert [t[3] for t in trades(reference)[1:]] == ([b_python] if b_python else [])



def test_same_close_exit_proceeds_not_projected_under_sqrt_impact():
    # Codex fix check: with sqrt_impact the exit's price depends on its own fill size, so the projected proceeds could
    # overstate the cash; Rust keeps the pre-exit budget there, as [PY] does (B is clipped to the cash before A's exit)
    def strategies():
        return [AdvancedStrategy(name="S", side="long", entry_setup="sigA or sigB", entry_time="this_close",
                                 exit_rule="exA", exit_time="this_close", qty_type="percent", quantity=.9,
                                 max_positions=1)]
    options = dict(timeframe="1d", selector_mode="realtest", allocator_mode="realtest", liquidate_on_end=True,
                   use_prev_bar_for_entries=False, qty_round_step=1., fee_model="commission",
                   slippage_model="sqrt_impact", slippage_model_coef=.1,
                   stats_groups={"all": {"members": ["ALL"], "max_positions": 5}})
    reference, candidate = _both(strategies, _release_frame(), options, capital=100_000.0)
    shares = [[t["shares"] for t in _rows(result)[0]["trades"] if t["symbol"] == "B"] for result in (candidate, reference)]
    assert shares[0] and shares[0][0] < 200.
    assert shares[0] == shares[1]

# ---- item 6: a supplied Daily source missing one day --------------------------------------------------------------

def test_a_daily_source_missing_one_day_runs_on_rust():
    # KNOWN_BUGS Daily-Source-Gap-1: Python refuses it (no live or paper reach: live refuses supplied timeframe sources)
    from photontest.engine.core import corpus

    def case():
        strategies, frame, options, capital = corpus.coarse_case(0, "open")
        daily = options["tf_data"]["1d"]
        attrs = dict(daily.attrs)
        days = daily.index.get_level_values(0).unique()
        daily = daily.drop([(days[4], daily.index.get_level_values(1)[0])])
        daily.attrs.update(attrs)
        return strategies, frame, {**options, "tf_data": {**options["tf_data"], "1d": daily}}, capital

    strategies, frame, options, capital = case()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        candidate = run_backtest(strategies, frame, capital, {**options, "core": "rust_only"})
        assert all(row.get("core_path") == "rust" for row in _rows(candidate))
        assert sum(len(row["trades"]) for row in _rows(candidate)) == 5
        strategies, frame, options, capital = case()
        with pytest.raises(ValueError, match="multiple scheduled decisions resolve to one execution row"):
            run_backtest(strategies, frame, capital, {**options, "core": "python"})


# ---- item 5: speed, outputs unchanged -----------------------------------------------------------------------------

def test_rts_session_day_marks_equal_the_pandas_reshape():
    # _rts_session_days builds each symbol's last known close at a session's end on arrays; it must equal
    # data.C.unstack('symbol').reindex(dates).ffill().iloc[last].stack(future_stack=True), with a late listing, an
    # interior hole, a missing value, a bar outside the report window and a symbol with no bar in it
    from photontest.realtest_execution import _rts_session_days

    dates = pd.date_range("2024-01-02 00:00", periods=12, freq="6h")
    rows = [(d, "AAA", 100. + k) for k, d in enumerate(dates) if k != 5]
    rows += [(d, "BBB", np.nan if k == 11 else 50. + k) for k, d in enumerate(dates) if k >= 6]
    rows += [(dates[0] - pd.Timedelta("6h"), "CCC", 7.), (dates[3], "AAB", 9.)]
    data = pd.DataFrame(rows, columns=["date", "symbol", "C"]).set_index(["date", "symbol"]).sort_index()
    labels = [int(d.strftime("%Y%m%d")) for d in dates]
    results = [dict(strategy_name="s", session_labels=labels, equity_curve=np.ones(len(dates)), trades=[])]
    days = _rts_session_days(results, {}, dates, data)[3]
    last = np.r_[np.asarray(labels[1:]) != np.asarray(labels[:-1]), True]
    close = data.C.unstack("symbol").reindex(dates).ffill().iloc[last].set_axis(
        pd.DatetimeIndex(pd.to_datetime(pd.Series(labels)[last].astype(str), format="%Y%m%d")))
    close.index.name = "date"
    pd.testing.assert_frame_equal(days, close.stack(future_stack=True).rename("C").to_frame())
    assert days.loc[(pd.Timestamp("2024-01-04"), "BBB"), "C"] == 60.  # the NaN on the last row carries row 10


# ---- fix round (Codex review of small items) ----------------------------------------------------------------------

def _release_case(strategies, extra):
    options = dict(timeframe="1d", selector_mode="realtest", allocator_mode="realtest", liquidate_on_end=True,
                   use_prev_bar_for_entries=False, qty_round_step=1., fee_model="commission", **extra)
    return _both(strategies, _release_frame(), options, capital=100_000.0)


def _named_trades(result):
    return {row.get("strategy_name"): [(t["symbol"], t["entry_date"], t["shares"]) for t in row["trades"]]
            for row in _rows(result) if row.get("strategy_name") != "PORTFOLIO"}


def _releasing(**overrides):
    spec = dict(name="S", side="long", entry_setup="sigA or sigB", entry_time="this_close", exit_rule="exA",
                exit_time="this_close", qty_type="percent", quantity=.9, max_positions=1)
    return AdvancedStrategy(**{**spec, **overrides})


_GROUP = {"all": {"members": ["ALL"], "max_positions": 5}}


@pytest.mark.parametrize("shared, b_rust, b_python", [(True, 4., 1.), (False, 1., 1.)])
def test_review1_release_cash_stays_in_its_own_account(shared, b_rust, b_python):
    # $1,000 account, two sleeves of $500. SA buys 5 A, SB buys 4 C at $100 on bar 0. At the bar-2 close SA's A exits
    # (a release) and SB asks for 4 B. Shared cash: Rust counts SA's $500 proceeds (cash 100 + 500 = 600, 4 shares);
    # separate cash: SB has only its own $100 and buys 1 on both cores (the proceeds are SA's).
    frame = _daily([100.] * 6, symbols=("A", "B", "C"))
    dates = frame.index.get_level_values("date").unique()
    frame["sig"], frame["ex"] = 0., 0.
    for key in ((dates[0], "A"), (dates[0], "C"), (dates[2], "B")):
        frame.loc[key, "sig"] = 1.
    frame.loc[(dates[2], "A"), "ex"] = 1.

    def strategies():
        common = dict(side="long", entry_setup="sig", entry_time="this_close", exit_rule="ex", exit_time="this_close",
                      qty_type="shares", allocation=.5)
        return [AdvancedStrategy(name="SA", symbols=["A"], quantity=5, max_positions=1, **common),
                AdvancedStrategy(name="SB", symbols=["B", "C"], quantity=4, max_positions=2, **common)]
    options = dict(timeframe="1d", selector_mode="realtest", allocator_mode="realtest", liquidate_on_end=True,
                   use_prev_bar_for_entries=False, qty_round_step=1., shared_cash=shared, stats_groups=_GROUP)
    reference, candidate = _both(strategies, frame, options, capital=1_000.0)
    assert _named_trades(candidate)["SB"] == [("B", 2, b_rust), ("C", 0, 4.)]
    assert _named_trades(reference)["SB"] == [("B", 2, b_python), ("C", 0, 4.)]


def test_review2_a_release_with_an_exit_stop_keeps_the_cash_before_the_exit():
    # an ExitStop (or ExitLimit) may fill first, perhaps partly: the exit is not projected, so B is sized against the
    # 10,000 held before it, as Python (100 shares)
    reference, candidate = _release_case(lambda: [_releasing(exit_stop="FillPrice * 0.5")], dict(stats_groups=_GROUP))
    assert _named_trades(candidate)["S"] == [("A", 0, 900.), ("B", 2, 100.)] == _named_trades(reference)["S"]


def test_review3_a_tracker_exit_moves_no_real_cash():
    # a tracker shorts 900 A on bar 0 and covers at the bar-2 close; it posts no account cash, so the real R still
    # buys 900 B (90% of 100,000) there, as Python (a projected cover would have left 10,000: 100 shares)
    def strategies():
        return [_releasing(name="T", side="short", symbols=["A"], entry_setup="sigA", is_tracker=True,
                           qty_type="shares", quantity=900),
                _releasing(name="R", symbols=["B"], entry_setup="sigB")]
    reference, candidate = _release_case(strategies, dict(stats_groups=_GROUP, allow_multi_strategy_same_symbol=True))
    assert _named_trades(candidate)["R"] == [("B", 2, 900.)] == _named_trades(reference)["R"]


def test_review4_a_min_free_cash_floor_keeps_the_cash_before_the_exit():
    # with a MinFreeCash floor the release adds no cash (the floor check reads the cash before the exit): B is clipped
    # to the 10,000 held and then leaves 0 under the 10,000 floor, so it is refused on both cores
    group = {"all": {"members": ["ALL"], "max_positions": 5, "min_free_cash": 10_000.}}
    reference, candidate = _release_case(lambda: [_releasing()], dict(stats_groups=group))
    assert _named_trades(candidate)["S"] == [("A", 0, 900.)] == _named_trades(reference)["S"]


def test_review5_a_default_clock_daily_symbol_is_not_expanded_into_a_session():
    # Daily-only A asks for Session "mixed", Daily-only B runs on its default clock; "mixed" has overlapping rows for
    # B, which only matters if B were expanded into it (the batched expansion raised "named session windows overlap
    # for symbol B"). Trades as at the base commit: entries on the first two sessions' last fine bars (rows 6 and 12)
    days = pd.bdate_range("2025-01-06", periods=3)
    slots = ((8, 30), (9, 0), (9, 30), (10, 0), (10, 30), (11, 0))
    stamps = pd.DatetimeIndex([d + pd.Timedelta(hours=h, minutes=m) for d in days for h, m in slots]).tz_localize("UTC")
    close = 50 + np.arange(len(stamps)) * .1
    fine = pd.DataFrame(dict(O=close, H=close + .2, L=close - .2, C=close, V=1e5),
                        index=pd.MultiIndex.from_product([stamps, ["FINE"]], names=["date", "symbol"]))
    fine.attrs.update(timeframe="30m", bar_label="end", session="mixed")
    parts = [pd.DataFrame(dict(O=c, H=c + 1, L=c - 1, C=c, V=1e5),
                          index=pd.MultiIndex.from_product([days, [s]], names=["date", "symbol"]))
             for s, c in (("A", np.array([40., 41., 42.])), ("B", np.array([50., 51., 52.])))]
    daily = pd.concat(parts).sort_index()
    daily.attrs.update(timeframe="1d", bar_label="end", session="mixed")

    def strategies():
        common = dict(side="long", decision_timeframe="1d", entry_setup="C > 0", exit_rule="BarsHeld >= 1",
                      qty_type="shares", quantity=5)
        return [AdvancedStrategy(name="a", symbols=["A"], session="mixed", **common),
                AdvancedStrategy(name="b", symbols=["B"], **common)]
    options = dict(timeframe="30m", bar_label="end", time_index_guard="off", liquidate_on_end=True,
                   sessions={"mixed": "08:00 - 11:00, B 08:00 - 10:00, B 09:00 - 11:00"}, tf_data={"1d": daily})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        candidate = run_backtest(strategies(), fine, 10_000.0, {**options, "core": "rust_only"})
    assert all(row.get("core_path") == "rust" for row in _rows(candidate))
    assert _named_trades(candidate) == {"a": [("A", 6, 5.), ("A", 12, 5.)], "b": [("B", 6, 5.), ("B", 12, 5.)]}


def test_review6_floor_division_of_a_market_value_in_a_runtime_formula_is_refused():
    # [PY]'s runtime formula floors C[99] // 1 as a scalar and raises on the missing quotient; the core would read NaN
    # from a column and place the exit, so it keeps a named refusal (a position value's own // runs, test above)
    from photontest.engine.rust.dispatch import RustFallbackRefused

    strategy = AdvancedStrategy(name="a", side="long", entry_setup="BarNum == 1", entry_time="this_close",
                                exit_rule="PositionSum(C) > 0 and IsNaN(C[99] // 1)", exit_time="next_open",
                                qty_type="shares", quantity=1, max_positions=1)
    with pytest.raises(RustFallbackRefused, match="floor division of a market value inside a runtime formula"):
        run_backtest([strategy], _daily([100.] * 12), 10_000.0, {**_CLOSE_OPTIONS, "core": "rust_only"})
