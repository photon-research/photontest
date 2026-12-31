"""C14 part 2: target mode with volume participation and StatsGroups on the Rust core.

Volume ([PY] kernel _tgt_batch): at each target boundary the account's net order per symbol, a reduction too, fills at
most max_volume_participation x the symbol's previous completed bar's volume (none on a fill bar that did not trade),
less what this bar's target orders already took; the rest stays a working remainder the next decision re-plans. The
exit participation never reaches a target order.

StatsGroups ([PY] kernel _tgt_sg_reason, _tgt_fill_reason): an opening leg asks the group's MaxPositions and
MaxNewPositions before it trades (refused whole; a reversal keeps its close); the group's value caps clip the batch's
common cash factor at the fill. Rust equals Python on both; the shapes Python does not apply to a target leg stay
refused by name.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

BASE = {"liquidate_on_end": True, "fee_model": "commission", "commission_fixed": 1.0}
UNITS = {"weight": "If(C > C[3], 0.3, -0.2)", "shares": "If(C > C[3], 40, -30)"}
BARS = 60
LATE, GONE = 12, 44  # DDD lists on row 12; EEE has no data after row 44
DRY = 20  # BBB does not trade on row 20 (zero volume)


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _panel(seed=5, volume=True):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=BARS, freq="B", name="date")
    frames = []
    for k, symbol in enumerate(("AAA", "BBB", "CCC", "DDD", "EEE")):
        close = (40.0 + 7.0 * k) * np.exp(np.cumsum(rng.normal(0.0, 0.015, BARS)))
        opening = close * np.exp(rng.normal(0.0, 0.004, BARS))
        frame = pd.DataFrame({
            "O": opening, "H": np.maximum(opening, close) * 1.004, "L": np.minimum(opening, close) * 0.996, "C": close,
            "V": rng.uniform(100.0, 3000.0, BARS).round() if volume else 1e6},
            index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
        if symbol == "BBB":
            frame.iloc[DRY, frame.columns.get_loc("V")] = 0.0
        if symbol == "DDD":
            frame = frame.iloc[LATE:]
        if symbol == "EEE":
            frame = frame.iloc[:GONE + 1]
        frames.append(frame)
    return pd.concat(frames).sort_index()


def _target(unit, timing, name="t0", expr=None, **extra):
    return AdvancedStrategy(name=name, side="long", position_mode="target", entry_setup="", exit_rule="",
                            quantity_expr=expr or UNITS[unit], qty_type=unit, entry_time=timing, exit_time=timing,
                            **extra)


def _orders(name="o0", side="short", timing="this_close", **extra):
    return AdvancedStrategy(name=name, side=side, entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                            quantity_expr="10", qty_type="shares", entry_time=timing, exit_time=timing, **extra)


def _run(strategies, frame, options, core, bar_core="off"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategies, frame, 100_000.0, {**options, "core": core, "bar_core": bar_core})


def _assert_same(strategies, frame, options, kernel=True):
    """Rust (rust_only) equals the Python loop and, when it runs the shape, the Python bar core."""
    loop = _run(strategies, frame, options, "python")
    rust = _run(strategies, frame, options, "rust_only")
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    report = compare_results(loop, rust, kind="case")
    assert report.passed, report.text() + " | " + "; ".join(report.accounting_errors)
    if kernel:
        report = compare_results(_run(strategies, frame, options, "python", bar_core="auto"), rust, kind="case")
        assert report.passed, report.text() + " | " + "; ".join(report.accounting_errors)
    for a, b in zip(_rows(loop), _rows(rust)):
        np.testing.assert_allclose(b["equity_curve"], a["equity_curve"], rtol=1e-9)
        assert b["equity_curve"][-1] == pytest.approx(a["equity_curve"][-1], rel=1e-12)
        fills, rust_fills = _fill_rows(a), _fill_rows(b)
        if fills:
            # pytest.approx refuses nested tuples (pytest >= 9.2): match the keys exactly, the quantities closely
            assert [f[:3] for f in rust_fills] == [f[:3] for f in fills]
            np.testing.assert_allclose([f[3:] for f in rust_fills], [f[3:] for f in fills], rtol=1e-6, atol=1e-12)
    return loop, rust


def _fill_rows(row):
    """(symbol, bar, remaining is None, signed quantity, remaining) per target fill of one result row."""
    return [(f["symbol"], f["bar_index"], f.get("remaining_quantity") is None, f["signed_quantity"],
             f.get("remaining_quantity") or 0.0) for f in (row.get("target") or {}).get("fills", ())]


def _target_row(result):
    """The run's target payload: the PORTFOLIO row's in a multi-strategy result (each strategy row holds its own)."""
    rows = [row for row in _rows(result) if row.get("target")]
    return next((row for row in rows if row.get("strategy_name") == "PORTFOLIO"), rows[0])["target"]


def _external(result):
    """(symbol, bar) -> the account's net target fill there (the external broker fills)."""
    out = {}
    for f in _target_row(result)["external_fills"]:
        key = (f["symbol"], f["bar_index"])
        out[key] = out.get(key, 0.0) + f["external_signed_quantity"]
    return out


def _budget(frame, mvp):
    """(symbol, bar) -> mvp x the previous completed bar's volume; none on a bar that did not trade."""
    dates = list(frame.index.get_level_values("date").unique())
    out = {}
    for symbol, rows in frame.groupby(level="symbol"):
        volume = rows["V"].to_numpy()
        bars = [dates.index(d) for d in rows.index.get_level_values("date")]
        for i, t in enumerate(bars):
            out[(symbol, t)] = 0.0 if i == 0 or not volume[i] > 0.0 else volume[i - 1] * mvp
    return out


# --- volume participation -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("timing", ("next_open", "this_close"))
@pytest.mark.parametrize("unit", sorted(UNITS))
def test_participation_clips_the_target_net(unit, timing):
    mvp = 0.05
    frame = _panel()
    options = {**BASE, "max_volume_participation": mvp}
    _, rust = _assert_same([_target(unit, timing)], frame, options)
    budget = _budget(frame, mvp)
    external = _external(rust)
    assert external and all(abs(q) <= budget[key] + 1e-9 for key, q in external.items())
    # the cap binds, the rest is carried as a working remainder and filled later
    fills = _target_row(rust)["fills"]
    assert any(abs(f.get("remaining_quantity") or 0.0) > 0.0 for f in fills)
    assert any(abs(q) == pytest.approx(budget[key]) for key, q in external.items())
    # the bar that did not trade, and the bar after it (its previous bar traded nothing), fill nothing
    assert ("BBB", DRY) not in external and ("BBB", DRY + 1) not in external
    # the late listing trades, the symbol that drops out is closed
    assert any(symbol == "DDD" for symbol, _ in external)
    assert not any(symbol == "EEE" and bar > GONE for symbol, bar in external)
    plain = _run([_target(unit, timing)], frame, BASE, "rust_only")
    assert _rows(plain)[0]["equity_curve"][-1] != _rows(rust)[0]["equity_curve"][-1]


@pytest.mark.parametrize("timing", ("next_open", "this_close"))
def test_participation_budget_is_shared_by_the_bars_target_orders(timing):
    # two target sleeves on the same symbols net into one order per symbol and share one budget
    mvp = 0.02
    frame = _panel(seed=8)
    strategies = [_target("shares", timing, name="t0"), _target("shares", timing, name="t1", expr="If(C < C[2], 25, 5)")]
    _, rust = _assert_same(strategies, frame, {**BASE, "max_volume_participation": mvp})
    budget = _budget(frame, mvp)
    assert all(abs(q) <= budget[key] + 1e-9 for key, q in _external(rust).items())


def test_participation_beside_an_ordinary_strategy():
    # an ordinary sleeve caps each of its own entries; the target net has its own per-bar budget ([PY] driver.py
    # target_volume_consumed)
    frame = _panel(seed=2)
    _assert_same([_orders(), _target("weight", "this_close")], frame, {**BASE, "max_volume_participation": 0.05})


@pytest.mark.parametrize("unit", sorted(UNITS))
def test_exit_participation_never_reaches_a_target_order(unit):
    frame = _panel(seed=4)
    capped = {**BASE, "exit_volume_participation": 0.01}
    _, rust = _assert_same([_target(unit, "this_close")], frame, capped)
    plain = _run([_target(unit, "this_close")], frame, BASE, "rust_only")
    assert _rows(rust)[0]["equity_curve"] == pytest.approx(_rows(plain)[0]["equity_curve"], rel=1e-12)
    both = {**capped, "max_volume_participation": 0.05}
    _assert_same([_target(unit, "next_open")], frame, both)


# --- StatsGroups --------------------------------------------------------------------------------------------------

LONG_SHORT = "If(C > C[3], 0.25, -0.15)"


def _group(members, **caps):
    return {"stats_groups": {"g": {"strategies": list(members), **caps}}}


def _open_slots(result, bars=BARS):
    """Per bar, the target slots held after that bar's fills (from the attribution fills)."""
    held, out = {}, []
    fills = sorted((f for f in _target_row(result)["fills"] if f.get("record_type") != "target_external_fill"),
                   key=lambda f: f["bar_index"])
    k = 0
    for t in range(bars):
        while k < len(fills) and fills[k]["bar_index"] == t:
            f = fills[k]
            key = (f["strategy_name"], f["symbol"])
            held[key] = held.get(key, 0.0) + f["signed_quantity"]
            if abs(held[key]) < 1e-9:
                held.pop(key)
            k += 1
        out.append(len(held))
    return out


@pytest.mark.parametrize("timing", ("next_open", "this_close"))
@pytest.mark.parametrize("unit", sorted(UNITS))
def test_group_max_positions_refuses_new_target_slots(unit, timing):
    frame = _panel(volume=False)
    options = {**BASE, **_group(["t0"], max_positions=2)}
    _, rust = _assert_same([_target(unit, timing)], frame, options)
    slots = _open_slots(rust)
    assert max(slots) == 2
    plain = _run([_target(unit, timing)], frame, BASE, "rust_only")
    assert max(_open_slots(plain)) > 2
    reasons = {a.get("reason") for a in _target_row(rust)["adjustments"]}
    assert "stats_group_cap:max_positions" in reasons


@pytest.mark.parametrize("timing", ("next_open", "this_close"))
def test_group_max_new_positions_per_batch(timing):
    frame = _panel(volume=False, seed=9)
    _, rust = _assert_same([_target("weight", timing, expr=LONG_SHORT)], frame,
                           {**BASE, **_group(["t0"], max_new_positions=1)})
    reasons = {a.get("reason") for a in _target_row(rust)["adjustments"]}
    assert "stats_group_cap:max_new_positions" in reasons


@pytest.mark.parametrize("cap", ({"max_gross_exposure": 0.5}, {"max_long_exposure": 0.4}, {"max_short_exposure": 0.2},
                                 {"max_net_exposure": 0.1}, {"min_net_exposure": 0.05}, {"max_invested": 40_000.0},
                                 {"max_long_invested": 30_000.0}), ids=lambda cap: next(iter(cap)))
@pytest.mark.parametrize("timing", ("next_open", "this_close"))
def test_group_value_caps_clip_the_fill(cap, timing):
    frame = _panel(volume=False, seed=6)
    strategies = [_target("weight", timing, expr=LONG_SHORT)]
    _, rust = _assert_same(strategies, frame, {**BASE, **_group(["t0"], **cap)})
    plain = _run(strategies, frame, BASE, "rust_only")
    assert _rows(plain)[0]["equity_curve"][-1] != _rows(rust)[0]["equity_curve"][-1]
    name = next(iter(cap))
    assert any(a.get("execution_reason") == name for a in _target_row(rust)["adjustments"])


def test_group_of_two_target_sleeves():
    frame = _panel(volume=False, seed=11)
    strategies = [_target("weight", "this_close", name="t0", expr=LONG_SHORT),
                  _target("shares", "this_close", name="t1", expr="If(C < C[2], 30, 0)")]
    _assert_same(strategies, frame, {**BASE, **_group(["t0", "t1"], max_positions=4, max_gross_exposure=0.6)})


@pytest.mark.parametrize("member", ("ordinary", "tracker"))
@pytest.mark.parametrize("caps", ({"max_positions": 3}, {"max_new_positions": 1}, {"max_gross_exposure": 0.4}),
                         ids=lambda caps: next(iter(caps)))
def test_group_caps_mixing_target_and_other_members_refuse(caps, member):
    # one shared count and value book across the target batches and the ordinary allocator is not built: the queued
    # close orders, a tracker's own MaxNewPositions count and a slot a target fill frees would each be missed
    other = _orders(side="long", max_positions=3, is_tracker=member == "tracker")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception, match=r"caps over target members beside ordinary \(order-mode\) members"):
            run_backtest([other, _target("weight", "this_close", expr=LONG_SHORT)], _panel(volume=False), 100_000.0,
                         {**BASE, "selector_mode": "realtest", **_group(["o0", "t0"], **caps), "core": "rust_only"})


def test_group_without_caps_beside_an_ordinary_member():
    frame = _panel(volume=False, seed=12)
    strategies = [_orders(side="long", max_positions=3), _target("weight", "this_close", expr=LONG_SHORT)]
    _assert_same(strategies, frame, {**BASE, "selector_mode": "realtest", **_group(["o0", "t0"])})


def test_group_caps_with_participation():
    frame = _panel(seed=13)
    options = {**BASE, "max_volume_participation": 0.05, **_group(["t0"], max_positions=3, max_gross_exposure=0.5)}
    _assert_same([_target("weight", "next_open", expr=LONG_SHORT)], frame, options)


GROUP_REFUSED = {
    "max_entries": ({"max_entries": 2}, "MaxEntries"),
    # (46.4: a group MaxSymbolExposure, MinFreeCash and value formula caps run on Rust,
    # tests/test_target_group_value_caps.py; a count formula cap stays refused)
    "count_formula_cap": ({"max_positions": "1 + 1"},
                          "count formula caps with a target member|max_positions formula does not support target"),
}


@pytest.mark.parametrize("shape", sorted(GROUP_REFUSED))
def test_group_shapes_python_does_not_apply_stay_refused(shape):
    caps, text = GROUP_REFUSED[shape]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception, match=text):
            run_backtest([_target("weight", "next_open")], _panel(volume=False), 100_000.0,
                         {**BASE, "selector_mode": "realtest", **_group(["t0"], **caps), "core": "rust_only"})


def _two_symbol_panel(bars=10, dry=None, gone=None):
    """Flat 100 prices; AAA targets 10 shares from row 1, BBB from row 2. ``dry``: AAA rows that do not trade;
    ``gone``: AAA rows without a quote."""
    dates = pd.date_range("2024-01-01", periods=bars, freq="B", name="date")
    frame = pd.DataFrame({"O": 100.0, "H": 100.0, "L": 100.0, "C": 100.0, "V": 1e6},
                         index=pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "symbol"]))
    frame["tq"] = 0.0
    frame.loc[(frame.index.get_level_values("date") >= dates[1]) & (frame.index.get_level_values("symbol") == "AAA"),
              "tq"] = 10.0
    frame.loc[(frame.index.get_level_values("date") >= dates[2]) & (frame.index.get_level_values("symbol") == "BBB"),
              "tq"] = 10.0
    for row in dry or ():
        frame.loc[(dates[row], "AAA"), "V"] = 0.0
    if gone:
        frame = frame.drop([(dates[row], "AAA") for row in gone])
    return frame


def _fills(result):
    return [(f["bar_index"], f["symbol"], f["signed_quantity"]) for f in _target_row(result)["fills"]]


@pytest.mark.parametrize("caps", ({"max_positions": 1}, {"max_positions": 1, "max_new_positions": 1}),
                         ids=("positions", "positions_and_new"))
def test_a_working_remainder_holds_its_group_slot(caps):
    # Rust first (KNOWN_BUGS Target-Group-Caps-3): AAA's 10 shares get no volume on rows 1 and 2 (row 1 did not
    # trade, so row 2's previous bar gave nothing) and rest as a remainder that keeps its slot. BBB's new entry on row 2
    # is refused while AAA's remainder or position holds the one slot; AAA fills on row 3. Python lets BBB take the
    # slot because AAA's approved delta is zero, and both end up held. (The remainder was admitted as a new position
    # on row 1; it takes no second MaxNewPositions allowance when it fills.)
    frame = _two_symbol_panel(dry=(1,))
    options = {**BASE, "max_volume_participation": 0.5, **_group(["t0"], **caps)}
    strategy = _target("shares", "this_close", expr="tq")
    rust = _run([strategy], frame, options, "rust_only")
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    assert _fills(rust) == [(3, "AAA", 10.0), (9, "AAA", -10.0)]
    refused = {a["bar_index"] for a in _target_row(rust)["adjustments"]
               if a["symbol"] == "BBB" and a["reason"] == "stats_group_cap:max_positions"}
    assert refused == set(range(2, 10))
    loop = _run([strategy], frame, options, "python")
    assert (2, "BBB", 10.0) in _fills(loop) and (3, "AAA", 10.0) in _fills(loop)


def test_this_close_drops_a_no_quote_remainder_before_planning():
    # Rust first (KNOWN_BUGS Target-Remainder-1): AAA rests 10 shares (no volume on row 1) and has no quote on row 2;
    # a 1% gross cap is $1,000. Rust drops AAA's remainder before the row-2 plan and buys 10 BBB; Python counts the
    # dropped $1,000 against the cap and buys BBB a bar later.
    frame = _two_symbol_panel(dry=(1,), gone=(2,))
    options = {**BASE, "exposure_mode": "weight", "max_gross_exposure": 0.0101, "max_volume_participation": 0.5}
    strategy = _target("shares", "this_close", expr="tq")
    rust = _run([strategy], frame, options, "rust_only")
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    assert min(bar for bar, symbol, _ in _fills(rust) if symbol == "BBB") == 2
    loop = _run([strategy], frame, options, "python")
    assert (2, "BBB", 10.0) not in _fills(loop)


@pytest.mark.parametrize("engine", (("python", "off"), ("python", "auto"), ("rust_only", "off")), ids=("python", "python-auto", "rust"))
@pytest.mark.parametrize("timing,lag", (("this_close", 0), ("next_open", 1)))
def test_a_group_max_same_symbol_turns_away_only_a_second_owner(engine, timing, lag):
    # By hand, one place per stock: t0 holds AAA first and may grow, shrink and turn around in it; t1 may not buy AAA
    # beside it, but buys BBB. t0 sells AAA on row 5; the place is free at the next decision, on row 6.
    frame = _scripted_panel(["AAA", "BBB"], {"AAA": {1: 10, 2: 15, 3: 5, 4: -5}})
    frame["t1q"] = np.where(frame.index.get_level_values("date") > frame.index[0][0], 10.0, 0.0)
    strategies = [_target("shares", timing, name="t0", expr="tq"), _target("shares", timing, name="t1", expr="t1q")]
    options = {**BASE, "selector_mode": "realtest", "liquidate_on_end": False}
    capped = _run(strategies, frame, {**options, **_group(["t0", "t1"], max_same_symbol=1)}, *engine)
    assert sorted(_strategy_fills(capped)) == [
        (1 + lag, "t0", "AAA", 10.0), (1 + lag, "t1", "BBB", 10.0), (2 + lag, "t0", "AAA", 5.0),
        (3 + lag, "t0", "AAA", -10.0), (4 + lag, "t0", "AAA", -10.0), (5 + lag, "t0", "AAA", 5.0),
        (6 + lag, "t1", "AAA", 10.0)]
    refused = {a["bar_index"] for a in _target_row(capped)["adjustments"] if a["reason"] == "stats_group_cap:max_same_symbol"}
    assert refused == set(range(1 + lag, 6 + lag))
    two = _run(strategies, frame, {**options, **_group(["t0", "t1"], max_same_symbol=2)}, *engine)
    free = _run(strategies, frame, {**options, **_group(["t0", "t1"])}, *engine)
    assert _strategy_fills(two) == _strategy_fills(free) != _strategy_fills(capped)


@pytest.mark.parametrize("engine", (("python", "off"), ("python", "auto"), ("rust_only", "off")), ids=("python", "python-auto", "rust"))
def test_a_waiting_order_holds_its_place_in_the_stock(engine):
    # AAA does not trade on row 1: t0's order waits and fills on row 3, t1 stays away from the start
    frame = _scripted_panel(["AAA"], {"AAA": {row: 10 for row in range(1, 10)}}, dry=[("AAA", 1)])
    frame["t1q"] = np.where(frame.index.get_level_values("date") > frame.index[1][0], 10.0, 0.0)
    strategies = [_target("shares", "this_close", name="t0", expr="tq"), _target("shares", "this_close", name="t1", expr="t1q")]
    options = {**BASE, "selector_mode": "realtest", "liquidate_on_end": False, "max_volume_participation": 0.5}
    result = _run(strategies, frame, {**options, **_group(["t0", "t1"], max_same_symbol=1)}, *engine)
    assert _strategy_fills(result) == [(3, "t0", "AAA", 10.0)]


@pytest.mark.parametrize("timing", ("next_open", "this_close", "next_close"))
@pytest.mark.parametrize("cap", (1, 2))
def test_a_group_max_same_symbol_is_the_same_on_both_engines(timing, cap):
    # weights with reversals, scores and a symbol that lists late and one that ends; the cap binds
    strategies = [_target("weight", timing, name=f"t{k}", expr=expr, setup_score="ROC(C, 3)") for k, expr in enumerate(
        ("If(C > C[3], 0.2, -0.1)", "If(C > C[2], 0.1, 0)", "If(C < C[1], 0.1, NaN)"))]
    options = {**BASE, "selector_mode": "realtest"}
    loop, _ = _assert_same(strategies, _panel(), {**options, **_group(["t0", "t1", "t2"], max_same_symbol=cap)}, kernel=False)
    assert "stats_group_cap:max_same_symbol" in {a["reason"] for a in _target_row(loop)["adjustments"]}


def test_a_group_max_same_symbol_over_target_and_ordinary_strategies_stays_on_python():
    strategies = [_orders(side="long"), _target("weight", "this_close")]
    options = {**BASE, "selector_mode": "realtest", **_group(["o0", "t0"], max_same_symbol=1)}
    with pytest.raises(Exception, match="caps over target members beside ordinary"):
        _run(strategies, _panel(), options, "rust_only")


@pytest.mark.parametrize("core", ("python", "rust_only"))
def test_group_symbol_exposure_and_free_cash_clip_a_target_leg(core):
    frame = _panel(volume=False, seed=3)
    strategies = [_target("shares", "this_close", name="t0"), _target("shares", "this_close", name="t1")]
    options = {**BASE, "selector_mode": "realtest"}
    plain = _run(strategies, frame, {**options, **_group(["t0", "t1"])}, core)
    for caps in ({"max_symbol_exposure": 0.01}, {"min_free_cash": 99_000.0}):
        clipped = _run(strategies, frame, {**options, **_group(["t0", "t1"], **caps)}, core)
        assert [row["equity_curve"] for row in _rows(clipped)] != [row["equity_curve"] for row in _rows(plain)]


def test_group_max_new_positions_over_both_timings_refuses():
    strategies = [_target("weight", "next_open", name="t0"), _target("weight", "this_close", name="t1")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception, match="MaxNewPositions over target sleeves of both timings"):
            run_backtest(strategies, _panel(volume=False), 100_000.0,
                         {**BASE, **_group(["t0", "t1"], max_new_positions=2), "core": "rust_only"})


def test_volume_spill_beside_a_target_sleeve_refuses():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception, match="volume spill beside a target sleeve"):
            run_backtest([_orders(side="long"), _target("weight", "this_close")], _panel(), 100_000.0,
                         {**BASE, "selector_mode": "realtest", "max_volume_participation": 0.05,
                          "volume_overflow": "spill", "core": "rust_only"})


def test_volume_spill_with_target_sleeves_only():
    # spill changes only ordinary entries: a target-only run is the truncate run
    frame = _panel(seed=7)
    options = {**BASE, "selector_mode": "realtest", "max_volume_participation": 0.05}
    spill = _run([_target("weight", "this_close")], frame, {**options, "volume_overflow": "spill"}, "rust_only")
    plain = _run([_target("weight", "this_close")], frame, options, "rust_only")
    assert _rows(spill)[0]["equity_curve"] == _rows(plain)[0]["equity_curve"]


def test_target_only_spill_with_a_group_runs():
    # spill changes only the other strategies' entries: a run of target sleeves skips the spill gates
    frame = _panel(seed=7)
    options = {**BASE, "selector_mode": "realtest", "max_volume_participation": 0.05, **_group(["t0"], max_positions=2)}
    spill = _run([_target("weight", "this_close")], frame, {**options, "volume_overflow": "spill"}, "rust_only")
    plain = _run([_target("weight", "this_close")], frame, options, "rust_only")
    assert _rows(spill)[0]["equity_curve"] == _rows(plain)[0]["equity_curve"]


def test_tracker_with_participation_and_an_account_cap_runs_on_rust():
    # row 49 (b): the entry cap beside the account caps runs on Rust; a tracker is exempt from both
    tracker = _orders(name="Benchmark", side="long", is_tracker=True)
    _assert_same([tracker], _panel(), {**BASE, "selector_mode": "realtest", "exposure_mode": "weight",
                                       "max_volume_participation": 0.05, "max_gross_exposure": 1.0}, kernel=False)


def test_a_core_without_target_volume_support_cannot_ignore_the_cap(monkeypatch):
    import photon_rust_core

    monkeypatch.delattr(photon_rust_core, "supports_target_volume_caps")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception, match="target mode: volume participation needs a newer Rust core build"):
            run_backtest([_target("shares", "next_open")], _panel(), 100_000.0,
                         {**BASE, "max_volume_participation": 0.01, "core": "rust_only"})


@pytest.mark.parametrize("timing", ("next_open", "this_close"))
def test_group_caps_with_separate_strategy_cash(timing):
    # Check A: a target strategy with its own cash reads its group's percent caps over its own sizing base
    frame = _panel(volume=False, seed=14)
    strategies = [_target("weight", timing, name="t0", expr=LONG_SHORT, allocation=0.5),
                  _target("shares", timing, name="t1", expr="If(C < C[2], 30, 0)", allocation=0.5)]
    options = {**BASE, "shared_cash": False, **_group(["t0"], max_gross_exposure=0.3, max_positions=2)}
    _assert_same(strategies, frame, options)


def _scripted_panel(symbols, targets, dry=()):
    """Flat 100 prices over 10 rows; ``targets`` {symbol: {row: shares}} in the ``tq`` column; ``dry``: (symbol, row)
    bars that do not trade."""
    dates = pd.date_range("2024-01-01", periods=10, freq="B", name="date")
    frame = pd.DataFrame({"O": 100.0, "H": 100.0, "L": 100.0, "C": 100.0, "V": 1e6, "tq": 0.0},
                         index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]))
    for symbol, rows in targets.items():
        for row, quantity in rows.items():
            frame.loc[(dates[row], symbol), "tq"] = quantity
    for symbol, row in dry:
        frame.loc[(dates[row], symbol), "V"] = 0.0
    return frame


def _strategy_fills(result):
    return [(f["bar_index"], f["strategy_name"], f["symbol"], f["signed_quantity"]) for f in _target_row(result)["fills"]]


def test_a_working_close_does_not_hide_a_reversal():
    # BBB holds +9 with a -9 close resting (no volume on rows 3-4) and retargets -10 on row 5, when AAA opens; one new
    # position per batch. Rust: BBB's short is a new position (it ends on a side neither the holding nor the resting
    # order is on), so it is refused beside AAA's entry, keeps its close and opens on row 6. Python charges it nothing
    # and opens both on row 5 (KNOWN_BUGS Target-Group-Caps-3).
    frame = _scripted_panel(["AAA", "BBB"], {"BBB": {1: 9, 2: 9, 3: 0, 4: 0, **{r: -10 for r in range(5, 10)}},
                                             "AAA": {r: 10 for r in range(5, 10)}}, dry=[("BBB", 3)])
    options = {**BASE, "max_volume_participation": 0.5, **_group(["t0"], max_new_positions=1)}
    strategy = _target("shares", "this_close", expr="tq")
    rust = _run([strategy], frame, options, "rust_only")
    assert [f for f in _strategy_fills(rust) if 5 <= f[0] <= 6] == [
        (5, "t0", "AAA", 10.0), (5, "t0", "BBB", -9.0), (6, "t0", "BBB", -10.0)]
    assert [(a["symbol"], a["reason"]) for a in _target_row(rust)["adjustments"] if a["bar_index"] == 5] == [
        ("AAA", "planned"), ("BBB", "stats_group_cap:max_new_positions")]
    loop = _run([strategy], frame, options, "python")
    assert (5, "t0", "BBB", -18.0) in _strategy_fills(loop)


def test_an_add_back_to_the_held_side_is_not_a_new_position():
    # Groups {sa, sb} and {sb, sc}, one new position each. sb holds +10 with an admitted -20 reversal resting (no volume
    # on rows 3-4) and retargets +20 on row 5, when sa and sc open: sb's leg ends on its held side, so it charges no
    # group and both other entries open (the reviewed build charged sb in both groups and refused sa and sc). A leg
    # refused by one group charges none (Rust unit test a_leg_refused_by_one_group_charges_no_group).
    frame = _scripted_panel(["AAA", "BBB", "CCC"],
                            {"BBB": {1: 10, 2: 10, 3: -10, 4: -10, **{r: 20 for r in range(5, 10)}},
                             "AAA": {r: 10 for r in range(5, 10)}, "CCC": {r: 10 for r in range(5, 10)}},
                            dry=[("BBB", 3)])
    strategies = [_target("shares", "this_close", name=name, expr="tq", symbols=[symbol])
                  for name, symbol in (("sa", "AAA"), ("sb", "BBB"), ("sc", "CCC"))]
    options = {**BASE, "max_volume_participation": 0.5,
               "stats_groups": {"g1": {"strategies": ["sa", "sb"], "max_new_positions": 1},
                                "g2": {"strategies": ["sb", "sc"], "max_new_positions": 1}}}
    loop, rust = _assert_same(strategies, frame, options)
    assert sorted(f for f in _strategy_fills(rust) if f[0] == 5) == [
        (5, "sa", "AAA", 10.0), (5, "sb", "BBB", 10.0), (5, "sc", "CCC", 10.0)]
