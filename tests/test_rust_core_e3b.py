"""E3b: runtime reads on the Rust core, exactly against Python (ENGINE_PARITY_PLAN.md E3).

PrevExitStop/PrevExitLimit ([PY] driver._eval_exit_level: the last calculated level of the held position, kept in the
units of the row that set it), the unrealized values (driver._runtime_unrealized_values, at the formula bar's close),
OwnEquity (driver._own_equity_value), S.Alloc in the sizing fields and RTInvested/RTLongInv/RTShortInv (the last
completed bar's notionals). Forms left out keep a named refusal."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

RT = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
          working_orders_mode="creation_time")
SPLITS = {"corporate_action_policy": "separate_actions"}


def _rows(result):
    return result if isinstance(result, list) else [result]


def _frame(n=90, symbols=("A", "B", "C"), seed=7, vol=0.02, drop=(), splits=()):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    frames = []
    for symbol in symbols:
        c = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
        o = c * np.exp(rng.normal(0, vol / 2, n))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, vol / 2, n)))
        l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, vol / 2, n)))
        frame = pd.DataFrame(dict(O=o, H=h, L=l, C=c, V=1e6),
                             index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
        if splits:
            frame["split_ratio"] = 1.0
            for name, row, ratio in splits:
                if name == symbol:
                    frame.iloc[row, frame.columns.get_loc("split_ratio")] = ratio
                    for column in "OHLC":
                        frame.iloc[row:, frame.columns.get_loc(column)] /= ratio
        frames.append(frame.iloc[[r for r in range(n) if (symbol, r) not in drop]])
    return pd.concat(frames).sort_index()


GAPS = tuple(("A", r) for r in (20, 21, 40)) + (("B", 33),)
# Row choice: a trade held over a split can differ from Python in the last bit of its reported fraction on the old
# core too (a position entered the bar before C's split), which is outside these reads.
SPLIT_ROWS = (("A", 30, 2.0), ("B", 45, 0.5), ("C", 17, 3.0))


def _strategy(name="s", **fields):
    base = dict(name=name, side="long", entry_setup="C > O", qty_type="percent", quantity=0.2, max_positions=2)
    return AdvancedStrategy(**{**base, **fields})


def _strict(build, frame, options=RT, capital=100_000.0):
    reference = _rows(run_backtest(build(), frame, capital, {**options, "core": "python"}))
    candidate = _rows(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    return reference[-1]["trades"]


def _refused(build, frame, match, options=RT, capital=100_000.0):
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.rust.spec import run

    with pytest.raises(RustUnsupported, match=match):
        run(build(), frame, capital, {**options, "core": "rust"})


LEVELS = {
    "trail": dict(exit_stop="max(nz(PrevExitStop, 0), C * 0.97)", exit_rule="BarsHeld >= 12"),
    "raw_max": dict(exit_stop="max(PrevExitStop, C * 0.97)", exit_rule="BarsHeld >= 12"),
    "rt_keeps_failed": dict(exit_stop="rt_max(nz(PrevExitStop, -1e14), iif(BarsHeld % 3 == 0, nan, C * 0.97))",
                            exit_rule="BarsHeld >= 12"),
    "failed_is_recorded": dict(exit_stop="max(nz(PrevExitStop, 0), iif(BarsHeld % 3 == 0, nan, C * 0.97))",
                               exit_rule="BarsHeld >= 12"),
    "limit": dict(exit_limit="min(nz(PrevExitLimit, 1e9), C * 1.05)", exit_rule="BarsHeld >= 12"),
    "both": dict(exit_stop="max(nz(PrevExitStop, 0), C * 0.96)",
                 exit_limit="min(nz(PrevExitLimit, 1e9), C * 1.06) + 0 * nz(PrevExitStop, 0)",
                 exit_rule="BarsHeld >= 12"),
    "rule": dict(exit_stop="C * 0.95", exit_rule="nz(PrevExitStop, 0) > C * 0.96"),
    "rule_close": dict(exit_stop="C * 0.95", exit_rule="nz(PrevExitStop, 0) > C * 0.96", exit_time="this_close"),
    "partial": dict(exit_stop="max(nz(PrevExitStop, 0), C * 0.97)", exit_stop_qty="0.5", exit_rule="BarsHeld >= 12"),
    "short": dict(side="short", exit_stop="min(nz(PrevExitStop, 1e9), C * 1.03)", exit_rule="BarsHeld >= 12"),
}
UNREALIZED = {
    "pnl_rule": dict(exit_rule="UnrealizedPnL > 300"),
    "pnl_close": dict(exit_rule="UnrealizedPnL > 300", exit_time="this_close"),
    "pct_rule": dict(exit_rule="unrealized_pct > 0.03 or BarsHeld >= 15"),
    "stop": dict(exit_stop="C * (0.95 + 0.03 * (unrealized_pct > 0.02))", exit_rule="BarsHeld >= 12"),
    "qty": dict(exit_rule="unrealized_pct > 0.02 or BarsHeld >= 15", exit_qty="iif(UnrealizedPnL > 500, 1, 0.5)"),
    "short": dict(side="short", exit_rule="unrealized_pct > 0.02 or BarsHeld >= 15"),
}
FRAMES = {"plain": {}, "gaps": {"drop": GAPS}, "split": {"splits": SPLIT_ROWS}}


@pytest.mark.parametrize("shape", FRAMES)
@pytest.mark.parametrize("form", [*LEVELS, *(f"u_{name}" for name in UNREALIZED)])
def test_position_reads_equal_python(form, shape):
    fields = UNREALIZED[form[2:]] if form.startswith("u_") else LEVELS[form]
    options = {**RT, **SPLITS} if shape == "split" else RT
    assert _strict(lambda: [_strategy(**fields)], _frame(**FRAMES[shape]), options)


def test_a_trailing_stop_read_really_moves_the_exit():
    frame = _frame()
    plain = _strict(lambda: [_strategy(exit_stop="C * 0.97", exit_rule="BarsHeld >= 12")], frame)
    trailing = _strict(lambda: [_strategy(exit_stop="max(nz(PrevExitStop, 0), C * 0.97)",
                                          exit_rule="BarsHeld >= 12")], frame)
    assert [t["exit_date"] for t in plain] != [t["exit_date"] for t in trailing]


def test_a_level_set_before_a_split_is_read_in_the_formula_bar_units():
    # 2:1 at the bar-3 open: a level of 95 set on the row before reads 47.5 afterwards, so nothing exits on the split
    dates = pd.date_range("2025-01-06", periods=8, freq="B")
    prices = [100.0, 100.0, 100.0, 50.0, 50.0, 50.0, 50.0, 50.0]
    frame = pd.DataFrame([dict(date=d, symbol="AAA", O=p, H=p * 1.005, L=p * 0.995, C=p, V=1e6,
                               split_ratio=2.0 if k == 3 else 1.0) for k, (d, p) in enumerate(zip(dates, prices))]
                         ).set_index(["date", "symbol"]).sort_index()
    trades = _strict(lambda: [AdvancedStrategy(name="s", side="long", qty_type="shares", quantity=10, max_positions=1,
                                               symbols=["AAA"], entry_setup="BarNum == 1", entry_time="next_open",
                                               exit_rule="0", exit_stop="max(nz(PrevExitStop, 0), C - 5)")],
                     frame, {"timeframe": "1d", "liquidate_on_end": True, **SPLITS})
    assert [t["exit_date"] for t in trades] == [7]


EQUITY = {
    "alloc_quantity": dict(quantity_expr="S.Alloc * 0.2 / C", qty_type="shares"),
    "own_quantity": dict(quantity_expr="OwnEquity * 0.2 / C", qty_type="shares"),
    "own_final": dict(qty_final="min(fill_shares, OwnEquity * 0.1 / C)"),
    "own_skip": dict(entry_skip="OwnEquity > 100300"),
    "own_rule": dict(exit_rule="OwnEquity > 100500 or BarsHeld >= 6"),
    "own_rule_close": dict(exit_rule="OwnEquity > 100500 or BarsHeld >= 6", exit_time="this_close"),
    "own_short": dict(side="short", quantity_expr="OwnEquity * 0.2 / C", qty_type="shares"),
    "invested_quantity": dict(quantity_expr="(60000 - RTInvested) * 0.2 / C", qty_type="shares"),
    "long_invested": dict(quantity_expr="(60000 - RTLongInv) * 0.2 / C", qty_type="shares"),
    "invested_skip": dict(setup_skip="RTInvested > 30000"),
    "invested_rule": dict(exit_rule="RTInvested > 30000 or BarsHeld >= 6"),
    "short_invested": dict(side="short", exit_rule="RTShortInv > 15000 or BarsHeld >= 6"),
    # Quantity reading AccountEquity ([PY] driver._account_equity_value) and S.M2M / StrategyM2M (the strategy
    # snapshot's mark-to-market, driver_runtime.compute_strategy_runtime_snapshot) at the formula bar
    "account_quantity": dict(quantity_expr="AccountEquity * 0.2 / C", qty_type="shares"),
    "m2m_percent": dict(quantity_expr="(OwnEquity - S.M2M) / OwnEquity * 0.2"),
    "m2m_quantity": dict(quantity_expr="(OwnEquity - StrategyM2M) * 0.2 / C", qty_type="shares"),
    "m2m_short": dict(side="short", quantity_expr="(OwnEquity - S.M2M) * 0.2 / C", qty_type="shares"),
}


def _equity_strategies(form, pair=False, commission=False):
    fields = {"exit_rule": "BarsHeld >= 4", **EQUITY[form]}
    if commission:
        fields["commission"] = "0.01 * fill_shares"
    if not pair:
        return [_strategy(**fields)]
    return [_strategy(**fields, allocation=0.5), _strategy("t", **{**fields, "entry_setup": "C < O"}, allocation=0.5)]


@pytest.mark.parametrize("form", EQUITY)
@pytest.mark.parametrize("shape", ["sole", "gaps", "pair", "separate_cash", "interest", "commission"])
def test_equity_reads_equal_python(form, shape):
    options, frame, pair = RT, _frame(), False
    if shape == "gaps":
        frame = _frame(drop=GAPS)
    elif shape == "pair":
        pair = True
    elif shape == "separate_cash":
        options, pair = {**RT, "shared_cash": False}, True
    elif shape == "interest":
        options = {**RT, "cash_interest_rate_annual": 0.05}
    elif shape == "commission":
        options = {**RT, "fee_model": "commission"}
    _strict(lambda: _equity_strategies(form, pair, shape == "commission"), frame, options)


def test_own_equity_of_a_tracker_equals_python():
    def build():
        return [_strategy(quantity_expr="OwnEquity * 0.2 / C", qty_type="shares", exit_rule="BarsHeld >= 4"),
                _strategy("track", entry_setup="C < O", quantity_expr="OwnEquity * 0.1 / C", qty_type="shares",
                          exit_rule="BarsHeld >= 3", is_tracker=True)]
    _strict(build, _frame())


def test_a_strategy_m2m_read_really_changes_the_size():
    frame = _frame()
    own = _strict(lambda: [_strategy(quantity_expr="OwnEquity * 0.2 / C", qty_type="shares",
                                     exit_rule="BarsHeld >= 4")], frame)
    m2m = _strict(lambda: [_strategy(quantity_expr="(OwnEquity - S.M2M) * 0.2 / C", qty_type="shares",
                                     exit_rule="BarsHeld >= 4")], frame)
    assert [t["shares"] for t in own] != [t["shares"] for t in m2m]


@pytest.mark.parametrize("fields,match", [
    (dict(quantity_expr="Extern(@t, S.M2M) * 0.1 / C", qty_type="shares"), "inside Extern"),
    (dict(quantity_expr="(OwnEquity - S.M2M[1]) * 0.2 / C", qty_type="shares"), "an offset"),
    (dict(quantity_expr="(OwnEquity - S.M2M) * 0.2 / C", qty_type="shares", allow_pyramid=True, max_pyramid=2),
     "with pyramiding"),
    (dict(quantity_expr="AccountEquity * 0.1 / C", qty_type="shares", allow_pyramid=True, max_pyramid=2),
     "with pyramiding"),
])
def test_quantity_account_and_m2m_forms_left_out_keep_a_named_refusal(fields, match):
    build = lambda: [_strategy(**{"exit_rule": "BarsHeld >= 4", **fields}),
                     _strategy("t", entry_setup="C < O", exit_rule="BarsHeld >= 4")]
    _refused(build, _frame(n=30), match)


@pytest.mark.parametrize("fields,match", [
    (dict(exit_stop="C * 0.97", exit_stop_qty="0.5 + 0 * nz(PrevExitStop, 0)"), "exit quantity"),
    (dict(exit_rule="OwnEquity[1] > 0"), "ownequity"),
    (dict(exit_stop="C * 0.9 + 0 * OwnEquity"), "ownequity"),
    (dict(exit_rule="S.Alloc > 100500"), "s.alloc"),
])
def test_forms_left_out_keep_a_named_refusal(fields, match):
    _refused(lambda: [_strategy(**{"exit_rule": "BarsHeld >= 4", **fields})], _frame(n=30), match)


def test_previous_level_through_a_library_item_is_refused():
    build = lambda: [_strategy(exit_rule="C < lvl", exit_stop="C * 0.95")]
    _refused(build, _frame(n=30), "through a Library item",
             {**RT, "library": {"lvl": "nz(PrevExitStop, 0)"}})


def test_previous_level_with_pyramiding_is_refused():
    build = lambda: [_strategy(exit_stop="max(nz(PrevExitStop, 0), C * 0.97)", exit_rule="BarsHeld >= 8",
                               allow_pyramid=True, max_pyramid=2)]
    _refused(build, _frame(n=30), "with pyramiding")


@pytest.mark.parametrize("fields", [dict(exit_rule="UnrealizedPnL > 100 or BarsHeld >= 4"),
                                    dict(exit_stop="max(nz(PrevExitStop, 0), C * 0.97)", exit_rule="BarsHeld >= 4"),
                                    dict(quantity_expr="OwnEquity * 0.1 / C", qty_type="shares",
                                         exit_rule="BarsHeld >= 4"),
                                    dict(quantity_expr="(OwnEquity - S.M2M) * 0.1 / C", qty_type="shares",
                                         exit_rule="BarsHeld >= 4"),
                                    dict(quantity_expr="AccountEquity * 0.1 / C", qty_type="shares",
                                         exit_rule="BarsHeld >= 4")])
def test_formula_row_reads_on_a_daily_clock_over_hourly_bars_are_refused(fields):
    rows = []
    rng = np.random.default_rng(3)
    for day in range(8):
        for hour in (10, 11, 12, 13, 14, 15):
            c = 100 * float(np.exp(rng.normal(0, 0.01)))
            rows.append(dict(date=pd.Timestamp(2025, 1, 6) + pd.Timedelta(days=day, hours=hour), symbol="A", O=c,
                             H=c * 1.002, L=c * 0.998, C=c, V=1e6))
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    _refused(lambda: [_strategy(decision_timeframe="1d", **fields)], frame, "Daily, Weekly or session clock",
             {**RT, "timeframe": "1h", "time_index_guard": "off"})


def test_invested_on_intraday_bars_is_refused_as_python_rejects_it():
    frame = _frame(n=30)
    hourly = frame.copy()
    hourly.index = hourly.index.set_levels(hourly.index.levels[0] + pd.Timedelta(hours=10), level=0)
    hourly.attrs.update(timeframe="1h", bar_label="end")
    _refused(lambda: [_strategy(exit_rule="RTInvested > 1000 or BarsHeld >= 3")], hourly, "require daily data",
             {**RT, "timeframe": "1h", "time_index_guard": "off"})


def test_own_equity_with_pyramiding_is_refused():
    build = lambda: [_strategy(quantity_expr="OwnEquity * 0.1 / C", qty_type="shares", exit_rule="BarsHeld >= 8",
                               allow_pyramid=True, max_pyramid=2)]
    _refused(build, _frame(n=30), "with pyramiding")
