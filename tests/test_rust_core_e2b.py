"""E2b: account net and invested caps, the account new-entry count, StatsGroup invested and side exposure caps and
the StatsGroup MinFreeCash general form on the Rust core, strictly against Python (ENGINE_PARITY_PLAN.md E2b;
[PY] allocator.allocate_entries_realtest, kernel._allocate, kernel._sg_expo_blocked)."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.engine_corpus import result_items
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)
from tests.rust_core_reference import daily_last_row_bars_held
from tests.test_rust_core_slice import OPTIONS, _daily_clock, _frame, _strategy

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

WEIGHT = {**OPTIONS, "exposure_mode": "weight", "include_refused_entries": True}


def _limit():
    # limit orders: several orders on one bar, some never fill (their reservations are released at expiry)
    return [_strategy("A", "long", entry_setup="C > 0", max_per_turn=2, quantity=0.08),
            _strategy("B", "long", entry_setup="C > 0", max_per_turn=2, quantity=0.06),
            _strategy("C", "short", entry_setup="C > 0", max_per_turn=2, quantity=0.07)]


def _market():
    return [_strategy(name, side, entry_setup="C > 0", entry_limit=None, entry_time="next_open", max_per_turn=3,
                      quantity=q)
            for name, side, q in (("A", "long", 0.08), ("B", "long", 0.05), ("C", "short", 0.07))]


def _daily():
    # a Daily member with NextClose-free resting limits next to an hourly market strategy
    return [_strategy("H", "long", entry_setup="C > 0", max_per_turn=3, quantity=0.06),
            _strategy("D", "short", decision_timeframe="1d", entry_setup="C > 0", entry_limit="C * 1.015",
                      exit_rule="BarsHeld >= 2", max_per_turn=99, quantity=0.05),
            _strategy("E", "long", decision_timeframe="1d", entry_setup="C > 0", entry_limit="C * 0.985",
                      exit_rule="BarsHeld >= 2", max_per_turn=99, quantity=0.05)]


DAILY = {"D", "E"}
BUILDS = {"limit": _limit, "market": _market, "daily": _daily}


def _trade_keys(rows):
    return [(row["strategy_name"], t["symbol"], str(t["entry_date"]), str(t["exit_date"]), t["entry_price"],
             t["exit_price"], t["shares"])
            for row in rows if row["strategy_name"] != "PORTFOLIO" for t in row["trades"]]


def _exact(rows):
    trades = [tuple(t[key] for key in ("shares", "entry_price", "exit_price", "entry_commission", "exit_commission",
                                       "pnl", "qty_in", "qty_out"))
              for row in rows for t in row.get("trades", [])]
    curves = [np.asarray(row.get("equity_curve"), dtype=float).tobytes() for row in rows]
    return trades, curves, [row.get("final_equity") for row in rows]


def _strict(build, options, seed=0, gaps=0.0, binds=()):
    frame = _frame(seed, gaps=gaps, day_edges=_daily_clock(build()))
    reference = result_items(run_backtest(build(), frame, 100_000., dict(options)))
    candidate = result_items(run_backtest(build(), frame, 100_000., {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=case1)
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    assert [row.get("engine_warnings", []) for row in candidate] == [
        row.get("engine_warnings", []) for row in reference]
    assert _trade_keys(candidate) == _trade_keys(reference)
    # compare_results is within 1e-6: quantities, prices, commissions, P&L and the equity curve are also equal exactly
    assert _exact(candidate) == _exact(reference)
    assert bool(_trade_keys(reference)) == (options.get("max_new_entries") != 0)
    # the refusals this lane reports; a Daily strategy's report on gapped data already differs on main (the
    # candidates it lists on 2024-01-12 00:00), so that report is left out there
    mine = lambda rows: [row for row in rows[-1].get("refused_entries") or [] if row.get("cap_name") in REPORTED
                         and not (gaps and row["strategy"] in DAILY)]
    assert mine(candidate) == mine(reference)
    if binds:
        # the cap refuses some entry: the test reaches the capped path
        labels = {row.get("cap_name") for row in reference[-1].get("refused_entries") or []}
        assert labels & set(binds), (sorted(labels - {None}), binds)
    return reference, candidate


# the refusal labels this lane adds (others keep their own tests)
REPORTED = {"min_net_exposure", "max_net_exposure", "max_invested", "max_long_invested", "max_short_invested",
            "max_new_entries", "max_long_exposure", "max_short_exposure", "min_free_cash"}
CAP_KEYS = {"min_net_exposure", "max_net_exposure", "max_invested", "max_long_invested", "max_short_invested",
            "max_new_entries"}

ACCOUNT_CAPS = [
    {"max_net_exposure": 0.12},
    {"min_net_exposure": 0.2},
    {"min_net_exposure": -0.01, "max_net_exposure": 0.1},
    {"max_net_exposure": -0.02},
    {"max_invested": 30_000.0},
    {"max_long_invested": 18_000.0},
    {"max_short_invested": 9_000.0},
    {"max_invested": 40_000.0, "max_long_invested": 25_000.0, "max_short_invested": 12_000.0,
     "max_net_exposure": 0.15},
    {"max_new_entries": 1},
    {"max_new_entries": 2, "max_invested": 35_000.0},
    {"max_new_entries": 0},
]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("build", sorted(BUILDS))
@pytest.mark.parametrize("caps", ACCOUNT_CAPS, ids=lambda caps: "-".join(f"{k}={v}" for k, v in caps.items()))
def test_account_caps_match_python(caps, build, seed):
    _strict(BUILDS[build], {**WEIGHT, **caps}, seed=seed, gaps=0.03 if seed == 2 else 0.0,
            binds={"max_invested" if key == "max_short_invested" else key for key in caps} | set(caps))


def test_account_invested_caps_need_no_weight_mode():
    options = {key: value for key, value in WEIGHT.items() if key != "exposure_mode"}
    _strict(_limit, {**options, "max_invested": 30_000.0, "max_short_invested": 9_000.0})


SEQUENTIAL = {**{k: v for k, v in WEIGHT.items() if k != "rt_selection_mode"}, "selector_mode": "sequential",
              "allocator_mode": "sequential"}


@pytest.mark.parametrize("options,reason", [
    ({**WEIGHT, "min_net_exposure": 0.2, "max_net_exposure": 0.1}, "refused by the Python engine"),
    ({**SEQUENTIAL, "max_new_entries": 1}, "sequential selector with leverage or max_new_entries"),
])
def test_other_account_cap_forms_keep_named_refusals(options, reason):
    with pytest.raises((RustFallbackRefused, ValueError), match=reason):
        run_backtest(_market(), _frame(0), 100_000., {**options, "core": "rust_only"})


def test_reduce_with_qty_round_runs():
    # batch B: a QtyRound declaration moves Reduce's rounding after the allocation pass (tests/test_rust_core_batch_b.py)
    build = lambda: [_strategy("A", "long", entry_setup="C > 0", reduce=True)]
    result = run_backtest(build(), _frame(0), 100_000., {**WEIGHT, "max_invested": 5_000.0, "core": "rust_only"})
    assert all(row["core_path"] == "rust" for row in result_items(result))


GROUP_CAPS = [
    {"max_invested": 30_000.0},
    {"max_long_invested": 16_000.0},
    {"max_short_invested": 8_000.0},
    {"max_long_exposure": 0.15},
    {"max_short_exposure": 0.08},
    {"MaxInvested": 35_000.0, "MaxShortInv": 10_000.0},
    {"max_gross_exposure": 0.3, "max_invested": 26_000.0, "max_net_exposure": 0.12, "max_long_exposure": 0.2},
]


def _labels(caps):
    names = {"maxinvested": "max_invested", "maxshortinv": "max_invested", "max_short_invested": "max_invested"}
    return {names.get(key.lower(), key) for key in caps}


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("build", sorted(BUILDS))
@pytest.mark.parametrize("caps", GROUP_CAPS, ids=lambda caps: "-".join(f"{k}={v}" for k, v in caps.items()))
def test_group_invested_and_side_caps_match_python(caps, build, seed):
    options = {**WEIGHT, "stats_groups": {"Book": {"strategies": "ALL", **caps}}}
    _strict(BUILDS[build], options, seed=seed, gaps=0.03 if seed == 2 else 0.0, binds=_labels(caps))


@pytest.mark.parametrize("seed", [0, 1])
def test_overlapping_group_caps_report_the_first_breached_group(seed):
    # B sits in both groups; the account caps come first, then the groups in name order
    options = {**WEIGHT, "max_invested": 45_000.0,
               "stats_groups": {"Left": {"strategies": ["A", "B"], "max_long_invested": 12_000.0},
                                "Right": {"strategies": ["B", "C"], "max_invested": 14_000.0,
                                          "max_short_exposure": 0.06}}}
    _strict(_limit, options, seed=seed, binds={"max_long_invested", "max_invested", "max_short_exposure"})


def test_group_invested_cap_formula_is_refused_by_python():
    options = {**WEIGHT, "stats_groups": {"Book": {"strategies": "ALL", "max_invested": "1000 * 2"}}}
    with pytest.raises((RustFallbackRefused, ValueError), match="must be a"):
        run_backtest(_limit(), _frame(0), 100_000., {**options, "core": "rust_only"})


def _close():
    # a ThisClose member next to NextOpen members: the floor's reservations carry through the bar's passes
    return [_strategy("A", "long", entry_setup="C > 0", entry_limit=None, entry_time="next_open", max_per_turn=2,
                      quantity=0.08),
            _strategy("B", "long", entry_setup="C > 0", entry_limit=None, entry_time="this_close", max_per_turn=2,
                      quantity=0.06),
            _strategy("C", "short", entry_setup="C > 0", max_per_turn=2, quantity=0.07)]


FLOOR_BUILDS = {**BUILDS, "close": _close}
FLOORS = [
    {"Book": {"strategies": "ALL", "min_free_cash": 85_000.0}},
    {"Book": {"strategies": "ALL", "min_free_cash": 88_000.0, "max_symbol_exposure": 0.075}},
    {"Left": {"members": "FIRST2", "min_free_cash": 90_000.0},
     "Right": {"members": "LAST2", "min_free_cash": 86_000.0, "max_invested": 40_000.0}},
    {"Book": {"strategies": "ALL", "min_free_cash": -5_000.0}},
]


def _floor_groups(floors, build):
    names = [st.name for st in FLOOR_BUILDS[build]()]
    pick = {"ALL": "ALL", "FIRST2": names[:2], "LAST2": names[1:]}
    return {group: {key: (pick[value] if key in ("strategies", "members") else value) for key, value in cfg.items()}
            for group, cfg in floors.items()}


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("build", sorted(FLOOR_BUILDS))
@pytest.mark.parametrize("floors", range(len(FLOORS)))
@pytest.mark.parametrize("negative_cash", [True, False])
def test_group_min_free_cash_matches_python(floors, build, seed, negative_cash):
    options = {**WEIGHT, "allow_negative_free_cash": negative_cash,
               "stats_groups": _floor_groups(FLOORS[floors], build)}
    _strict(FLOOR_BUILDS[build], options, seed=seed, gaps=0.03 if seed == 2 else 0.0,
            binds={"min_free_cash"} if floors != 3 else ())


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("build", ["limit", "close"])
def test_group_min_free_cash_on_a_cash_account_matches_python(build, seed):
    options = {**WEIGHT, "account_type": "cash", "allow_negative_free_cash": False,
               "stats_groups": _floor_groups(FLOORS[2], build)}
    _strict(FLOOR_BUILDS[build], options, seed=seed, binds={"min_free_cash"})


@pytest.mark.parametrize("options,reason", [
    ({**WEIGHT, "shared_cash": False, "stats_groups": {"Book": {"strategies": "ALL", "min_free_cash": 50_000.0}}},
     "MinFreeCash with separate strategy cash"),
])
def test_other_min_free_cash_forms_keep_named_refusals(options, reason):
    with pytest.raises(RustFallbackRefused, match=reason):
        run_backtest(_limit(), _frame(0), 100_000., {**options, "core": "rust_only"})


def test_reduce_with_a_general_cash_floor_keeps_its_refusal():
    build = lambda: [_strategy("A", "long", entry_setup="C > 0", reduce=True), _strategy("B", "long")]
    options = {**WEIGHT, "stats_groups": {"Book": {"strategies": "ALL", "min_free_cash": 50_000.0}}}
    with pytest.raises(RustFallbackRefused, match="Reduce with a MinFreeCash floor"):
        run_backtest(build(), _frame(0), 100_000., {**options, "core": "rust_only"})
