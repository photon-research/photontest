"""Row 26: MinFreeCash forms on the Rust core, exactly against the Python loop (bar_core="off").

- the account floor on a pyramid add ([PY] driver.py pyramid add: not a tracker, a positive cost, no leverage, the
  floor on the strategy's own cash bucket);
- the account floor on the target fills of a mixed ordinary + target book ([PY] target_fill_fits);
- the account floor beside Reduce under the RealTest selector: [PY] warns and ignores it there;
- a StatsGroup MinFreeCash with separate strategy cash (the pool is the members' strategy cash) and with a tracker
  member (its working orders reserve the pool as any member's), isolated against the same group without the tracker,
  and on the ThisClose pass that returns a dead order's reservation;
- the account floor on an ordinary pyramid add inside a mixed ordinary + target book;
- an older core build without the capability flag refuses these forms by name.
Each binding case also checks that the floor changes a trade (the Python run without the floor differs)."""
from __future__ import annotations

import json

import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.test_rust_core_e2b import _close
from tests.test_rust_core_slice import OPTIONS as HOURLY, _frame, _strategy
from tests.test_rust_core_target import _orders, _panel, _target

pytest.importorskip("photon_rust_core")

WARNING = ("min_free_cash is not enforced on the RealTest creation_time frozen-share path; this is a documented "
           "limitation.")
DAILY = {"timeframe": "1d", "allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True,
         "qty_round_step": 0, "working_orders_mode": "creation_time", "fee_model": "commission",
         "commission_fixed": 1.0, "include_refused_entries": True}


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _python(build, frame, options, capital=100_000.0):
    return _rows(run_backtest(build(), frame, capital, {**options, "core": "python", "bar_core": "off"}))


def _trades(rows, names=None):
    """Each strategy's trades, then the target book's fills (a target sleeve reports its fills in the payload)."""
    out = [(row.get("strategy_name"), t["symbol"], str(t["entry_date"]), str(t["exit_date"]), t["shares"])
           for row in rows if row.get("strategy_name") != "PORTFOLIO"
           and (names is None or row.get("strategy_name") in names) for t in row.get("trades") or ()]
    target = next((row["target"] for row in rows if row.get("target")), None)
    if target is not None and names is None:
        out += [(f["strategy_name"], f["symbol"], f["bar_index"], f["signed_quantity"]) for f in target["fills"]]
    return out


def _warnings(rows):
    return [[json.dumps(item, sort_keys=True, default=str) for key in ("engine_warning_details", "warning_events")
             for item in row.get(key) or ()] for row in rows]


def _refused(rows):
    return [json.dumps(item, sort_keys=True, default=str) for row in rows for item in row.get("refused_entries") or ()]


def _strict(build, frame, options, capital=100_000.0):
    """Rust == the Python loop: results exactly, warnings and refused entries item by item."""
    reference = _python(build, frame, options, capital)
    candidate = _rows(run_backtest(build(), frame, capital, {**options, "core": "rust", "bar_core": "off"}))
    fallback = next((row["core_fallback"] for row in candidate if row.get("core_fallback")), None)
    assert fallback is None, fallback
    assert all(row.get("core_path") == "rust" for row in candidate)
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text() + " | " + "; ".join(report.accounting_errors)
    assert _warnings(candidate) == _warnings(reference)
    assert _refused(candidate) == _refused(reference)
    return reference


def _binds(build, frame, options, reference, key="min_free_cash", capital=100_000.0):
    """The floor changes a trade: the same run without it trades otherwise."""
    if "stats_groups" in options and key not in options:
        groups = {name: {k: v for k, v in cfg.items() if k != key} for name, cfg in options["stats_groups"].items()}
        unbound = {**options, "stats_groups": groups}
    else:
        unbound = {k: v for k, v in options.items() if k != key}
    assert _trades(_python(build, frame, unbound, capital)) != _trades(reference)


def _has_warning(rows):
    return any(WARNING in item for row in _warnings(rows) for item in row)


# 1. account MinFreeCash on pyramid adds

def _pyramid(**extra):
    def build():
        return [AdvancedStrategy(name="P", side="long", entry_setup="C > C[1]", entry_time="next_open",
                                 exit_rule="BarsHeld >= 6", qty_type="shares", quantity=300.0, max_positions=3,
                                 allow_pyramid=True, max_pyramid=4, **extra),
                AdvancedStrategy(name="Q", side="long", entry_setup="C < C[2]", entry_time="next_open",
                                 exit_rule="BarsHeld >= 3", qty_type="shares", quantity=100.0, max_positions=2)]
    return build


@pytest.mark.parametrize("shared", [True, False], ids=("shared", "separate"))
@pytest.mark.parametrize("negative_cash", [False, True])
def test_account_floor_blocks_a_pyramid_add(shared, negative_cash):
    frame = _panel(bars=90)
    options = {**DAILY, "shared_cash": shared, "allow_negative_free_cash": negative_cash,
               "min_free_cash": 45_000.0 if shared else 20_000.0}
    build = _pyramid()
    reference = _strict(build, frame, options)
    _binds(build, frame, options, reference)
    assert _has_warning(reference)


def test_account_floor_skips_a_tracker_pyramid_add():
    # [PY] a tracker's add never checks the account cash
    frame = _panel(bars=90)
    options = {**DAILY, "min_free_cash": 90_000.0}

    def build():
        return [*_pyramid()(), AdvancedStrategy(name="T", side="long", entry_setup="C > C[1]", entry_time="next_open",
                                                exit_rule="BarsHeld >= 6", qty_type="shares", quantity=300.0,
                                                allow_pyramid=True, max_pyramid=4, is_tracker=True)]
    reference = _strict(build, frame, options)
    _binds(build, frame, options, reference)
    tracker = next(row for row in reference if row.get("strategy_name") == "T")
    assert max(t["shares"] for t in tracker["trades"]) > 300.0


# 2. account MinFreeCash on the target fills of a mixed ordinary + target book

def test_account_floor_clips_target_fills_in_a_mixed_book():
    frame = _panel()
    options = {"liquidate_on_end": True, "fee_model": "commission", "commission_fixed": 1.0,
               "selector_mode": "realtest", "allocator_mode": "realtest", "min_free_cash": 60_000.0}

    def build():
        return [_orders("o0", quantity_expr="40"), _target("t0", "If(C > C[3], 400, 100)"),
                _orders("o1", entry_setup="C < C[2]", quantity_expr="30")]
    reference = _strict(build, frame, options)
    _binds(build, frame, options, reference)
    assert _has_warning(reference)


# 3. account MinFreeCash beside Reduce under the RealTest selector: [PY] warns and ignores the floor

def test_reduce_ignores_the_account_floor_with_the_warning():
    frame = _panel(bars=90)
    options = {**DAILY, "max_invested": 30_000.0, "min_free_cash": 95_000.0}

    def build():
        return [AdvancedStrategy(name="R", side="long", entry_setup="C > C[1]", entry_time="next_open",
                                 exit_rule="BarsHeld >= 4", qty_type="shares", quantity=400.0, max_positions=3,
                                 reduce=True)]
    reference = _strict(build, frame, options)
    assert _has_warning(reference)
    # the floor is ignored: the trades equal the run without it, and Reduce cut some entry to the invested cap
    unbound = {k: v for k, v in options.items() if k != "min_free_cash"}
    assert _trades(_python(build, frame, unbound)) == _trades(reference)
    assert any(0.0 < t[-1] < 400.0 for t in _trades(reference))


# 4. StatsGroup MinFreeCash: separate strategy cash (the members' pool) and a tracker member

GROUP = {**HOURLY, "exposure_mode": "weight", "include_refused_entries": True}


def _members(tracker=False, tracker_first=False, **tracker_fields):
    def build():
        out = [_strategy("A", "long", entry_setup="C > 0", max_per_turn=2, quantity=0.08, allocation=0.5),
               _strategy("B", "long", entry_setup="C > 0", max_per_turn=2, quantity=0.06, allocation=0.3),
               _strategy("C", "short", entry_setup="C > 0", max_per_turn=2, quantity=0.07, allocation=0.2)]
        if tracker:
            # a tracker whose limit orders rest: they reserve the group's free cash
            t = _strategy("T", "long", entry_setup="C > 0", entry_limit="C * 0.99", max_per_turn=2,
                          qty_type="money", quantity=9_000.0, is_tracker=True, **tracker_fields)
            out = [t, *out] if tracker_first else [*out, t]
        return out
    return build


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("members,floor", [(["A", "B"], 62_000.0), (["B", "C"], 38_000.0), ("ALL", 75_000.0)])
def test_group_floor_with_separate_strategy_cash(members, floor, seed):
    options = {**GROUP, "shared_cash": False, "stats_groups": {"Book": {"strategies": members, "min_free_cash": floor}}}
    build = _members()
    frame = _frame(seed)
    reference = _strict(build, frame, options)
    _binds(build, frame, options, reference)
    assert "min_free_cash" in {row.get("cap_name") for row in reference[-1].get("refused_entries") or []}


@pytest.mark.parametrize("shared", [True, False], ids=("shared", "separate"))
def test_group_floor_with_a_tracker_member(shared):
    floor = 85_000.0 if shared else 75_000.0
    options = {**GROUP, "shared_cash": shared,
               "stats_groups": {"Book": {"strategies": ["A", "B", "T"], "min_free_cash": floor}}}
    build = _members(tracker=True)
    frame = _frame(0)
    reference = _strict(build, frame, options)
    _binds(build, frame, options, reference)
    if not shared:
        # the tracker's cash and resting orders are in the pool: without the tracker the members trade otherwise
        plain = {**options, "stats_groups": {"Book": {"strategies": ["A", "B"], "min_free_cash": floor}}}
        assert _trades(_python(build, frame, plain), {"A", "B"}) != _trades(reference, {"A", "B"})


def _close_members():
    # a ThisClose member beside NextOpen members and a tracker whose limit orders rest and die: the bar's ThisClose
    # pass returns each dead order's reservation to the pool ([PY] _tc_bounded_releases; engine.rs dead_orders)
    def build():
        return [*_close(), _strategy("T", "long", entry_setup="C > 0", entry_limit="C * 0.99", max_per_turn=2,
                                     qty_type="money", quantity=9_000.0, is_tracker=True)]
    return build


def _group(options, members, floor):
    return {**options, "stats_groups": {"Book": {"strategies": members, "min_free_cash": floor}}}


@pytest.mark.parametrize("floor", [70_000.0, 85_000.0])
def test_group_floor_counts_a_tracker_members_resting_orders(floor):
    # shared cash: the pool is the account's free cash either way (a tracker's fills leave the account cash alone), so
    # the only difference the tracker's membership makes to A and B is its resting orders' reservation ([PY]
    # _recompute_stats_group_caps; engine.rs allocate_and_fill initialize). T's Day orders rest across the bars, so
    # each bar's first pass finds them working; T runs first so its orders rest before A's and B's.
    build, frame = _members(tracker=True, tracker_first=True, entry_order_tif="day"), _frame(0)
    with_tracker = _strict(build, frame, _group(GROUP, ["A", "B", "T"], floor))
    without_tracker = _strict(build, frame, _group(GROUP, ["A", "B"], floor))
    assert _trades(with_tracker, {"A", "B"}) != _trades(without_tracker, {"A", "B"})


@pytest.mark.parametrize("shared", [True, False], ids=("shared", "separate"))
def test_group_floor_releases_a_tracker_members_dead_orders_on_the_this_close_pass(shared):
    build, frame = _close_members(), _frame(0)
    options = {**GROUP, "shared_cash": shared}
    floor = 85_000.0 if shared else 75_000.0
    bound = _group(options, ["A", "B", "C", "T"], floor)
    reference = _strict(build, frame, bound)
    _binds(build, frame, bound, reference)
    without_tracker = _python(build, frame, _group(options, ["A", "B", "C"], floor))
    assert _trades(reference, {"A", "B", "C"}) != _trades(without_tracker, {"A", "B", "C"})


# 5. account MinFreeCash on an ordinary pyramid add in a mixed ordinary + target book

def test_account_floor_blocks_a_pyramid_add_in_a_mixed_book():
    frame = _panel(bars=90)
    options = {"liquidate_on_end": True, "fee_model": "commission", "commission_fixed": 1.0,
               "selector_mode": "realtest", "allocator_mode": "realtest", "min_free_cash": 40_000.0}

    def build():
        return [_orders("o0", quantity_expr="40"), _target("t0", "If(C > C[3], 400, 100)"), *_pyramid()()[:1]]
    reference = _strict(build, frame, options)
    _binds(build, frame, options, reference)
    unbound = _python(build, frame, {k: v for k, v in options.items() if k != "min_free_cash"})
    # the floor binds on the add (P's entries are fixed shares the RealTest path never floors): P still adds, but
    # fewer shares than without the floor
    largest = [max(t[-1] for t in _trades(rows, {"P"})) for rows in (reference, unbound)]
    assert 300.0 < largest[0] < largest[1]


# 6. an older core build ignores these forms: they need its capability flag

@pytest.mark.parametrize("form", ["pyramid", "separate", "tracker"])
def test_min_free_cash_forms_need_a_newer_core(form, monkeypatch):
    import photon_rust_core

    monkeypatch.setattr(photon_rust_core, "supports_min_free_cash_forms", False)
    if form == "pyramid":
        build, frame, options = _pyramid(), _panel(bars=90), {**DAILY, "min_free_cash": 45_000.0}
    else:
        build, frame = _members(tracker=form == "tracker"), _frame(0)
        options = _group({**GROUP, "shared_cash": form != "separate"}, ["A", "B", "T"] if form == "tracker" else "ALL",
                         75_000.0)
    with pytest.raises(RustFallbackRefused, match="needs a newer Rust core build"):
        run_backtest(build(), frame, 100_000.0, {**options, "core": "rust_only"})


# Narrow refusals that stay

def test_group_floor_with_separate_cash_and_futures_collateral_keeps_its_refusal():
    def build():
        out = _members()()
        out[0] = _strategy("A", "long", entry_setup="C > 0", max_per_turn=2, quantity=0.08, allocation=0.5,
                           futures_margin="2000")
        return out
    options = {**GROUP, "shared_cash": False,
               "stats_groups": {"Book": {"strategies": "ALL", "min_free_cash": 50_000.0}}}
    with pytest.raises(RustFallbackRefused, match="MinFreeCash with separate strategy cash and futures collateral"):
        run_backtest(build(), _frame(0), 100_000.0, {**options, "core": "rust_only"})

