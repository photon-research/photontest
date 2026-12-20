"""Wire the supported allocation slice, and refuse formulas the engine cannot execute."""
from __future__ import annotations

import json

import pytest

from photontest import AdvancedStrategy
from photontest.engine.rust.dispatch import RustUnsupported
from photontest.engine.rust.lower import lower
from photontest.engine.rust.normalize import normalize
from photontest.engine.rust.spec import portfolio_spec


OPTIONS = {"timeframe": "1h", "selector_mode": "realtest", "allow_negative_free_cash": True,
           "liquidate_on_end": True}


def _strategy(name: str, **fields) -> AdvancedStrategy:
    return AdvancedStrategy(name=name, side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 3",
                            **{"entry_limit": "C * 0.99", **fields})


def _spec(strategies=None, **options):
    norm = normalize(strategies or [_strategy("A"), _strategy("B")], {**OPTIONS, **options})
    program = lower(norm.strategies, norm.library, parameters=norm.options.get("parameters"),
                    base_timeframe="1h", options=norm.options)
    assert not program.refusals
    return json.loads(portfolio_spec(norm.strategies, program, norm.options, 100_000))


def test_supported_fields_and_both_symbol_cap_scopes():
    spec = _spec([
        _strategy("A", entry_limit=None, entry_stop="C * 1.01", setup_skip="NetExp > 1",
                  max_setups="10 - PosCount"),
        _strategy("B", entry_limit=None, entry_time="ThisClose"),
    ], max_symbol_exposure=0.2, parameters={"slots": 4}, stats_groups={
        "Pair": {"strategies": ["B", "A", "A"], "max_entries": "Max(0, slots - PosCount)",
                 "max_positions": 3},
        "Combined": {"members": ["ALL"], "max_same_symbol": 2, "max_gross_exposure": 1.4,
                     "max_symbol_exposure": 0.15},
    })
    assert spec["max_symbol_exposure"] == 0.2
    assert [group["name"] for group in spec["stats_groups"]] == ["Combined", "Pair"]
    combined, pair = spec["stats_groups"]
    assert combined["members"] == pair["members"] == [0, 1]
    assert combined["max_same_symbol"] == 2
    assert combined["max_gross_exposure"] == 1.4
    assert combined["max_symbol_exposure"] == 0.15
    assert pair["max_entries_rule"] == "Max(0, slots - PosCount)"  # run() gives the core its allowance table
    assert pair["max_positions"] == 3
    assert {"entry_stop", "setup_skip", "max_setups"} <= spec["strategies"][0]["fields"].keys()
    assert spec["strategies"][1]["entry_time"] == "this_close"


@pytest.mark.parametrize("expression", ["Extern(@Leader, Shares = 0)", "Extern(@Leader, FillPrice > 0)"])
def test_exit_extern_obeys_python_field_contract(expression):
    with pytest.raises(RustUnsupported, match="Extern position reads.*Python field contract"):
        _spec([AdvancedStrategy(name="A", side="long", entry_setup="C > 0", exit_rule=expression)])


@pytest.mark.parametrize("rule", ["Max(0, C - PosCount)", "Max(0, 3 - PosCount[1])", "Max(0, Positions)"])
def test_refuses_other_group_entry_formulas(rule):
    with pytest.raises(RustUnsupported, match="scalar formulas and S.Positions only"):
        _spec(stats_groups={"Pair": {"members": ["A", "B"], "max_entries": rule}})


@pytest.mark.parametrize("rule,most,table", [
    ("3", 12, (3,)), ("true", 12, (1,)), ("Max(0, 3 - PosCount)", 12, (3, 2, 1, 0)),
    ("Max(0, 3 - S.Positions * 2)", 12, (3, 1, 0)), ("iif(PosCount >= 2, 0, 5)", 12, (5, 5, 0)),
    ("Max(0, 9 - PosCount)", 4, (9, 8, 7, 6, 5)),
    ("Max(0, 2.5 - PosCount)", 12, None), ("Min(0, 3 - PosCount)", 12, None), ("Sqrt(1 - PosCount)", 12, None)])
def test_group_entry_table_per_position_count(rule, most, table):
    from photontest.engine.rust.spec import _group_entry_rule, _group_entry_table

    # _group_entry_rule gives (rule, reads_book) since row 7; a scalar rule keeps the table
    parsed, book = _group_entry_rule(rule, {}, "Pair")
    assert not book and _group_entry_table(parsed, most) == table


@pytest.mark.parametrize("members,reason", [(["ALL", "A"], "wildcard"),
                                           (["a"], "unresolved member"),
                                           (["Missing"], "unresolved member"),
                                           ("A", "exact strategy names")])
def test_refuses_unsupported_members(members, reason):
    with pytest.raises(RustUnsupported, match=reason):
        _spec(stats_groups={"Pair": {"members": members}})


def test_skips_unresolved_members_with_the_option():
    # [PY] compiler.py skips them (allow_unresolved_group_members), the ALL-with-a-name list stays refused
    spec = _spec(allow_unresolved_group_members=True, stats_groups={"Pair": {"members": ["B", "Missing", "A"]}})
    assert spec["stats_groups"][0]["members"] == [0, 1]
    with pytest.raises(RustUnsupported, match="wildcard"):
        _spec(allow_unresolved_group_members=True, stats_groups={"Pair": {"members": ["ALL", "Missing"]}})


def test_refuses_mixed_clock_group_entry_budget():
    with pytest.raises(RustUnsupported, match="same clock"):
        _spec([_strategy("A"), _strategy("B", decision_timeframe="1d")],
              stats_groups={"Pair": {"members": ["A", "B"], "max_entries": "Max(0, 3 - PosCount)"}})


def test_empty_group_has_no_budget_and_unsupported_cap_is_refused():
    assert _spec(stats_groups={"Empty": {"members": []}})["stats_groups"][0]["members"] == []
    with pytest.raises(RustUnsupported, match="requires members"):
        _spec(stats_groups={"Empty": {"members": [], "max_entries": "Max(0, 3 - PosCount)"}})
    with pytest.raises(RustUnsupported, match="max_net_invested is not supported"):
        _spec(stats_groups={"Pair": {"members": ["A", "B"], "max_net_invested": 2000.0}})


def test_caps_are_emitted_with_rt_group_caps_false_as_python_compiles_them():
    # compiler.py emits numeric caps independent of this legacy option.
    group = _spec(rt_group_caps=False, stats_groups=[
        {"name": "Pair", "members": ["A", "B"], "MaxPositions": 2, "MaxGrossExp": 0.3}
    ])["stats_groups"][0]
    assert group["max_positions"] == 2
    assert group["max_gross_exposure"] == 0.3


def test_marks_open_only_price_timing_and_passes_close_price_orders():
    assert _spec([_strategy("A", entry_time="NextOpen")])["strategies"][0]["price_at_open"] is True
    # Row 35: a close price order runs on the core's close pass (it was refused)
    row = _spec([_strategy("A", entry_time="ThisClose")])["strategies"][0]
    assert row["entry_time"] == "this_close" and "entry_limit" in row["fields"]
    assert _spec([_strategy("A", entry_time="Intraday")])["strategies"][0]["entry_time"] == "next_open"


def test_entry_score_passes_static_root_and_refuses_runtime():
    assert "entry_score" in _spec([_strategy("A", entry_score="-C")])["strategies"][0]["fields"]
    for rule in ("PosCount", "Shares"):
        with pytest.raises(RustUnsupported, match="runtime EntryScore"):
            _spec([_strategy("A", entry_score=rule)])


@pytest.mark.parametrize("field", ["exit_limit_time", "exit_stop_time"])
def test_explicit_intraday_exit_timing_is_supported(field):
    level = {"exit_limit_time": {"exit_limit": "C * 1.02"}, "exit_stop_time": {"exit_stop": "C * 0.98"}}[field]
    _spec([_strategy("A", **{field: "intraday", **level})])
    _spec([_strategy("A", **{field: "next_open", **level})])  # C17 (W4.5) on the base clock
    # 543 P3-b2 row 34 (1886e8434): NextOpen on a Daily clock runs, Rust == Python loop in
    # tests/test_rust_parity_p3_exit_levels.py::test_next_open_levels_on_a_strategy_clock_or_session
    _spec([_strategy("A", **{field: "next_open", **level}, decision_timeframe="1d")])
    with pytest.raises(RustUnsupported, match=field):
        _spec([_strategy("A", **{field: "this_close", **level}, decision_timeframe="1d")])


def test_clock_managed_mixed_daily_and_plain_explicit_hourly():
    assert _spec([_strategy("A"), _strategy("B", decision_timeframe="1d")])["clock_managed"] is True
    assert _spec([_strategy("A", decision_timeframe="1h")])["clock_managed"] is False


@pytest.mark.parametrize("options,fields", [
    ({"data_definitions": {"DailyClose": {"expression": "C", "bar_size": "1d"}}}, {}),
    ({}, {"entry_setup": "Extern(~Daily, C) > 0"}),
])
def test_clock_managed_for_hourly_expression_bindings(options, fields):
    strategy = _strategy("A")
    for name, value in fields.items():
        setattr(strategy, name, value)
    assert _spec([strategy], **options)["clock_managed"] is True


def test_managed_clocks_refuse_exec_fillprice_basis():
    with pytest.raises(RustUnsupported, match="rt_fillprice_pre_fee=False"):
        _spec([_strategy("A", decision_timeframe="1d")], rt_fillprice_pre_fee=False)
    assert _spec(rt_fillprice_pre_fee=False)["clock_managed"] is False


def test_daily_base_keeps_legacy_clock_contract():
    assert _spec([_strategy("A", decision_timeframe="1d")], timeframe="1d")["clock_managed"] is False


# Codex P2 review: configurations the Rust core would get wrong are refused (whole run falls back to Python).
import pytest as _pytest

from photontest import AdvancedStrategy as _Strategy
from photontest.engine.rust import spec as _spec_module
from photontest.engine.rust.dispatch import RustUnsupported as _Refused
from photontest.engine.rust.lower import lower as _lower
from photontest.engine.rust.normalize import normalize as _normalize

_OPTS = {"timeframe": "1h", "selector_mode": "realtest", "allocator_mode": "realtest", "rt_selection_mode": "turns",
         "shared_cash": True, "use_combined_equity": True, "allow_negative_free_cash": True, "liquidate_on_end": True}


def _refusal(options=None, **fields):
    base = dict(name="X", side="long", entry_setup="C > 0", entry_limit="C * 0.99", exit_rule="BarsHeld >= 2")
    base.update(fields)
    opts = {**_OPTS, **(options or {})}
    norm = _normalize([_Strategy(**base)], opts)
    program = _lower(norm.strategies, norm.library, None, None, "1h", options=norm.options)
    with _pytest.raises(_Refused) as info:
        _spec_module.portfolio_spec(norm.strategies, program, norm.options, 100_000.0)
    return str(info.value)


def test_runtime_setup_score_is_refused():
    assert "SetupScore" in _refusal(setup_score="Extern(@X, Shares) + C")


def test_portfolio_reads_outside_their_fields_are_refused():
    assert "exit_rule" in _refusal(exit_rule="NetExp > 0.1")


def test_unimplemented_options_and_fields_are_refused():
    assert "max_new_entries_per_strategy" in _refusal({"max_new_entries_per_strategy": 1})


def test_allow_no_volume_false_uses_native_nonflat_volume_gate():
    assert _spec([_strategy("A", allow_no_volume=False)])["strategies"][0]["volume_mode"] == 2
