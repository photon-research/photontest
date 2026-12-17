"""Static panel-operation metadata and exact legacy helper expansions."""
import json

import pytest

from photontest import AdvancedStrategy
from photontest.engine.rust.lower import lower


def program_for(text, *, library=None, **kwargs):
    return lower([AdvancedStrategy(name="probe", side="long", entry_setup=text, exit_rule="0")], library or {}, **kwargs)


@pytest.mark.parametrize("options,mode", [({}, "default"), ({"rt_rank_mode": "realtest"}, "realtest"),
    ({"use_library_data_block": True}, "realtest"),
    ({"rt_rank_mode": " RealTest "}, "realtest"), ({"rt_rank_mode": None}, "default")])
def test_cross_nodes_keep_effective_library_rank_mode(options, mode):
    program = program_for("r > 0", library={"r": "#Rank(C)"}, options=options)
    cross = next(n for n in program.nodes if n.op == "cross:rank")
    assert cross.attr == mode
    assert program.flags[program.nodes.index(cross)] == {"cross"}


def _block(text, library=None, data=None, **fields):
    strategy = AdvancedStrategy(name="probe", side="long", entry_setup=text, exit_rule="0", **fields)
    return lower([strategy], library or {}, data, options={"use_library_data_block": True})


@pytest.mark.parametrize("text,library,data,mode", [
    ("R <= 1", {"R": "#Rank(C > C[1])"}, None, "realtest"),  # run.py: the Library ranks in realtest mode
    ("#Rank(C > C[1]) <= 1", None, None, "realtest"),  # hoisted into the Library (analysis.hoist_cross_sectionals)
    # expression_preparation: a Data producer ranks by rt_rank_mode itself
    ("D <= 1", None, {"D": {"expression": "#Rank(C > C[1])", "bar_size": "1d"}}, "default"),
    ("daily_setup", None, None, "default"),  # DailySetup is a producer request, prepared as a Data producer
])
def test_library_data_block_rank_mode_per_formula(text, library, data, mode):
    fields = {"daily_setup": "#Rank(C) <= 2"} if text == "daily_setup" else {}
    program = _block("C > 0" if fields else text, library, data, **fields)
    assert not program.refusals
    assert [node.attr for node in program.nodes if node.op == "cross:rank"] == [mode]


@pytest.mark.parametrize("fields", [dict(decision_timeframe="1w"),
                                    # EntryScore is not hoisted into the Library (analysis.CROSS_SECTIONAL_HOIST_FIELDS)
                                    dict(entry_score="If(#Rank(C) == 1, NaN, 1)")])
def test_library_data_block_rank_outside_the_library_mode_refuses(fields):
    text = "C > 0" if "entry_score" in fields else "#Rank(C) <= 2"
    program = _block(text, **fields)
    assert any("#Rank in a Library item a Data item reads, in a field [PY] does not hoist" in reason
               for reason in program.refusals), dict(program.refusals)


@pytest.mark.parametrize("text,library,refused", [
    ("quantity_multiplier_rt > 0", {"quantity_multiplier": "C / C[1]"}, None),
    ("CanTrade_like", {"CanTrade": "C > C[1]"}, None),
    ("CanTrade_like", {"Cantrade": "C > C[1]"}, "without a static Library formula"),  # run.py copies the exact key
    ("quantity_multiplier_rt > 0", {"quantity_multiplier": 0.5}, "without a static Library formula"),
    ("quantity_multiplier_rt > 0", {"quantity_multiplier": "S.Equity"}, "without a static Library formula"),
    ("Extern(AAA, CanTrade_like)", {"CanTrade": "C > C[1]"}, "an Extern"),
    ("#Rank(quantity_multiplier_rt) <= 2", {"quantity_multiplier": "C"}, "a cross-sectional function"),
])
def test_library_data_block_alias_reads(text, library, refused):
    program = _block(text, library)
    if refused is None:
        # a data column of the alias's name: [PY]'s lower-case lookup meets both
        beside = lower([AdvancedStrategy(name="probe", side="long", entry_setup=text, exit_rule="0")], library, None,
                       options={"use_library_data_block": True}, input_fields=(text.split()[0].lower(),))
        assert any("beside a data column" in reason for reason in beside.refusals)
    if refused is None:
        assert not program.refusals
        source = _block(text.replace("_rt", "").replace("CanTrade_like", "CanTrade"), library)
        assert program.nodes == source.nodes
    else:
        assert any(refused in reason for reason in program.refusals), dict(program.refusals)


def test_extern_symbol_selector_is_metadata_and_operand_stays_on_clock():
    program = program_for("Extern(~Daily, Extern($BTCUSDT, C + V))", base_timeframe="1h")
    extern = next(n for n in program.nodes if n.op == "fn:extern")
    assert extern.attr == "BTCUSDT"
    assert len(extern.args) == 1
    assert extern.clock == program.nodes[extern.args[0]].clock == "1d"
    assert not program.refusals


@pytest.mark.parametrize("name,op,source,period", [
    ("highest_H_30_avail", "fn:highest", "H", 30),
    ("lowest_C_180_avail", "fn:lowest", "C", 180),
    ("ma_20_avail", "fn:ma", "C", 20),
    ("ma_volume_7_avail", "fn:ma", "V", 7),
    ("ma_dollar_5_avail", "fn:ma", None, 5),
])
def test_available_helpers_expand_to_union_calendar_series(name, op, source, period):
    program = program_for(name, options={"use_available_bars": False})
    root = program.nodes[program.strategies[0]["entry_setup"]]
    assert root.op == op
    # B4 marks MA aliases explicitly because plain fixed-count MA keeps its existing window.
    assert root.attr == (True, True, op == "fn:ma", False)
    assert program.nodes[root.args[1]].attr == period
    assert program.nodes[root.args[2]].attr == "C"
    operand = program.nodes[root.args[0]]
    if source is None:  # IndicatorCacheV2 ma_dollar: (C * V).astype(float32), a float32 product
        assert operand.op == "round32"
        operand = program.nodes[operand.args[0]]
    assert (operand.op, operand.attr) == (("field", source) if source else ("bin*", None))
    assert not program.refusals


def test_self_reference_binds_expression_root_separately_on_each_clock():
    # (with the producer plan [PY] raises on the recursive Library item: checked on the base path)
    program = program_for("Acc + Extern(~Daily, Acc)", library={"Acc": "If(BarNum == 1, C, Acc[1] + C)"},
                          base_timeframe="1h", producer_plan=False)
    placeholders = [n for n in program.nodes if n.op == "selfref"]
    assert len(placeholders) == 2
    assert {n.clock for n in placeholders} == {"", "1d"}
    for node in placeholders:
        assert isinstance(node.attr, int)
        root = program.nodes[node.attr]
        assert root.op == "fn:if"
        assert root.clock == node.clock
        assert program.flags[node.attr] == {"seq"}
    # Metadata backedges are JSON integers, while ordinary inputs stay topological.
    assert all(isinstance(n["attr"], int) for n in json.loads(program.to_json())["nodes"] if n["op"] == "selfref")
    assert all(arg < ident for ident, node in enumerate(program.nodes) for arg in node.args)
    assert not program.refusals


def test_data_self_reference_binds_its_declared_clock_root():
    program = program_for("Acc", data_definitions={"Acc": {
        "expression": "If(BarNum == 1, C, Acc[1] + C)", "bar_size": "1d"}}, base_timeframe="1h")
    placeholder = next(n for n in program.nodes if n.op == "selfref")
    assert isinstance(placeholder.attr, int)
    root = program.nodes[placeholder.attr]
    assert placeholder.clock == root.clock == "1d"
    assert root.op == "fn:if"
    assert program.flags[placeholder.attr] == {"seq"}
    assert not program.refusals


@pytest.mark.parametrize("definitions", [
    {"Acc": {"expression": "Acc + 1", "bar_size": "1d"}},
    {"Acc": {"expression": "Other[1]", "bar_size": "1d"},
     "Other": {"expression": "Acc[1]", "bar_size": "1d"}},
])
def test_data_cycles_require_direct_lagged_self_reference(definitions):
    # through the producer plan the cycle is between requests ([PY]: "cyclic Data/Extern clock dependency")
    program = program_for("Acc", data_definitions=definitions, base_timeframe="1h")
    assert any(refusal.startswith(("cycle:", "plan:")) for refusal in program.refusals), program.refusals
    assert not any(n.op == "selfref" for n in program.nodes)


def test_normalized_symbol_literals_are_decoded_without_changing_dynamic_flags():
    literal = "BTCUSDT".encode().hex()
    program = program_for(f"__rts_symbol == __rts_symbol_literal_{literal}")
    symbol = next(n for n in program.nodes if n.op == "synth:native_symbol")
    value = next(n for n in program.nodes if n.op == "synth:symbol_literal")
    assert symbol.attr is None
    assert value.attr == "BTCUSDT"
    assert not any(program.flags)
    assert not program.refusals


def test_dvf_metadata_names_declared_column():
    program = program_for("Funding", data_definitions={"Funding": {
        "expression": "#DataValueFile #DVFAlign #DVFFill", "value_file": "funding.csv", "bar_size": "1d"}})
    node = next(n for n in program.nodes if n.op == "dvf")
    assert node.attr == ("funding.csv", "#datavaluefile #dvfalign #dvffill", "funding")


def test_library_definitions_override_helper_names_and_dynamic_classification_is_unchanged():
    program = program_for("ma_20_avail + Extern(@other, Shares)", library={"ma_20_avail": "C * 2"})
    assert not any(n.op.startswith("helper:") for n in program.nodes)
    assert program.flags[program.strategies[0]["entry_setup"]] == {"portfolio", "position"}
    assert not program.refusals


@pytest.mark.parametrize("available", [False, True])
def test_data_scalar_aliases_become_fixed_producer_counts(available):
    program = program_for("Top", library={"Unused": "0"}, base_timeframe="1h",
                          options={"use_available_bars": available, "rt_library_use_available_bars": not available},
                          data_definitions={"Window": {"expression": "3", "bar_size": "1d"},
                                            "Top": {"expression": "Highest(H,Min(BarNum,Window))",
                                                    "bar_size": "1d"}})
    node = next(n for n in program.nodes if n.op == "fn:highest")
    assert program.nodes[node.args[1]].op == "const"
    assert program.nodes[node.args[1]].attr == 3
    # a min(BarNum, n) count reads the available bars whatever UseAvailableBars says (native RealTest)
    assert node.attr == (True, True, False, False)
    assert node.clock == "1d"


@pytest.mark.parametrize("text,library,options,expected", [
    ("rt_ma(V,3)", {}, {}, True),
    ("base", {"base": "rt_ma(V,3)"}, {}, True),
    ("Extern(~Daily,rt_ma(V,3))", {}, {}, True),
    ("rt_ma(V,3)", {}, {"use_available_bars": True}, True),
    ("rt_ma(V,3)", {}, {"use_available_bars": True, "rt_library_use_available_bars": False}, False),
])
def test_native_rt_window_context_selects_its_existing_availability(text, library, options, expected):
    program = program_for(text, library=library, options=options, base_timeframe="1h")
    node = next(n for n in program.nodes if n.op == "fn:rt_ma")
    assert node.attr[0] is expected


def test_non_scalar_data_counts_remain_formula_nodes():
    program = program_for("Top", data_definitions={"Window": {"expression": "C", "bar_size": "1d"},
        "Top": {"expression": "Highest(H,Min(BarNum,Window))", "bar_size": "1d"}}, base_timeframe="1h")
    node = next(n for n in program.nodes if n.op == "fn:highest")
    assert program.nodes[node.args[1]].op == "fn:min"


@pytest.mark.parametrize('text', ['Top + DeclaredTop', 'DeclaredTop + Top'])
def test_data_alias_window_refusal_is_independent_of_library_cache_order(text):
    # [PY] resolves the static Library item with a Data request as its count (and raises): refused, [PY] reports it
    program = program_for(text, library={'Top': 'Highest(H,Min(BarNum,Window))'},
                          base_timeframe='1d', data_definitions={
                              'Window': {'expression': '3', 'bar_size': '1d'},
                              'DeclaredTop': {'expression': 'Top', 'bar_size': '1d'},
                          })
    assert any('a Library count reads a Data item' in refusal for refusal in program.refusals), program.refusals
