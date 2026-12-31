"""Bounded RES-9 literal semantics from native f_nan_literal_* scans.

Followup controls also settle RHS/grouped literals, constant 0/0 and native4 nesting.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import flatten_expr
from photontest.engine.exits import eval_flatexpr_scalar
from photontest.engine.library import resolve_library
from photontest.expr_eval import BarContext, RowContext, eval_row, eval_scalar
from photontest.expr_parser import parse_expression
from photontest.normalize import normalize_expression
from photontest.rts_import import normalize_imported_rts_expression, normalize_pt_expr


@pytest.mark.parametrize("mode", ["scalar", "vector", "prepared", "flat"])
@pytest.mark.parametrize("formula,expected", [
    ("NaN", np.nan),  # f_nan_literal_bare: no entry
    ("IF(NaN,11,22)", 11.0),
    ("not NaN", 0.0),
    ("NaN and 0", np.nan),
    ("NaN and 1", np.nan),
    ("NaN or 0", np.nan),
    ("NaN or 1", np.nan),
    ("(NaN) and 0", 0.), ("(NaN) and 1", 1.),
    ("(NaN) or 0", np.nan), ("(NaN) or 1", np.nan),
    ("0 and NaN", 0.), ("1 and NaN", 1.),
    ("0 or NaN", 1.), ("1 or NaN", 1.),
    ("0/0", 0.), ("IF(0/0,11,22)", 22.), ("not (0/0)", 1.),
    ("IF(NaN and 1,11,22)", np.nan),  # nan_nested_0
    ("IF((NaN) and 1,11,22)", 11.),  # nan_nested_1
    ("not (NaN or 1)", np.nan),  # nan_nested_2
    ("not ((NaN) or 1)", 0.),  # nan_nested_3
    ("5 and 7", 1.), ("5 or 7", 5.),  # nan_nested_4/5
])
def test_native_direct_literal_nan_on_existing_evaluation_paths(formula, expected, mode):
    expression = normalize_imported_rts_expression(formula)
    ast = parse_expression(expression)
    arrays = {"C": np.ones((3, 2))}
    if mode == "scalar":
        actual = eval_scalar(ast, BarContext(data={"C": 1.0}))
    elif mode == "vector":
        actual = eval_row(ast, RowContext(data=arrays, dtype=np.float64))
    elif mode == "prepared":
        actual = resolve_library({"value": expression}, arrays, dtype=np.float64)["value"]
    else:
        flat = flatten_expr(ast, {"C": 0})
        actual = eval_flatexpr_scalar(
            flat.node_ops, flat.node_values, flat.node_children, flat.node_matrix_ids,
            0, 0, 0, 0.0, np.asarray([arrays["C"]]),
            0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
        )
    np.testing.assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize("operator", ["&", "|", "&&", "||"])
@pytest.mark.parametrize("normalizer", [normalize_imported_rts_expression, normalize_pt_expr])
def test_imported_native_rejected_boolean_symbols_fail_clearly(operator, normalizer):
    with pytest.raises(ValueError, match="Boolean operator.*no symbolic and/or"):
        normalizer(f"NaN {operator} 1")


@pytest.mark.parametrize("formula", [
    "IF(S.Number[1],11,22)", "IF(TradeStatAvg(T.Profit,2),11,22)",
    "IF(ma_3_avail,1,0)",
])
def test_native_source_rules_do_not_reinterpret_prepared_catalogue_nan_guards(formula):
    assert normalize_pt_expr(formula) == normalize_expression(
        formula, source="realtest", resolve_functions=True)


@pytest.mark.parametrize("formula,expected", [
    ("IF((NaN) and 1,S.Number,22)", "if((true & 1), RTNumber, 22)"),
    ("IF(NaN and 1,S.Number,22)", "(nan + 0)"),
    ("not ((NaN) or 1) + S.Number", "(0 + RTNumber)"),
])
def test_native_grouped_literal_provenance_survives_catalogue_lowering(formula, expected):
    assert normalize_pt_expr(formula) == expected


def test_native_warmup_condition_refuses_before_availability_helper_lowering():
    with pytest.raises(ValueError, match="RealTest computed/warmup NaN"):
        normalize_pt_expr("IF(MA(C,MIN(BarNum,3)),1,0)")


def test_cross_beside_another_condition_is_a_plain_yes_or_no():
    """Cross compares two values: it is false while an average is not there yet."""
    assert normalize_imported_rts_expression("C > 5 and Cross(C, MA(C, 4))") == "((C > 5) & rt_cross(C, rt_ma(C, 4)))"


def test_boolean_symbols_inside_quoted_literals_are_preserved():
    expression = 'IF(NaN, "Close & && | || NaN", "not NaN")'
    normalized = normalize_imported_rts_expression(expression)
    assert eval_scalar(parse_expression(normalized), BarContext(data={})) == "Close & && | || NaN"


@pytest.mark.parametrize("resolve_functions", [False, True])
def test_native_source_lowering_preserves_single_quoted_literals(resolve_functions):
    expression = "IF(NaN, 'Close & && | || NaN', 'not NaN')"
    assert normalize_imported_rts_expression(expression, resolve_functions=resolve_functions) == (
        "if(1, 'Close & && | || NaN', 'not NaN')")


@pytest.mark.parametrize("section", ["TestScan", "Trades", "Results", "Graphs"])
@pytest.mark.parametrize("operator", ["&", "|", "&&", "||"])
def test_native_symbol_refusal_also_covers_preserved_output_formulas(tmp_path, section, operator):
    from photontest.rts_import import import_rts
    path = tmp_path / "output.rts"
    path.write_text(f"Strategy: Probe\n    EntrySetup: True\n{section}:\n    Obs: C {operator} 1\n")
    with pytest.raises(ValueError, match="Boolean operator"):
        import_rts(path)


@pytest.mark.parametrize("formula", ["NaN", "IF(NaN,11,22)", "not NaN", "NaN and 0", "NaN or 1", "NaN & 0", "NaN | 1"])
def test_photon_native_formulas_keep_existing_semantics(formula):
    assert normalize_expression(formula, source="photontest") == formula


@pytest.mark.parametrize("formula", [
    "IF((PosCount-PosCount)/(PosCount-PosCount),11,22)",
    "not ((PosCount-PosCount)/(PosCount-PosCount))",
    "((PosCount-PosCount)/(PosCount-PosCount)) and 1",
    "((PosCount-PosCount)/(PosCount-PosCount)) or 1",
    "IF(MA(C,999),11,22)",
])
def test_native_computed_provenance_forms_fail_clearly(formula):
    with pytest.raises(ValueError, match="RealTest.*(?:provenance|unavailable startup)"):
        normalize_imported_rts_expression(formula)


@pytest.mark.parametrize("formula", ["IF((NaN), C, 22) and C>0", "C>0 or not (NaN)",
                                      "IF(NaN, 11, 22) + NaN", "#sum(IF(NaN,1,0))",
                                      "(NaN) and 1", "1 and NaN",
                                      "IF(NaN and 1,11,22)", "not (NaN or 1)",
                                      "not ((NaN) or 1)", "5 or 7"])
def test_literal_lowering_is_idempotent_and_keeps_source_word_operators(formula):
    normalized = normalize_imported_rts_expression(formula)
    assert normalize_imported_rts_expression(normalized) == normalized
    assert "&" not in normalized and "|" not in normalized


@pytest.mark.parametrize("formula", ["IF(NaN+0,11,22)", "not (NaN+0)", "(NaN+0) and 0"])
def test_arithmetic_nan_keeps_its_computed_source_identity(formula):
    with pytest.raises(ValueError, match="RealTest computed/warmup NaN"):
        normalize_imported_rts_expression(formula)


@pytest.mark.parametrize("formula", ["IF(NaN or 1,11,22)", "not (NaN and 1)"])
def test_unsettled_nested_nan_condition_still_refuses(formula):
    with pytest.raises(ValueError, match="RealTest computed/warmup NaN"):
        normalize_imported_rts_expression(formula)


@pytest.mark.parametrize("formula", ["(5 or 7) or 9", "(0/0) or (5 or 7)"])
def test_constant_or_composition_is_independent_of_normalization_count(formula):
    normalized = normalize_imported_rts_expression(formula)
    assert normalize_imported_rts_expression(normalized) == normalized
    assert eval_scalar(parse_expression(normalized), BarContext(data={})) == 5.


@pytest.mark.parametrize("formula", ["(5 or 7) or 9", "(0/0) or (5 or 7)"])
@pytest.mark.parametrize("engine", ["off"])
def test_imported_constant_or_quantity_is_independent_of_full_rt_preparation(tmp_path, monkeypatch, formula, engine):
    import pandas as pd
    import photontest.engine.run as run_module
    from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.rts_import import import_rts

    source = tmp_path / "constant_or.rts"
    source.write_text(f'''Strategy: Probe
    EntrySetup: True
    EntryTime: NextOpen
    ExitRule: BarsHeld>=1
    ExitTime: NextOpen
    Quantity: {formula}
    QtyType: Shares
    QtyRound: 0
    Commission: 0
    Slippage: 0
''')
    config, notes = import_rts(source)
    assert not [note for note in notes if note.level == "error"]
    index = pd.MultiIndex.from_product([pd.bdate_range("2024-08-26", periods=6), ["AAA"]],
                                      names=["date", "symbol"])
    panel = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.}, index=index)
    paths = []
    real = run_module.run_simulation

    def capture(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", capture)
    quantities = []
    for full_rt in [False, True]:
        strategies = build_advanced_strategies_from_config(PortfolioConfig.from_dict(config))
        result = run_module.run_backtest(strategies, panel, 10000.,
            {**config["engine_options"], "bar_core": engine, "full_rt_compatibility": full_rt})
        quantities.append([trade["shares"] for trade in result["trades"]])
    assert paths == ([None, None] if engine == "off" else ["core", "core"])
    assert quantities[0] and quantities[0] == quantities[1]
    assert all(shares == 5. for shares in quantities[0])



@pytest.mark.parametrize("formula", ["5 or NaN", "(5 or 7) or NaN"])
def test_unsettled_numeric_nan_or_refuses_before_a_second_normalization(formula):
    with pytest.raises(ValueError, match="Numeric OR with a missing right side is not supported"):
        normalize_imported_rts_expression(formula)


@pytest.mark.parametrize("formula", ["5 or NaN", "(5 or 7) or NaN"])
@pytest.mark.parametrize("field", ["Quantity", "EntrySetup"])
def test_unsettled_numeric_nan_or_is_a_clear_import_error(tmp_path, formula, field):
    from photontest.rts_import import import_rts
    path = tmp_path / "numeric_nan.rts"
    setup = formula if field == "EntrySetup" else "True"
    quantity = formula if field == "Quantity" else "10"
    path.write_text(f"Strategy: Probe\n    EntrySetup: {setup}\n    Quantity: {quantity}\n")
    with pytest.raises(ValueError, match="Numeric OR with a missing right side is not supported"):
        import_rts(path)


def test_native_missing_data_alias_is_a_clear_import_error(tmp_path):
    from photontest.rts_import import import_rts
    path = tmp_path / 'alias.rts'
    path.write_text('Data:\n    ProbeAlias: NaN\nStrategy: Probe\n    EntrySetup: IF(ProbeAlias,11,22)\n')
    _, notes = import_rts(path)
    assert any(note.level == 'error' and 'NaN aliases are unavailable' in note.message for note in notes)


@pytest.mark.parametrize("formula", ["IF(Alias2,11,22)", "not Alias2", "Alias2 and 1", "Alias2 or 1",
    "IF(-Alias2,1,0)", "IF(ABS(Alias2),1,0)", "IF(Alias2[0],1,0)"])
def test_native_bare_warmup_alias_condition_is_a_clear_import_error(tmp_path, formula):
    from photontest.rts_import import import_rts
    path = tmp_path / 'alias.rts'
    path.write_text(f'Data:\n    ProbeAlias: MA(C,3)\n    Alias2: ProbeAlias\nStrategy: Probe\n    EntrySetup: {formula}\n')
    _, notes = import_rts(path)
    assert any(note.level == 'error' and 'bare warmup alias' in note.message for note in notes)


def test_warmup_alias_comparison_keeps_existing_condition_contract(tmp_path):
    from photontest.rts_import import import_rts
    path = tmp_path / 'alias.rts'
    path.write_text('Data:\n    ProbeAlias: MA(C,3)\nStrategy: Probe\n    EntrySetup: IF(ProbeAlias>0,11,22)\n')
    _, notes = import_rts(path)
    assert not [note for note in notes if note.level == 'error']


def test_importer_does_not_hide_bare_warmup_condition_in_resolved_identifier(tmp_path):
    from photontest.rts_import import import_rts
    path = tmp_path / 'warmup.rts'
    path.write_text('Strategy: Probe\n    EntrySetup: IF(MA(C,3),11,22)\n')
    with pytest.raises(ValueError, match='computed/warmup NaN'):
        import_rts(path)


def test_runtime_missing_alias_condition_is_a_clear_import_error(tmp_path):
    from photontest.rts_import import import_rts
    path = tmp_path / 'runtime_alias.rts'
    path.write_text('Library:\n    ProbeAlias: (S.Positions-S.Positions)/(S.Positions-S.Positions)\n'
                    'Strategy: Probe\n    EntrySetup: IF(ProbeAlias,11,22)\n')
    _, notes = import_rts(path)
    assert any(note.level == 'error' and 'runtime alias Boolean' in note.message for note in notes)


@pytest.mark.parametrize('derived,entry', [('-ProbeAlias','IF(Derived,1,0)'),
    ('ABS(ProbeAlias)','IF(Derived,1,0)'), ('IF(ProbeAlias,1,0)','Derived')])
def test_warmup_alias_cannot_bypass_refusal_through_data_definition(tmp_path, derived, entry):
    from photontest.rts_import import import_rts
    path = tmp_path / 'derived_alias.rts'
    path.write_text(f'Data:\n    ProbeAlias: MA(C,3)\n    Derived: {derived}\n'
                    f'Strategy: Probe\n    EntrySetup: {entry}\n')
    _, notes = import_rts(path)
    assert any(note.level == 'error' and 'bare warmup alias' in note.message for note in notes)


@pytest.mark.parametrize('safe', ['IF(1,1,ProbeAlias)', 'IF(0,ProbeAlias,1)',
    'IF(True,1,ProbeAlias)', 'IF(False,ProbeAlias,1)'])
def test_unselected_warmup_alias_does_not_refuse_a_finite_conditional_result(tmp_path, safe):
    from photontest.rts_import import import_rts
    path = tmp_path / 'safe_alias.rts'
    path.write_text(f'Data:\n    ProbeAlias: MA(C,3)\n    Safe: {safe}\n'
                    'Strategy: Probe\n    EntrySetup: IF(Safe,1,0)\n')
    _, notes = import_rts(path)
    assert not [note for note in notes if note.level == 'error']


@pytest.mark.parametrize("formula,enters", [("NaN", False), ("IF(NaN,11,22)", True),
    ("not NaN", False), ("NaN and 0", False), ("NaN and 1", False),
    ("NaN or 0", False), ("NaN or 1", False), ("(NaN) and 1", True),
    ("0 or NaN", True), ("IF(0/0,11,22)", True),
    ("IF(NaN and 1,11,22)", False), ("IF((NaN) and 1,11,22)", True),
    ("not (NaN or 1)", False), ("not ((NaN) or 1)", False),
    ("5 and 7", True), ("5 or 7", True)])
def test_imported_literal_entry_setup_matches_loop_and_core(tmp_path, monkeypatch, formula, enters):
    import pandas as pd
    import photontest.engine.run as run_module
    from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.engine.state_digest import state_digest
    from photontest.rts_import import import_rts

    source = tmp_path / "literal.rts"
    source.write_text(f'''Settings:
    AccountSize: 10000
Strategy: Probe
    EntrySetup: {formula}
    EntryTime: NextOpen
    ExitRule: BarsHeld>=1
    ExitTime: NextOpen
    Quantity: IF(NaN,11,22)
    QtyType: Shares
    QtyRound: 0
    Commission: 0
    Slippage: 0
''')
    config, notes = import_rts(source)
    assert not [note for note in notes if note.level == "error"]
    index = pd.MultiIndex.from_product([pd.bdate_range("2024-08-26", periods=6), ["AAA"]],
                                      names=["date", "symbol"])
    panel = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1000.}, index=index)
    paths = []
    real = run_module.run_simulation

    def capture(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", capture)
    strategies = build_advanced_strategies_from_config(PortfolioConfig.from_dict(config))
    loop = run_module.run_backtest(strategies, panel, 10000., {**config["engine_options"], "bar_core": "off"})
    core = run_module.run_backtest(strategies, panel, 10000., {**config["engine_options"], "bar_core": "auto"})
    assert paths == [None, None]
    assert state_digest(loop) == state_digest(core)
    rows = core if isinstance(core, list) else [core]
    trades = [trade for row in rows if row.get("strategy_name") != "PORTFOLIO" for trade in row["trades"]]
    assert bool(trades) == enters
    assert all(trade["shares"] == 11. for trade in trades)
