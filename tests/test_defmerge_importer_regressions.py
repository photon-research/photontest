from __future__ import annotations

import pytest

from photontest.dsl_special_forms import special_form_issues
from photontest.normalize import normalize_expression
from photontest.rts_import import import_rts


@pytest.mark.parametrize("resolve_functions", [False, True])
@pytest.mark.parametrize("expression", [
    "2 or 3", "0/0", "IF(NaN,11,22)", "not NaN",
    "IF(MA(C,3),1,0)", "MA(C,3) & true", "C > 0 && C < 200",
])
def test_shared_realtest_normalization_preserves_prepared_boolean_and_nan_expressions(
    expression, resolve_functions,
):
    assert normalize_expression(expression, source="realtest",
                                resolve_functions=resolve_functions) == expression


def _import(tmp_path, source):
    path = tmp_path / "probe.rts"
    path.write_text(source)
    return import_rts(path)


@pytest.mark.parametrize("producer", ["MA(C,3)+0", "-MA(C,3)", "ABS(MA(C,3))", "MA(C,3)[0]"])
def test_wrapped_warmup_producer_keeps_alias_refusal(tmp_path, producer):
    _, notes = _import(tmp_path, f"Data:\n    Probe: {producer}\nStrategy: Main\n    EntrySetup: IF(Probe,1,0)\n")
    assert any(note.level == "error" and "bare warmup alias" in note.message for note in notes)


@pytest.mark.parametrize("producer", ["MA(C,3)>0", "IF(1,1,MA(C,3))", "IF(0,MA(C,3),1)", "IsNan(MA(C,3))"])
def test_warmup_boolean_predicates_and_unselected_branches_remain_supported(tmp_path, producer):
    _, notes = _import(tmp_path, f"Data:\n    Probe: {producer}\nStrategy: Main\n    EntrySetup: IF(Probe,1,0)\n")
    assert not [note for note in notes if note.level == "error"]


def test_direct_warmup_availability_predicate_remains_supported():
    assert normalize_expression("not IsNan(MA(C,3))", source="realtest")


@pytest.mark.parametrize("stat", ["WinAmt", "WinPct", "Exits", "Entries", "NetPct", "TWEQ"])
def test_scoped_previous_statistics_reach_supported_exit_fallback(stat):
    expression = normalize_expression(f"Extern(@Main,S.{stat}[1]) > 0", source="realtest")
    assert special_form_issues(expression, "exit_rule") == []


@pytest.mark.parametrize("core", ["off", "auto"])
def test_scoped_previous_exits_execute_like_same_strategy_previous_exits(core):
    import numpy as np
    import pandas as pd
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest

    dates = pd.bdate_range("2024-08-26", periods=5)
    frame = pd.DataFrame({column: 100. for column in "OHLCV"},
        index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))

    def run(expression):
        strategy = AdvancedStrategy(name="Main", side="long", entry_setup="true", qty_type="shares", quantity=1,
            exit_rule=normalize_expression(expression, source="realtest"))
        return run_backtest(strategy, frame, 10000., {"bar_core": core})

    scoped = run("Extern(@Main,S.Exits[1]) >= 0")
    own = run("S.Exits[1] >= 0")
    assert scoped["trades"]
    assert scoped["trades"] == own["trades"]
    np.testing.assert_array_equal(scoped["equity_curve"], own["equity_curve"])


@pytest.mark.parametrize("scope", ["Combined(S.TWEQ)", "Extern(@Combined,S.TWEQ)", "Extern(@Passive,S.TWEQ)"])
def test_combined_tweq_compounding_ignores_isolated_benchmarks(tmp_path, scope):
    config, notes = _import(tmp_path, "Strategy: Main\n    Compounded: True\n    EntrySetup: True\n"
        f"    Quantity: 1+{scope}\nBenchmark: Passive\n    Compounded: False\n    EntrySetup: True\n")
    # LANG45's saved mixed_benchmark control supports both factor and dollar TWEQ.
    assert not [note for note in notes if note.level == "error"], notes
    assert [strategy["realtest_compounded"] for strategy in config["strategies"]] == [True, False]


def test_digit_leading_symbol_literal_still_imports(tmp_path):
    cfg, notes = _import(tmp_path, "Data:\n    Members: Symbol = $AAA or Symbol = $1000PEPEUSDT\nStrategy: Main\n    EntrySetup: Members\n")
    assert not [note for note in notes if note.level == "error"]
    import numpy as np
    from photontest.engine.strategy_clock import ClockRows
    from photontest.expr_eval import RowContext, eval_row
    from photontest.expr_parser import parse_expression
    from photontest.tf_resolve import _bind_symbol_aliases

    symbols = ["AAA", "1000PEPEUSDT", "BBB"]
    arrays = {"C": np.ones((1, len(symbols)))}
    expression = parse_expression(cfg["library"]["Members"])
    _bind_symbol_aliases(arrays, symbols, {"Members": expression}, dtype=np.dtype("float64"))
    context = RowContext(data={name: value.row(0) if isinstance(value, ClockRows) else value[0]
                               for name, value in arrays.items()}, dtype=np.dtype("float64"))
    assert dict(zip(symbols, eval_row(expression, context))) == {"AAA": 1., "1000PEPEUSDT": 1., "BBB": 0.}


@pytest.mark.parametrize("expression", ["2 or 3", "IF(MA(C,3),1,0)", "MA(C,3) & true"])
@pytest.mark.parametrize("location", ["strategy", "library"])
@pytest.mark.parametrize("library_data_block", [False, True])
@pytest.mark.parametrize("core", ["off", "auto"])
def test_legacy_helper_preparation_preserves_photon_boolean_quantity(
    expression, location, library_data_block, core,
):
    import numpy as np
    import pandas as pd
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest

    frame = pd.DataFrame({column: 100. for column in "OHLCV"},
        index=pd.MultiIndex.from_product([pd.bdate_range("2024-08-26", periods=6), ["AAA"]],
                                        names=["date", "symbol"]))
    strategy = AdvancedStrategy(name="Main", side="long", entry_setup="BarNum >= 3",
        exit_rule="BarsHeld >= 1", qty_type="shares", quantity_expr=(
            expression if location == "strategy" else "PreparedSize"))
    library = {} if location == "strategy" else {"PreparedSize": expression}
    runs = [run_backtest(strategy, frame, 10000., {
        "bar_core": core, "full_rt_compatibility": full_rt,
        "use_library_data_block": library_data_block, "library": library,
    }) for full_rt in [False, True]]

    assert runs[0]["trades"]
    assert all(trade["shares"] == 1. for result in runs for trade in result["trades"])
    assert runs[0]["trades"] == runs[1]["trades"]
    np.testing.assert_array_equal(runs[0]["equity_curve"], runs[1]["equity_curve"])
