import numpy as np
import numpy.testing as npt

from photontest.engine.compiler import build_matrix_index, compile_expression
from photontest.engine.driver import _build_matrix_stack
from photontest.engine.driver_runtime import build_runtime_symbol_views
from photontest.engine.exits import eval_flatexpr_batch_symbols, eval_flatexpr_scalar
from photontest.engine.strategy_clock import ClockRows
from photontest.expr_eval import BarContext, eval_scalar
from photontest.expr_parser import parse_expression


def _eval(flat, values, row_maps, *, bar, symbol, formula_bar=-1):
    return eval_flatexpr_scalar(
        flat.node_ops,
        flat.node_values,
        flat.node_children,
        flat.node_matrix_ids,
        bar,
        symbol,
        0,
        np.nan,
        values,
        0.0,
        0.0,
        0.0,
        0.0,
        0,
        0,
        1000.0,
        1000.0,
        0.0,
        formula_bar=formula_bar,
        row_maps=row_maps,
    )


def test_compact_and_dense_runtime_reads_preserve_sorted_ids_and_source_offsets():
    compact = ClockRows(
        np.array([[np.nan, np.nan], [10.0, 100.0],
                  [20.0, 200.0], [30.0, 300.0]]),
        np.array([0, 1, 1, 2, 2, 3], dtype=np.int32),
    )
    matrices = {
        "Z": compact,
        "A": np.arange(12.0).reshape(6, 2),
    }
    index = build_matrix_index(matrices)
    flat = compile_expression(
        "Z + Z[2] + A + BarsHeld",
        runtime_vars={"barsheld"},
        matrices=matrices,
    ).ast
    assert flat is not None

    names, values, row_maps = _build_matrix_stack(matrices)
    assert names == ["A", "Z"]
    assert index["A"] == 0 and index["Z"] == 1
    assert len(row_maps[0]) == 0
    npt.assert_array_equal(row_maps[1], compact.bar_to_row)
    assert values[1].shape == compact.values.shape
    assert np.shares_memory(values[1], compact.values)
    assert not values[1].flags.writeable

    dense = dict(matrices, Z=compact.dense())
    _, dense_values, dense_maps = _build_matrix_stack(dense)
    for formula_bar in (-1, 3):
        for bar in range(6):
            for symbol in range(2):
                npt.assert_equal(
                    _eval(flat, values, row_maps, bar=bar, symbol=symbol, formula_bar=formula_bar),
                    _eval(flat, dense_values, dense_maps, bar=bar, symbol=symbol, formula_bar=formula_bar),
                )

    npt.assert_equal(_eval(flat, values, row_maps, bar=0, symbol=0), np.nan)
    npt.assert_equal(_eval(flat, values, row_maps, bar=2, symbol=0), np.nan)
    assert _eval(flat, values, row_maps, bar=3, symbol=0) == 36.0
    assert _eval(flat, values, row_maps, bar=5, symbol=1, formula_bar=3) == 307.0


def test_batch_compact_runtime_reads_and_unused_ids():
    matrices = {
        "B": ClockRows(
            np.array([[np.nan, np.nan], [7.0, 8.0], [9.0, 10.0]]),
            np.array([0, 1, 2]),
        ),
        "A": np.ones((3, 2)),
        "C": np.full((3, 2), 5.0),
    }
    index = build_matrix_index(matrices)
    flat = compile_expression(
        "B + BarsHeld", runtime_vars={"barsheld"}, matrices=matrices
    ).ast
    assert flat is not None
    names, values, row_maps = _build_matrix_stack(matrices, {index["B"]})
    assert names == ["A", "B", "C"]
    assert values[index["A"]].shape == (0, 0)
    assert values[index["C"]].shape == (0, 0)
    assert len(row_maps[index["A"]]) == len(row_maps[index["C"]]) == 0

    def batch(bar):
        return eval_flatexpr_batch_symbols(
            flat.node_ops, flat.node_values, flat.node_children, flat.node_matrix_ids,
            bar, 2, 4, np.nan, values,
            0.0, 0.0, 0.0, 0.0, 0, 0, 1000.0, 1000.0, 0.0,
            row_maps=row_maps,
        )

    npt.assert_array_equal(batch(0), [np.nan, np.nan])
    npt.assert_array_equal(batch(1), [11.0, 12.0])
    npt.assert_array_equal(batch(2), [13.0, 14.0])


def test_scalar_fallback_context_reads_compact_current_and_offset_values():
    compact = ClockRows(
        np.array([[10.0, 100.0], [20.0, 200.0]]),
        np.array([0, 0, 1, 1], dtype=np.int32),
    )
    matrices = {"C": np.ones((4, 2)), "Daily": compact}
    arrays, scalars = build_runtime_symbol_views(
        matrices=matrices, symbol_index=1, n_bars=4, bar_index=2,
    )
    assert scalars["Daily"] == 200.0
    assert arrays["Daily"].values.base is compact.values
    context = BarContext(data=scalars, data_arrays=arrays, bar=2)
    assert eval_scalar(parse_expression("Daily + Daily[1]"), context) == 300.0
    dense_arrays = {"C": matrices["C"][:, 1], "Daily": compact.dense()[:, 1]}
    dense_context = BarContext(
        data={"C": 1.0, "Daily": 200.0}, data_arrays=dense_arrays, bar=2,
    )
    npt.assert_equal(
        eval_scalar(parse_expression("EMA(Daily, 2)"), context),
        eval_scalar(parse_expression("EMA(Daily, 2)"), dense_context),
    )
