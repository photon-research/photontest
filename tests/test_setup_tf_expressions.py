"""Strategy-clock formulas as setup tasks: identical at any worker count, one row pass for all
row-evaluated (Offset) formulas, and the first failing formula in order raises."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import weakref

from photontest.engine.setup_scheduler import SetupScheduler, use_scheduler
from photontest.expr_parser import parse_expression
from photontest.tf_resolve import evaluate_tf_expressions

SYMBOLS = ["A", "B", "C", "D", "E"]
FORMULAS = {
    "rising": "(C > C[1]) & (V > 0)",
    "ret3": "(C / C[3]) - 1",
    "close": "C > 0",
    "ma": "ma(C, 3)",
    "range": "(highest(H, 4) / C[4]) - 1",
    "rank": "PercentRank((C[1] - C) / C[1], 4)",
    "lagged_ma": "ma(C, 2)[2] - ma(C, 3)",
    "atr": "atr(3) / C",
    "seasoned": "(BarNum > 10) & (C > C[2])",
    "bars": "bar_num * 1",
}


def _frame(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    close = np.exp(np.cumsum(rng.normal(0, 0.02, (60, len(SYMBOLS))), axis=0)) * 20
    frame = pd.DataFrame({
        "O": close.ravel(), "H": (close * 1.01).ravel(), "L": (close * 0.99).ravel(), "C": close.ravel(),
        "V": rng.integers(0, 1000, close.size).astype(float),
    }, index=pd.MultiIndex.from_product([dates, SYMBOLS], names=["date", "symbol"]))
    late = frame.index.get_level_values("symbol") == "E"
    frame = frame[~(late & (frame.index.get_level_values("date") < dates[20]))]
    return frame[rng.random(len(frame)) > 0.05]


def _evaluate(frame, formulas, workers, **kwargs):
    with use_scheduler(SetupScheduler(workers)):
        return evaluate_tf_expressions(
            frame, {key: parse_expression(text) for key, text in formulas.items()}, SYMBOLS,
            dtype="float64", strict=True, **kwargs,
        )


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8))


@pytest.mark.parametrize("base_options", [None, {"use_available_bars": True, "adx_use_available_bars": None,
                                                 "adx_realtest_seed": False}])
@pytest.mark.parametrize("seed", [1, 2])
def test_formulas_are_identical_at_any_worker_count_and_one_by_one(seed, base_options) -> None:
    frame = _frame(seed)
    serial = _evaluate(frame, FORMULAS, 1, base_indicator_options=base_options)
    assert list(serial) == list(FORMULAS)
    for workers in (2, 4, 16):
        parallel = _evaluate(frame, FORMULAS, workers, base_indicator_options=base_options)
        assert list(parallel) == list(FORMULAS)
        assert all(_same(parallel[key], serial[key]) for key in FORMULAS)
    # One row pass for all Offset formulas equals evaluating each formula alone. (With the
    # base path's options an indicator's value can depend on the other indicators the call
    # requests, before this change too, so that comparison is made without them.)
    if base_options is None:
        for key, text in FORMULAS.items():
            alone = _evaluate(frame, {key: text}, 1)[key]
            assert _same(alone, serial[key]), key


@pytest.mark.parametrize("workers", [1, 4])
def test_the_first_failing_formula_in_order_raises(workers: int) -> None:
    frame = _frame(3)
    row_failure = {"ok": "C > 0", "row": "(Z1[1] + C)", "whole": "Z2 + C"}
    with pytest.raises(ValueError, match="'row' failed at bar"):
        _evaluate(frame, row_failure, workers)
    whole_first = {"ok": "C > 0", "whole": "Z2 + C", "row": "(Z1[1] + C)"}
    with pytest.raises(ValueError, match="'whole' failed at bar"):
        _evaluate(frame, whole_first, workers)
    later_row = {"row_ok": "(C / C[1])", "row_bad": "(Z1[1] + C)", "row_bad2": "(Z3[2] + C)"}
    with pytest.raises(ValueError, match="'row_bad' failed at bar"):
        _evaluate(frame, later_row, workers)


@pytest.mark.parametrize("workers", [1, 4])
def test_derived_row_formulas_retain_only_one_full_series_at_a_time(monkeypatch, workers):
    from photontest.engine import indicator_registry

    frame = _frame(4)
    formulas = {f"value{i}": f"MA(C + {i}, 3) + C[1]" for i in range(30)}
    original = indicator_registry.apply_post_process
    retained = []
    peak = 0
    calls = 0

    def observe(*args, **kwargs):
        nonlocal peak, calls
        result = original(*args, **kwargs)
        retained.append(weakref.ref(result))
        peak = max(peak, sum(ref() is not None for ref in retained))
        calls += 1
        return result

    monkeypatch.setattr(indicator_registry, "apply_post_process", observe)
    actual = _evaluate(frame, formulas, workers)
    assert calls == len(formulas)
    assert peak == 1
    assert all(ref() is None for ref in retained)
    for key, text in formulas.items():
        assert _same(actual[key], _evaluate(frame, {key: text}, 1)[key])


@pytest.mark.parametrize("workers", [1, 4])
def test_proven_output_storage_keeps_computation_and_extra_inputs_float64(workers):
    frame = _frame(7)
    formulas = dict(FORMULAS, flag_rank="PercentRank((C[1] - C) / C[1], 4) > 50",
                    integer="If(C > 0, 3, 0)")
    narrow_keys = {"rising", "close", "seasoned", "flag_rank", "integer"}
    baseline = _evaluate(frame, formulas, workers)
    narrow = _evaluate(frame, formulas, workers,
                       storage_dtypes={key: np.float32 for key in narrow_keys})
    for key, expected in baseline.items():
        assert narrow[key].dtype == (np.float32 if key in narrow_keys else np.float64)
        np.testing.assert_array_equal(narrow[key].astype(np.float64), expected)
    # Later formulas read narrowed producer grids through the existing input
    # normalization, so storage precision cannot propagate into arithmetic.
    numeric = {"value": "(flag + C) * 1.0000000001"}
    wide_read = _evaluate(frame, numeric, workers, extra_matrices={"flag": baseline["close"]})
    narrow_read = _evaluate(frame, numeric, workers, extra_matrices={"flag": narrow["close"]})
    assert _same(wide_read["value"], narrow_read["value"])
