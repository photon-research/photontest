"""The shared finalizer consumes compact data without retaining an engine book."""

from dataclasses import fields, is_dataclass

import numpy as np
import pytest

import photontest.engine.results as results_module
import photontest.engine.run as run_module
from tests.engine_corpus import CORPUS, run_case


def _assert_plain_compact(value, panel_shape):
    if isinstance(value, np.ndarray):
        assert value.ndim <= 2
        assert value.shape != panel_shape
    elif is_dataclass(value):
        assert isinstance(value, results_module.ResultInputs)
        for field in fields(value):
            _assert_plain_compact(getattr(value, field.name), panel_shape)
    elif isinstance(value, dict):
        for item in value.values():
            _assert_plain_compact(item, panel_shape)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _assert_plain_compact(item, panel_shape)
    else:
        assert not type(value).__module__.startswith("photontest.")


@pytest.mark.parametrize("case", [CORPUS[0], CORPUS[2], CORPUS[3]], ids=lambda case: case.name)
def test_corpus_finalization_from_plain_inputs(case, monkeypatch):
    assert hasattr(results_module, "ResultInputs")
    captured = []
    original = run_module.build_results

    def capture(state, portfolio, **kwargs):
        inputs = results_module.result_inputs_from_engine(
            state, portfolio, point_value=kwargs.get("point_value")
        )
        direct = results_module.build_results_from_inputs(
            inputs,
            include_orders=kwargs.get("include_orders", False),
            include_allocator_debug=kwargs.get("include_allocator_debug", False),
        )
        expected = original(state, portfolio, **kwargs)
        assert repr(direct) == repr(expected)
        dates, symbols = portfolio.matrices["C"].shape
        _assert_plain_compact(inputs, (dates, symbols, len(portfolio.strategies)))
        captured.append(inputs)
        return expected

    monkeypatch.setattr(run_module, "build_results", capture)
    run_case(case)
    assert captured


def test_target_inputs_keep_only_final_marks_and_plain_records():
    from photontest.engine.driver import run_simulation
    from tests.test_target_mode_results import _portfolio

    assert hasattr(results_module, "ResultInputs")
    portfolio = _portfolio(target=True)
    state = run_simulation(portfolio, options={"liquidate_on_end": False})
    inputs = results_module.result_inputs_from_engine(state, portfolio)
    expected = results_module.build_results(state, portfolio)
    _assert_plain_compact(inputs, (3, 1, 1))
    # Finalization remains callable after the producer's dense inputs are gone.
    portfolio.matrices.clear()
    state.target_state = None
    actual = results_module.build_results_from_inputs(inputs)
    assert repr(actual) == repr(expected)
