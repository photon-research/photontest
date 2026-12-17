"""Backtests allocate large arrays without NumPy's huge-page advice, then restore it."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import memory_advice
from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run as engine_run
from photontest.memory_advice import ordinary_page_advice

setter = memory_advice._set_madvise_hugepage
pytestmark = pytest.mark.skipif(setter is None, reason="NumPy lacks the advice switch")


def _advice() -> bool:
    current = bool(setter(True))
    setter(current)
    return current


@pytest.fixture(autouse=True)
def _restore_advice(monkeypatch):
    monkeypatch.delenv("NUMPY_MADVISE_HUGEPAGE", raising=False)
    original = _advice()
    yield
    setter(original)


@pytest.mark.parametrize("prior", [True, False])
def test_advice_is_off_inside_and_restored_after(prior: bool) -> None:
    setter(prior)
    with ordinary_page_advice():
        assert _advice() is False
    assert _advice() is prior


def test_nested_and_failing_runs_restore_only_at_the_outer_exit() -> None:
    setter(True)
    with pytest.raises(RuntimeError):
        with ordinary_page_advice():
            with ordinary_page_advice():
                assert _advice() is False
            assert _advice() is False
            raise RuntimeError("run failed")
    assert _advice() is True


def test_explicit_numpy_environment_choice_is_respected(monkeypatch) -> None:
    monkeypatch.setenv("NUMPY_MADVISE_HUGEPAGE", "1")
    setter(True)
    with ordinary_page_advice():
        assert _advice() is True


def test_engine_run_allocates_without_advice(monkeypatch) -> None:
    observed: list[bool] = []
    original = engine_run.compile_portfolio

    def compile_probe(*args, **kwargs):
        observed.append(_advice())
        return original(*args, **kwargs)

    monkeypatch.setattr(engine_run, "compile_portfolio", compile_probe)
    rows = [
        (pd.Timestamp("2024-01-01") + pd.Timedelta(days=i), "AAA",
         100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 1_000.0)
        for i in range(20)
    ]
    frame = (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"]).sort_index()
    )
    strategy = AdvancedStrategy(
        name="s", side="long", entry_setup="C > 0", exit_rule="bars_held >= 2",
        max_positions=1, qty_type="percent", quantity=0.5,
    )
    setter(True)
    engine_run.run_backtest([strategy], frame, initial_capital=100_000.0)
    assert observed == [False]
    assert _advice() is True
