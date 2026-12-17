"""Learn forecasts and script Column outputs are known at the bar's close only (engine.compiler.reads_unopened_bar).

A forecast on bar t is fitted and read from features that may read C[t], and a Column output on bar t may read that
bar's close. So a formula that runs at the bar's open or inside it cannot read them: a same-bar-open entry
(``use_prev_bar_for_entries=False`` without an entry time) and an open or intrabar ``Slippage`` are refused as for
``C`` itself, on both cores; with ``[1]`` they run. Runs without Learn or Column keep the old check.
"""
from __future__ import annotations

import importlib.util
import warnings

import pytest

import photontest as pt
from photontest.columns import TRUSTED_COLUMN_MODULES_ENV
from photontest.engine.compiler import reads_unopened_bar
from photontest.engine.run import run_backtest
from tests import learn_fixtures

needs_rust = pytest.mark.skipif(importlib.util.find_spec("photon_rust_core") is None, reason="needs the Rust core")
CORES = ("python", pytest.param("rust_only", marks=needs_rust))
LEARN = {"learn": [pt.Learn("FwdRet(1, Close)", ["C / O - 1"], alias="Pred", model="ridge", retrain=20, window=100)]}
COLUMN = {"feature_providers": [pt.Column("tests.columns_fixtures:up_day", alias="Up")]}


@pytest.fixture(autouse=True)
def _trusted(monkeypatch):
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "tests.columns_fixtures")


@pytest.fixture(scope="module")
def frame():
    return learn_fixtures.planted_edge(seed=3, days=300, symbols=8).frame()


def _run(frame, core, options, **fields):
    strategy = pt.AdvancedStrategy(**{"name": "Q", "side": "long", "entry_setup": "C > 0", "exit_rule": "BarsHeld >= 1",
                                      "qty_type": "shares", "quantity": 1, "max_positions": 1, **fields})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest([strategy], frame, 100_000.0, {"liquidate_on_end": True, "core": core, **options})
    return result if isinstance(result, list) else [result]


def _refusal(frame, core, options, **fields):
    with pytest.raises(Exception) as info:
        _run(frame, core, options, **fields)
    return type(info.value), str(info.value)


SAME_BAR = {"use_prev_bar_for_entries": False}
SAME_BAR_FIELDS = {"entry_time": None, "exit_time": "next_open"}


@pytest.mark.parametrize("core", CORES)
def test_same_bar_open_entry_reading_a_learn_is_refused_as_for_close(frame, core):
    expected = _refusal(frame, core, SAME_BAR, entry_setup="C / O - 1 > 0", **SAME_BAR_FIELDS)
    assert _refusal(frame, core, {**SAME_BAR, **LEARN}, entry_setup="Pred > 0", **SAME_BAR_FIELDS) == expected
    if core == "python":
        assert issubclass(expected[0], ValueError) and "entry_setup read that bar's high" in expected[1]
        assert "(look-ahead)" in expected[1]


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("options, slippage", [(LEARN, "0.01 * abs(Pred)"), (COLUMN, "0.01 * Up")],
                         ids=["learn", "column"])
def test_slippage_reading_a_learn_or_a_column_is_refused_as_for_close(frame, core, options, slippage):
    expected = _refusal(frame, core, {}, slippage="0.01 * abs(C / O - 1)")
    assert _refusal(frame, core, options, slippage=slippage) == expected
    if core == "python":
        assert "the Slippage formula is read on the fill bar" in expected[1] and "(look-ahead)" in expected[1]


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("options, fields", [
    ({**SAME_BAR, **LEARN}, {"entry_setup": "Pred[1] > 0", **SAME_BAR_FIELDS}),
    (LEARN, {"slippage": "0.01 * abs(Pred[1])"}),
    (COLUMN, {"slippage": "0.01 * Up[1]"}),
], ids=["same-bar-learn", "slippage-learn", "slippage-column"])
def test_the_same_reads_one_bar_back_run(frame, core, options, fields):
    rows = _run(frame, core, options, **fields)
    assert sum(len(row["trades"]) for row in rows) > 0
    if core == "rust_only":
        assert all(row.get("core_path") == "rust" for row in rows)


def test_the_check_marks_learn_and_column_aliases_close_only_and_nothing_else():
    learn = {"learn": [{"alias": "Pred", "target": "FwdRet(1)", "features": ["C / O - 1"]}]}
    column = {"feature_providers": [pt.Column("tests.columns_fixtures:up_day", alias="Up")]}
    # Without Learn or Column the names are ordinary inputs, known at the open, as before.
    for expr in ("Pred > 0", "Up > 0", "O > O[1]"):
        assert not reads_unopened_bar(expr, {})
    assert reads_unopened_bar("pred > 0", learn) and reads_unopened_bar("Up * 2", column)
    assert not reads_unopened_bar("Pred[1] > 0", learn) and not reads_unopened_bar("Up[2]", column)
    assert not reads_unopened_bar("O > O[1]", {**learn, **column})
    # Through a Library item, and on the StoreValue-only route of OpenSlip, LimitSlip and StopSlip.
    assert reads_unopened_bar("Edge > 0", {**learn, "library": {"Edge": "Pred * 2"}})
    assert reads_unopened_bar("0.01 * Pred", learn, bound_only=True)
    assert not reads_unopened_bar("0.01 * Pred", {}, bound_only=True)


def test_open_slip_reading_a_learn_is_refused_and_one_bar_back_runs(frame):
    _, message = _refusal(frame, "python", LEARN, open_slip="0.01 * abs(Pred)")
    assert "open_slip is read on the fill bar and reads StoreValue, a Learn forecast or a script column" in message
    assert sum(len(row["trades"]) for row in _run(frame, "python", LEARN, open_slip="0.01 * abs(Pred[1])")) > 0
