"""543 P1-b6 (PLAN rows 12, 27, 28): runtime StrategyScore, EntryScore and SetupScore.

Rust (rust_only) equals the Python loop on the reads both cores give one value per bar: the settled equity
statistics (S.TWEQ, S.NetPct[1], S.DDPct, also periods back; SetupScore through Extern(@scope, ...)) and, for
StrategyScore and EntryScore, NetExp on the bar's opening book. Both cores score a StrategyScore once per bar;
RealTest re-scores at each turn (realtest_guide.txt 20346-20349): row 12 step 2, NATIVE-PENDING, so reads that move
between turns (S.Positions, OrderSum, Cash) stay refused. Row 28: SetupSum in SetupScore is the running count of
today's setups in symbol order with the scored one (measured RES-6, REALTEST_MEASURED_RULES.md), Python loop only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from photontest.normalize import normalize_expression
from tests.test_rust_core_slice import OPTIONS, _frame, _strategy

CAPITAL = 100_000.0
# shared cash without negative free cash: the turn order and the entry order decide who gets the money
TIGHT = {**OPTIONS, "allow_negative_free_cash": False}


def _rt(expr):
    return normalize_expression(expr, source="realtest") if isinstance(expr, str) else expr


def _rows(result):
    return result if isinstance(result, list) else [result]


def _trades(result):
    return [(row.get("strategy_name") or row.get("name"), t["symbol"], str(t["entry_date"]), float(t["shares"]))
            for row in _rows(result) for t in row.get("trades", [])]


def _loop(strategies, options=TIGHT):
    return run_backtest(strategies, _frame(0), CAPITAL,
                        {**options, "core": "python", "bar_core": "off", "include_refused_entries": True})


def _parity(make, options=TIGHT):
    pytest.importorskip("photon_rust_core")
    loop = _loop(make(), options)
    rust = run_backtest(make(), _frame(0), CAPITAL, {**options, "core": "rust_only", "include_refused_entries": True})
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    report = compare_results(loop, rust, kind="case")
    assert report.passed, report.text()
    assert _trades(loop)
    return loop


# Row 12: three strategies compete for the cash; the runtime score orders their turns
STRATEGY_SCORES = {
    "tweq_ratio": ("S.TWEQ / S.TWEQ[5]",) * 3,
    "drawdown": ("-S.DDPct",) * 3,
    "netexp_flip": ("IIF(NetExp > 0.05, 1, 3)", 2.0, "IIF(NetExp > 0.05, 3, 1)"),
    "netpct": ("S.NetPct[1]", 0.0, "-S.NetPct[1]"),
    "b3_form": ("IIF(S.TWEQ[20] > 0, 100 * (S.TWEQ / S.TWEQ[20] - 1), 0)",) * 3,  # B3_PriorityDynamic.rts, k <= 60
}


def _three(entry_time, scores):
    kw = dict(entry_limit=None, qty_price=None, entry_time=entry_time, quantity=0.3)
    return [_strategy("A", "long", strategy_score=_rt(scores[0]), **kw),
            _strategy("B", "long", entry_setup="C > C[1] * 1.002 and V > 0", strategy_score=_rt(scores[1]), **kw),
            _strategy("C", "short", strategy_score=_rt(scores[2]), **kw)]


@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
@pytest.mark.parametrize("case", sorted(STRATEGY_SCORES))
def test_runtime_strategy_score_rust_equals_python(case, entry_time):
    loop = _parity(lambda: _three(entry_time, STRATEGY_SCORES[case]))
    assert _trades(loop) != _trades(_loop(_three(entry_time, (0.0, 0.0, 0.0))))  # the score orders the turns


# Row 27: EntryScore ranks a strategy's own entries when the cash takes fewer than its setups
ENTRY_SCORES = {
    "netexp": "IIF(NetExp > 0.2, C, -C)",
    "netpct": "IIF(S.NetPct[1] >= 0, C, -C)",
    "tweq": "IIF(S.TWEQ > S.TWEQ[3], C, -C)",
}


def _entry_scored(entry_time, score):
    kw = dict(entry_limit=None, qty_price=None, entry_time=entry_time, quantity=0.3, max_positions=6, max_per_turn=99)
    return [_strategy("A", "long", entry_setup="C > 0", setup_score="1", entry_score=_rt(score), **kw),
            _strategy("B", "short", **kw)]


@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
@pytest.mark.parametrize("case", sorted(ENTRY_SCORES))
def test_runtime_entry_score_rust_equals_python(case, entry_time):
    loop = _parity(lambda: _entry_scored(entry_time, ENTRY_SCORES[case]))
    assert _trades(loop) != _trades(_loop(_entry_scored(entry_time, "C")))


# Row 27: SetupScore reading a scope's statistics (its contract reads no bare runtime identifier)
SETUP_SCORES = {
    "extern_netpct": "IIF(Extern(@B, S.NetPct[1]) > 0, C[1] / C, C / C[1])",
    "combined_ddpct": "IIF(Extern(@Combined, S.DDPct) < -0.5, C[1] / C, C / C[1])",
}


def _setup_scored(entry_time, score):
    kw = dict(entry_limit=None, qty_price=None, entry_time=entry_time, max_positions=2)
    return [_strategy("A", "long", setup_score=_rt(score), **kw), _strategy("B", "short", **kw)]


@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
@pytest.mark.parametrize("case", sorted(SETUP_SCORES))
def test_runtime_setup_score_rust_equals_python(case, entry_time):
    loop = _parity(lambda: _setup_scored(entry_time, SETUP_SCORES[case]), OPTIONS)
    assert _trades(loop) != _trades(_loop(_setup_scored(entry_time, "C[1] / C"), OPTIONS))


@pytest.mark.parametrize("field, expr, label", [
    ("entry_score", "IIF(S.Positions > 1, C, -C)", "runtime EntryScore"),
    ("entry_score", "Cash / 1000 + C", "runtime EntryScore"),
    ("strategy_score", "S.Positions", "runtime StrategyScore"),
    ("strategy_score", "-OrderSum(1)", "runtime StrategyScore"),  # RealTest re-scores per turn (row 12 step 2)
    ("strategy_score", "ROC(C, 3) - S.DDPct", "runtime StrategyScore"),  # market data: [PY] reads its first signal
])
def test_scores_reading_state_that_moves_within_the_bar_stay_refused(field, expr, label):
    pytest.importorskip("photon_rust_core")
    strategies = [_strategy("A", "long", entry_limit=None, qty_price=None, **{field: _rt(expr)}),
                  _strategy("B", "short", entry_limit=None, qty_price=None)]
    with pytest.raises(RustFallbackRefused, match=label):
        run_backtest(strategies, _frame(0), CAPITAL, {**TIGHT, "core": "rust_only"})


def test_runtime_strategy_score_with_the_sequential_selector_stays_refused():
    pytest.importorskip("photon_rust_core")
    with pytest.raises(RustFallbackRefused, match="runtime StrategyScore"):
        run_backtest(_three("next_open", STRATEGY_SCORES["drawdown"]), _frame(0), CAPITAL,
                     {**{k: v for k, v in TIGHT.items() if k != "rt_selection_mode"}, "selector_mode": "sequential",
                      "core": "rust_only"})


# Row 28: SetupSum in SetupScore, measured RealTest rule (RES-6): the running count of today's setups in symbol order,
# the scored one included. Bar 2's setups are S1, S2, S4 and S5, so SetupSum(1) reads 1, 2, 3, 4 there.
def _gate_frame():
    dates = pd.bdate_range("2025-01-06", periods=8)
    rows = []
    for k, day in enumerate(dates):
        for i in range(6):
            px = 100.0 + k + i
            rows.append({"date": day, "symbol": f"S{i}", "O": px, "H": px + 1, "L": px - 1, "C": px, "V": 1e6,
                         "Gate": 1.0 if k == 2 and i in (1, 2, 4, 5) else 0.0})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = "1d"
    return frame


def _setupsum_run(setup_score, entry_setup="Gate > 0", core="python"):
    strategy = AdvancedStrategy(name="S", side="long", entry_setup=entry_setup, setup_score=setup_score,
                                exit_rule="bars_held >= 2", qty_type="shares", quantity=10.0, max_positions=1)
    options = {"timeframe": "1d", "selector_mode": "realtest", "allocator_mode": "realtest", "core": core}
    if core == "python":
        options["bar_core"] = "off"
    return run_backtest([strategy], _gate_frame(), CAPITAL, options)


@pytest.mark.parametrize("entry_setup", ["Gate > 0", "Gate > 0 and SetupSum(1) >= 0"])
@pytest.mark.parametrize("setup_score, symbol", [("IIF(SetupSum(1) == 2, 1, 0)", "S2"),
                                                 ("IIF(SetupSum(1) == 3, 1, 0)", "S4")])
def test_setupsum_in_setup_score_is_the_running_count_with_the_scored_setup(setup_score, symbol, entry_setup):
    trades = [t for row in _rows(_setupsum_run(setup_score, entry_setup)) for t in row.get("trades", [])]
    assert [(t["symbol"], t["entry_date"]) for t in trades][:1] == [(symbol, 3)]  # NextOpen after bar 2


def test_setupsum_in_setup_score_stays_refused_on_rust():
    pytest.importorskip("photon_rust_core")
    with pytest.raises(RustFallbackRefused, match="SetupScore"):
        _setupsum_run("IIF(SetupSum(1) == 2, 1, 0)", core="rust_only")


def test_setupsum_inside_extern_in_setup_score_is_refused():
    with pytest.raises(ValueError, match="SetupSum inside Extern/Combined"):
        _setupsum_run("Extern(@S, SetupSum(1))")


def test_python_scores_reading_an_extern_stay_refused():
    # [PY] runs Extern(@scope, ...) only in SetupScore (compiler.py _assert_supported_extern_contract)
    with pytest.raises(NotImplementedError, match="per-turn"):
        _loop(_three("next_open", ("Extern(@B, S.NetPct[1])", 0.0, 0.0)))
