"""Refused-entry reports change only what is reported about refusals: the RealTest allocator prices and sizes a
candidate a count cap refuses either way, so a commission formula's fallback warnings (computed for a MinFreeCash
floor check) are the same with the reports on and off. (tests/test_rust_core_p5e_rules.py checks the same for a
sizing error.)"""
from __future__ import annotations

import warnings

import pytest

from photontest.engine.run import run_backtest
from tests.test_rust_core_slice import OPTIONS, _frame, _strategy

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)


def _commission_warnings(*, report_refusals: bool, floor: float | None) -> list[tuple]:
    # a commission that is not finite on a down bar falls back to the scalar commission with a warning
    fee = "IF(C > C[1], 0.003 * FillValue, Sqrt(-1))"
    strategies = [_strategy(name, "long", entry_setup="C > 0", entry_limit=None, entry_time="next_open",
                            max_per_turn=3, quantity=0.05, commission=fee) for name in ("A", "B")]
    group = {"strategies": "ALL", "max_positions": 1, **({} if floor is None else {"min_free_cash": floor})}
    options = {**OPTIONS, "stats_groups": {"Book": group}, "core": "rust_only",
               "include_refused_entries": report_refusals}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest(strategies, _frame(0), 100_000, options)
    row = result[0] if isinstance(result, list) else result
    assert row["core_path"] == "rust"
    return sorted((event.get("strategy"), event.get("symbol"), event.get("bar")) for event in row["warning_events"]
                  if event.get("handler") == "commission_formula_eval")


@pytest.mark.parametrize("floor", [None, 0.0], ids=["count-cap", "count-cap-and-floor"])
def test_refusal_reports_do_not_change_commission_warnings(floor):
    reported = _commission_warnings(report_refusals=True, floor=floor)
    assert reported
    assert _commission_warnings(report_refusals=False, floor=floor) == reported
