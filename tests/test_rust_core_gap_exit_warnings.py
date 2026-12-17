"""A runtime ExitRule on a symbol's missing bar: the warning follows Python's clock path.

[PY] On the scheduled clock path (a Daily strategy in the book) expression_preparation ANDs a strategy's
exit_rule with __strategy_clock_decision_<size> (the symbol has a valid bar), which is 0 on a missing bar:
no exit_rule_eval warning there. Without a scheduled clock the rule is evaluated on the missing bar and its NaN
warns. Rust warned on both paths before (silent only in trades, the warnings differed).
"""
from __future__ import annotations

import pytest

from tests.test_rust_core_e2a import OPTIONS, _daily, _strict


def _test_clock_only():
    return _daily()[:1]


def _test_clock_beside_daily():
    return [_daily()[0], _daily()[2]]


def _exit_warnings(rows):
    return [w for row in rows for w in row.get("engine_warnings", []) if "exit_rule_eval" in w]


@pytest.mark.parametrize("seed", [2, 3, 5])
@pytest.mark.parametrize("build", [_daily, _test_clock_beside_daily], ids=["book", "test_clock_beside_daily"])
def test_scheduled_gap_rule_does_not_warn(build, seed):
    reference, _ = _strict(build, dict(OPTIONS), seed=seed, gaps=0.03)
    assert not _exit_warnings(reference)


@pytest.mark.parametrize("seed", [2, 3])
def test_unscheduled_gap_rule_warns_on_both_cores(seed):
    reference, _ = _strict(_test_clock_only, dict(OPTIONS), seed=seed, gaps=0.03)
    assert _exit_warnings(reference)
