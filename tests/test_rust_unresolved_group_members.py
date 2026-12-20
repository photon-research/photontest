"""allow_unresolved_group_members on the Rust core: a StatsGroup member name that matches no strategy is skipped with
compiler.py's compile warning, strictly as the Python engine runs it; without the option the Rust core refuses the
group and the Python engine raises its own error."""
from __future__ import annotations

import pytest

from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.engine_corpus import result_items
from tests.test_rust_core_e2a import _hourly, _strict, _trade_keys
from tests.test_rust_core_slice import OPTIONS, _frame

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

SKIPPED = ("stats_groups member 'Missing' in group 'Book' matches no strategy in this run "
           "(allow_unresolved_group_members=True)")


def _options(**extra):
    # Missing names no strategy (a strategy slice of a larger script); the group cap binds on A and B
    return {**OPTIONS, **extra, "stats_groups": {"Book": {"strategies": ["A", "Missing", "B"], "MaxPositions": 2}}}


@pytest.mark.parametrize("seed", [0, 1])
def test_unresolved_member_is_skipped_as_python_skips_it(seed):
    reference, candidate = _strict(_hourly, _options(allow_unresolved_group_members=True), seed=seed)
    details = candidate[0].get("build_warning_details", [])
    assert [(w["handler"], w["fallback_action"], w["message"]) for w in details
            if w["handler"] == "stats_group_membership"] == [
        ("stats_group_membership", "skip_unresolved_member", SKIPPED)]
    # the cap binds: without the group the book trades otherwise
    free = result_items(run_backtest(_hourly(), _frame(seed), 100_000., dict(OPTIONS)))
    assert _trade_keys(free) != _trade_keys(reference)


def test_unresolved_member_without_the_option_stays_refused():
    with pytest.raises(RustFallbackRefused, match="unresolved member 'Missing'"):
        run_backtest(_hourly(), _frame(0), 100_000., {**_options(), "core": "rust_only"})
    with pytest.raises(ValueError, match="stats_groups unresolved member 'Missing' in group 'Book'"):
        run_backtest(_hourly(), _frame(0), 100_000., {**_options(), "core": "rust"})
