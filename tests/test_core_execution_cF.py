"""Source corrections remain bit-identical after each physical bar."""
import pytest

from photontest.engine.core.corpus import source_execution_case, missing_clock_case
from photontest.engine.core.harness import run_parity


@pytest.mark.parametrize("family", ["partial", "group", "nan", "nan_nested"])
@pytest.mark.parametrize("seed", range(4))
def test_source_execution_per_bar_and_rewind(seed, family):
    report = run_parity(lambda: source_execution_case(seed, family),
                        check_bars=True, rewind_splits=1)
    assert report.ok and report.loop_error is None, report
    assert report.bars > 0


@pytest.mark.parametrize("family", ["weekly_open", "weekly_target", "weekly_close", "weekly_levels", "weekly_target_open"])
@pytest.mark.parametrize("seed", range(4))
def test_missing_clock_per_bar_and_rewind(seed, family):
    report = run_parity(lambda: missing_clock_case(seed, family),
                        check_bars=True, rewind_splits=1)
    assert report.ok and report.loop_error is None, report
    assert report.bars > 0
