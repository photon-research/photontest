import pytest

from photontest.engine.core.corpus import source_account_settings_case
from photontest.engine.core.harness import run_parity


@pytest.mark.parametrize('seed', range(4))
@pytest.mark.parametrize('family', ['daily', 'hourly', 'warmup', 'margin', 'zero_balance'])
def test_account_setting_paths_match_every_bar_and_rewind(seed, family):
    report = run_parity(lambda: source_account_settings_case(seed, family), rewind_splits=2)
    assert report.ok and report.loop_error is None, report


@pytest.mark.parametrize('family', ['daily', 'hourly', 'warmup', 'margin', 'zero_balance'])
def test_account_settings_orders_match_next_bar(family):
    from tests.test_orders_mode import self_check

    def build():
        strategies, frame, options, _ = source_account_settings_case(0, family)
        return strategies, frame, {**options, 'bar_core': 'auto', 'liquidate_on_end': False}

    checked = [self_check(build, 10000., cut) for cut in (7, 10, 13)]
    assert all(orders is not None for orders in checked)
