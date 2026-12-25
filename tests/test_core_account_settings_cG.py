import pytest

from tests.engine_cases import source_account_settings_case


@pytest.mark.parametrize('family', ['daily', 'hourly', 'warmup', 'margin', 'zero_balance'])
def test_account_settings_orders_match_next_bar(family):
    from tests.test_orders_mode import self_check

    def build():
        strategies, frame, options, _ = source_account_settings_case(0, family)
        return strategies, frame, {**options, 'bar_core': 'auto', 'liquidate_on_end': False}

    checked = [self_check(build, 10000., cut) for cut in (7, 10, 13)]
    assert all(orders is not None for orders in checked)
