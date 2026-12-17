"""The ordinary-stock specialization must not link inactive economic evaluators."""
import pytest
from numba import typeof
from photontest.engine.core import bridge
from tests.test_core_handoff import _run
from tests.test_owner_fee_runtime_equity import _build


@pytest.mark.xfail(strict=True, reason='B4: inactive helpers remain linked; safe specialization change unresolved')
def test_stock_core_omits_inactive_economic_helpers(monkeypatch):
    real = bridge.run_bars
    libraries = []

    def capture(*args):
        status = real(*args)
        libraries.append(real.overloads[tuple(typeof(arg) for arg in args)].library)
        return status

    def build():
        strategies, frame, options, capital = _build(0., '1')
        strategies[0].owner_fees_in_out = None
        return strategies, frame, options, capital

    monkeypatch.setattr(bridge, 'run_bars', capture)
    _, info = _run(build, 'auto')
    assert info['path'] == 'core'
    assert libraries
    helpers = ('_futures_margin', '_futures_cash', '_authored_roll_cost')
    linked = {helper for library in libraries
              for function in library._get_module_for_linking().functions
              for helper in helpers if helper in function.name and not function.is_declaration}
    assert not linked, f'inactive stock core links {sorted(linked)}'
