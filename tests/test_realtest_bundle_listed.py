"""L4.5 (2026-11-17): allocator_mode='realtest' switches a bundle of behaviours; each run lists it.

The old spellings (realtest_like, realtest_like_v2, realtest_like_experimental) are an error that names 'realtest'.
The listed bundle equals running with the same settings spelled out, on the Python loop, the compiled core and Rust.
"""
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.test_decision_close_caps import _frame


def _strategies():
    # No EntryTime: the bundle gives the RealTest default (next_open market entry).
    return [AdvancedStrategy(name="Buy", side="long", qty_type="percent", quantity=0.1, max_positions=1,
                             symbols=["BBB"], entry_setup="sig", exit_rule="0")]


def _trades(result):
    rows = result if isinstance(result, list) else [result]
    return [(t.get("symbol"), str(t.get("entry_date")), t.get("entry_price"), t.get("quantity"))
            for r in rows for t in r.get("trades") or []]


@pytest.mark.parametrize("core", [{"bar_core": "off"}, {"bar_core": "auto"}, {"core": "rust"}])
def test_run_lists_the_realtest_bundle(core):
    if core.get("core") == "rust":
        pytest.importorskip("photon_rust_core")
    result = run_backtest(_strategies(), _frame(), 100000.0,
                          {"allocator_mode": "realtest", "liquidate_on_end": True, **core})
    port = result[-1] if isinstance(result, list) else result
    if core.get("core") == "rust":
        assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    assert port["realtest_bundle"] == {
        "switched_by": "allocator_mode=realtest",
        "allow_multi_strategy_same_symbol": True,
        "entry_time_default": "next_open market, intraday limit/stop",
        "entry_order_price_requires_full_lookback": False,
        "selector_mode": "realtest",
    }
    # the same behaviours spelled out (no bundle) give the same trades
    spelled = [AdvancedStrategy(name="Buy", side="long", qty_type="percent", quantity=0.1, max_positions=1,
                                symbols=["BBB"], entry_setup="sig", exit_rule="0", entry_time="next_open")]
    reference = run_backtest(spelled, _frame(), 100000.0,
                             {"selector_mode": "realtest", "allow_multi_strategy_same_symbol": True,
                              "liquidate_on_end": True, **core})
    ref_port = reference[-1] if isinstance(reference, list) else reference
    assert "realtest_bundle" not in ref_port
    assert _trades(result) == _trades(reference) and _trades(result)


def test_old_spelling_refuses_the_run():
    with pytest.raises(ValueError, match="use 'allocator_mode=realtest'"):
        run_backtest(_strategies(), _frame(), 100000.0, {"allocator_mode": "realtest_like_v2"})
