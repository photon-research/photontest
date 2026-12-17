import inspect

from photontest.engine import run_backtest as run_backtest_photon
from photontest.engine_advanced_fast import run_backtest_advanced_fast

from tests.engine_fixtures import make_ohlcv


def test_engine_router_is_conditional():
    src = inspect.getsource(run_backtest_advanced_fast)
    assert "engine" in src
    assert "photon" in src.lower()
    assert "from photontest.engine import run_backtest" in src


def test_photon_routing_returns_stub_result():
    df = make_ohlcv(n_bars=5, symbols=("AAA",), seed=1)
    from photontest.advanced_strategy import AdvancedStrategy
    strat = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    out = run_backtest_advanced_fast(strat, df, 123.0, {"engine": "photon"})
    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "s0"
    assert out["name"] == "s0"
    assert isinstance(out["symbols"], list) and out["symbols"]
    assert isinstance(out["final_equity"], float)
    assert len(out["equity_curve"]) == 5


def test_photon_direct_entrypoint_returns_stub_result():
    df = make_ohlcv(n_bars=3, symbols=("AAA", "BBB"), seed=2)
    from photontest.advanced_strategy import AdvancedStrategy
    strat = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="C > 0",
        exit_rule="0",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )
    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "s0"
    assert out["name"] == "s0"
    assert isinstance(out["symbols"], list) and out["symbols"]
    assert isinstance(out["final_equity"], float)
    assert len(out["equity_curve"]) == 3

