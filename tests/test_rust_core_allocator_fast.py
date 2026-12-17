"""Fast is an alias for sequential allocation, with the same trades and cash limits."""

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused
from photontest.reference import canonical_trades

pytest.importorskip("photon_rust_core")


@pytest.fixture
def panel():
    dates = pd.bdate_range("2024-01-02", periods=5)
    index = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "symbol"])
    close = [price for price in (9., 10., 10., 11., 12.) for _ in range(3)]
    return pd.DataFrame(dict(O=close, H=close, L=close, C=close, V=[1000., 3000., 2000.] * 5), index=index)


def _strategy(name, *, max_positions=3, setup_score="V"):
    return AdvancedStrategy(name=name, side="long", entry_setup="C == 10 and C[1] == 9",
                            entry_time="next_open", exit_rule="False", setup_score=setup_score,
                            qty_type="shares", quantity=10., max_positions=max_positions)


@pytest.mark.parametrize("core, allocator", [
    pytest.param("rust_only", {"allocator_mode": "fast"}, id="rust-fast"),
    pytest.param("rust_only", {}, id="rust-default"),
    pytest.param("python", {"allocator_mode": "fast"}, id="python-fast"),
    pytest.param("python", {}, id="python-default"),
])
@pytest.mark.parametrize("specs, capital, expected", [
    pytest.param([{}], 150., {("First", "B"): 10., ("First", "C"): 5.}, id="cash-clips-next-ranked-order"),
    pytest.param([{"setup_score": "1", "max_positions": 1}], 1000., {("First", "A"): 10.}, id="ties-use-symbol-order"),
    pytest.param([{"max_positions": 2}], 1000., {("First", "B"): 10., ("First", "C"): 10.}, id="max-positions"),
    pytest.param([{"max_positions": 1}, {"max_positions": 1}], 150.,
                 {("First", "B"): 10., ("Second", "C"): 5.}, id="strategies-share-slots-and-cash"),
])
def test_fast_allocator_trades(panel, core, allocator, specs, capital, expected):
    strategies = [_strategy(name, **fields) for name, fields in zip(("First", "Second"), specs)]
    results = run_backtest(strategies, panel, capital, dict(
        core=core, liquidate_on_end=True, allow_negative_free_cash=False, shared_cash=True, **allocator,
    ))
    rows = results if isinstance(results, list) else [results]
    assert {row.get("core_path", "python") for row in rows} == {"rust" if core == "rust_only" else "python"}
    trades = canonical_trades(rows)
    assert len(trades) == len(expected)
    assert {(name, symbol): qty for name, symbol, _, _, _, qty, *_ in trades} == pytest.approx(expected)
    assert {(side, entry[:10], exit_[:10]) for _, _, side, entry, exit_, *_ in trades} == {
        ("long", "2024-01-04", "2024-01-08"),
    }


def test_fast_preserves_refusal_for_an_explicit_unsupported_selector(panel):
    with pytest.raises(RustFallbackRefused, match="option selector_mode='global'"):
        run_backtest(_strategy("First"), panel, 1000.,
                     {"core": "rust_only", "allocator_mode": "fast", "selector_mode": "global"})
