"""E2c: ordinary Reduce on the Rust core, strictly against Python (ENGINE_PARITY_PLAN.md E2c;
[PY] allocator._compute_reduce_shares, kernel._reduce_shares): the smallest headroom over the account caps, the
quantity step, QtyMin, the dollar floor after the step rounding and the one-sided net band."""
from __future__ import annotations

import pytest

from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.engine_corpus import result_items
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)
from tests.test_rust_core_e2b import WEIGHT, _strict, _trade_keys
from tests.test_rust_core_slice import _frame, _strategy

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)


def _builds(reduce):
    common = dict(entry_setup="C > 0", qty_round=None, reduce=reduce)
    return {
        "limit": lambda: [_strategy("A", "long", max_per_turn=2, quantity=0.08, **common),
                          _strategy("B", "long", max_per_turn=2, quantity=0.06, **common),
                          _strategy("C", "short", max_per_turn=2, quantity=0.07, **common)],
        "market": lambda: [_strategy(name, side, entry_limit=None, entry_time="next_open", max_per_turn=3, quantity=q,
                                     **common)
                           for name, side, q in (("A", "long", 0.08), ("B", "long", 0.05), ("C", "short", 0.07))],
        "close": lambda: [_strategy("A", "long", entry_limit=None, entry_time="next_open", max_per_turn=2,
                                    quantity=0.08, **common),
                          _strategy("B", "long", entry_limit=None, entry_time="this_close", max_per_turn=2,
                                    quantity=0.06, **common),
                          _strategy("C", "short", max_per_turn=2, quantity=0.07, **common)],
    }


CAPS = [
    {"max_invested": 30_000.0},
    {"max_long_invested": 16_000.0, "max_short_invested": 9_000.0},
    {"max_gross_exposure": 0.3, "max_long_net_exposure": 0.2, "max_short_net_exposure": 0.1},
    {"max_net_exposure": 0.1},
    {"min_net_exposure": 0.15},  # never reduces a short: the recheck refuses it
    {"max_symbol_exposure": 0.05},
    {"max_invested": 32_000.0, "qty_round_step": 10.0, "qty_min": 20.0},
    {"max_invested": 40_000.0, "max_symbol_exposure": 0.06, "min_net_exposure": -0.05,
     "stats_groups": {"Book": {"strategies": "ALL", "max_positions": 5}}},  # a count-only group stays on Rust
]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("build", ["limit", "market", "close"])
@pytest.mark.parametrize("reduce", [True, 2_500.0])
@pytest.mark.parametrize("caps", range(len(CAPS)))
def test_reduce_matches_python(caps, reduce, build, seed):
    options = {**WEIGHT, **CAPS[caps]}
    frame_kw = dict(seed=seed, gaps=0.03 if seed == 2 else 0.0)
    _strict(_builds(reduce)[build], options, **frame_kw)
    # Reduce changes the run (the reduced sizes are reached), except for MinNetExp alone, which never reduces
    frame = _frame(seed, gaps=frame_kw["gaps"])
    plain = result_items(run_backtest(_builds(False)[build](), frame, 100_000., dict(options)))
    reduced = result_items(run_backtest(_builds(reduce)[build](), frame, 100_000., dict(options)))
    assert (_trade_keys(plain) == _trade_keys(reduced)) == (CAPS[caps] == {"min_net_exposure": 0.15})


@pytest.mark.parametrize("options,fields,reason", [
    ({"stats_groups": {"Book": {"strategies": "ALL", "min_free_cash": 60_000.0}}}, {}, "Reduce with a MinFreeCash floor"),
    ({"stats_groups": {"Book": {"strategies": "ALL", "max_gross_exposure": "0.1 + 0.2"}}}, {},
     "Reduce with StatsGroup exposure or invested caps"),
    ({"stats_groups": {"Book": {"strategies": "ALL", "max_invested": 30_000.0}}}, {},
     "Reduce with StatsGroup exposure or invested caps"),
])
def test_other_reduce_forms_keep_named_refusals(options, fields, reason):
    build = [_strategy("A", "long", entry_setup="C > 0", reduce=True, **{"qty_round": None, **fields}),
             _strategy("B", "short", entry_setup="C > 0", qty_round=None)]
    with pytest.raises(RustFallbackRefused, match=reason):
        run_backtest(build, _frame(0), 100_000., {**WEIGHT, "max_invested": 20_000.0, **options, "core": "rust_only"})
