from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _base_matrices(*, d: int = 1, n: int = 1, px: float = 100.0) -> dict[str, np.ndarray]:
    o = np.full((d, n), px, dtype=np.float64)
    h = np.full((d, n), px, dtype=np.float64)
    l = np.full((d, n), px, dtype=np.float64)
    c = np.full((d, n), px, dtype=np.float64)
    iu = np.ones((d, n), dtype=bool)
    return {"O": o, "H": h, "L": l, "C": c, "is_in_universe": iu}


class _AlwaysEnterStrategy:
    name = "hooktest"
    side = "long"
    max_positions = 1
    qty_type = "shares"
    quantity = 1.0
    entry_setup = "true"
    setup_score = "0"
    exit_rule = None


class _DisableEntriesOnBar0Strategy(_AlwaysEnterStrategy):
    def on_bar(self, ctx) -> None:
        if int(ctx.bar) != 0:
            return
        ctx.state.hook_entry_enable[int(ctx.strategy_index), :] = False


def test_python_hook_can_disable_entries_on_bar0():
    mats = _base_matrices(d=1, n=1, px=100.0)
    opts = {"use_prev_bar_for_entries": False, "start_idx": 0}
    init_cap = 10_000.0

    p_hook = compile_portfolio([_DisableEntriesOnBar0Strategy()], mats, opts, init_cap)
    st_hook = run_simulation(p_hook, selector_mode="sequential")
    assert bool(np.any(st_hook.active)) is False
    assert float(st_hook.cash[0]) == float(init_cap)
    assert st_hook.trades[0] == []

    p_nohook = compile_portfolio([_AlwaysEnterStrategy()], mats, opts, init_cap)
    st_nohook = run_simulation(p_nohook, selector_mode="sequential")
    assert bool(np.any(st_nohook.active)) is True

