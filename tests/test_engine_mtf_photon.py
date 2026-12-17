from __future__ import annotations

import numpy as np

from tests.engine_fixtures import make_cache


def test_weekly_tf_call_is_rewritten_and_matrix_injected():
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.engine.mtf import resolve_mtf

    cache = make_cache(n_bars=90, symbols=("AAA", "BBB", "CCC"), seed=7)
    strat = AdvancedStrategy(
        name="s0",
        side="long",
        entry_setup="Weekly(MA(C,5),1) > 0",
        exit_rule="",
        setup_score="0",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    rewritten, _, injected, var_map = resolve_mtf([strat], {}, cache, base_tf="1d")
    assert rewritten[0].entry_setup != strat.entry_setup
    assert any(k.startswith("__tf_") for k in injected)
    assert len(var_map) > 0
    m = next(iter(injected.values()))
    assert m.shape == cache.C.shape
    assert np.isfinite(m).any()

