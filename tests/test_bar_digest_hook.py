"""The per-bar digest hook sees every simulated bar exactly once."""
from __future__ import annotations

import numpy as np

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.state_digest import StateDigester


def _portfolio(rows: int = 60):
    rng = np.random.default_rng(11)
    close = 100.0 + np.cumsum(rng.normal(size=(rows, 4)), axis=0)
    matrices = {
        "O": close + rng.normal(scale=0.1, size=close.shape),
        "H": close + 1.0,
        "L": close - 1.0,
        "C": close,
        "V": np.full_like(close, 1e6),
        "signal": rng.random((rows, 4)) > 0.7,
        "score": close / 10.0,
        "leave": rng.random((rows, 4)) > 0.8,
    }
    strategy = AdvancedStrategy(
        name="A",
        side="long",
        entry_setup="signal",
        setup_score="score",
        exit_rule="leave",
        max_positions=2,
        qty_type="shares",
        quantity=1.0,
    )
    return compile_portfolio([strategy], matrices, options={}, initial_capital=1e4)


def test_digest_hook_runs_once_per_bar_and_is_deterministic() -> None:
    runs = []
    for _ in range(2):
        digester = StateDigester()
        state = run_simulation(_portfolio(), options={"_bar_digest_sink": digester})
        runs.append(digester.rows)
        assert sum(len(trades) for trades in state.trades) > 0
    first, second = runs
    assert [bar for bar, _ in first] == list(range(60))
    assert first == second
    assert len({digest for _, digest in first}) > 30
