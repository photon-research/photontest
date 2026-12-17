from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio


def _mats_ohlc(d: int = 3, n: int = 2) -> dict[str, np.ndarray]:
    c = (np.arange(d * n, dtype=np.float64).reshape(d, n) + 10.0).astype(np.float64)
    return {"O": c - 0.1, "H": c + 0.2, "L": c - 0.2, "C": c}


def test_exit_limit_fill_price_compiles_to_ast():
    mats = _mats_ohlc(d=3, n=2)

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 2"
        exit_limit = "fill_price * 1.1"
        exit_stop = None

    p = compile_portfolio([_S()], mats, options=None, initial_capital=1000.0)
    s0 = p.strategies[0]
    assert s0.exit_limit_matrix is None
    assert s0.exit_limit_ast is not None


def test_exit_stop_constant_compiles_to_matrix():
    mats = _mats_ohlc(d=3, n=2)

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "percent"
        quantity = 1.0
        entry_setup = "C > 0"
        setup_score = None
        entry_limit = None
        entry_stop = None
        exit_rule = "bars_held >= 2"
        exit_limit = None
        exit_stop = "10"

    p = compile_portfolio([_S()], mats, options=None, initial_capital=1000.0)
    s0 = p.strategies[0]
    assert s0.exit_stop_ast is None
    assert s0.exit_stop_matrix is not None
    assert s0.exit_stop_matrix.shape == (3, 2)
    assert np.allclose(s0.exit_stop_matrix, 10.0)

