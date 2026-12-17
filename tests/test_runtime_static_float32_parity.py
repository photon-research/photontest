"""Runtime (FlatExpr) and compiled-static evaluation agree on float32 ties.

Matrices and indicators are float32. ``compile_static`` multiplies two float32
matrices in float32, while the runtime evaluator works in float64. On a bar
where ``MA(V*C, 5)`` equals ``V*C`` (first bar), the float64 product exceeds
the float32-stored average by rounding alone, so ``entry_skip`` fired where the
equivalent ``entry_setup`` did not.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_static, flatten_expr, build_matrix_index, _float32_matrix_ids
from photontest.engine.exits import eval_flatexpr_scalar
from photontest.engine.run import run_backtest
from photontest.expr_parser import parse_expression


def _flat_value(expr: str, matrices: dict[str, np.ndarray]) -> float:
    index = build_matrix_index(matrices)
    flat = flatten_expr(parse_expression(expr), index, _float32_matrix_ids(matrices, index))
    stack = [np.asarray(matrices[name], dtype=np.float64) for name in sorted(matrices)]
    from numba.typed import List
    typed = List(stack)
    return eval_flatexpr_scalar(
        flat.node_ops, flat.node_values, flat.node_children, flat.node_matrix_ids,
        0, 0, 0, 0.0, typed, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0,
    )


def test_flat_float32_product_matches_compile_static() -> None:
    v = np.array([[37285.0]], dtype=np.float32)
    c = np.array([[101.050705]], dtype=np.float32)
    ma = (v.astype(np.float64) * c.astype(np.float64)).astype(np.float32)
    assert float(v[0, 0]) * float(c[0, 0]) > float(ma[0, 0])  # the float64 tie-break
    matrices = {"V": v, "C": c, "ma": ma}
    static = compile_static(parse_expression("V * C > ma"), matrices)
    assert not bool(static[0, 0])
    assert _flat_value("V * C > ma", matrices) == 0.0
    # Constants and float64 matrices keep float64 arithmetic, as compile_static does.
    assert _flat_value("1 * V * C > ma", matrices) == 1.0
    assert bool(compile_static(parse_expression("1 * V * C > ma"), matrices)[0, 0])
    # A value that is not compared (fee, price, quantity) keeps float64.
    assert _flat_value("V * C", matrices) == float(v[0, 0]) * float(c[0, 0])


def _weekly_frame() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.date_range("2020-01-10", periods=60, freq="W-FRI")
    frames = []
    for symbol in ("AAA", "BBB", "CCC", "DDD"):
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(dates))))
        open_ = close * (1 + rng.normal(0, 0.01, len(dates)))
        high = np.maximum(open_, close) * 1.01
        low = np.minimum(open_, close) * 0.99
        volume = rng.integers(10_000, 90_000, len(dates)).astype(float)
        frames.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": open_, "H": high,
                                    "L": low, "C": close, "V": volume}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _trades(**fields) -> list[tuple]:
    strategy = AdvancedStrategy(
        name="s", side="long", exit_rule="bars_held >= 1", entry_time="this_close",
        exit_time="this_close", max_positions=4, qty_type="shares", quantity=5, **fields,
    )
    result = run_backtest(strategy, _weekly_frame())
    return sorted((t["entry_date"], t["symbol"]) for t in result["trades"])


def test_entry_skip_agrees_with_entry_setup_on_first_bar_tie() -> None:
    skipped = _trades(entry_setup="C > 0", entry_skip="V*C > MA(V*C, 5)")
    gated = _trades(entry_setup="C > 0 and not (V*C > MA(V*C, 5))")
    assert skipped == gated
    first_bar = min(t[0] for t in gated)
    assert sum(t[0] == first_bar for t in gated) == 4  # every symbol ties on bar 0
