"""Bug 22: CountTrue and TrueInRow must actually run.

Both are documented in the DSL reference, accepted by the expression validator, and implemented
in `expr_eval.eval_scalar` -- but the row-wise path the engine actually takes dispatches through
a `call_func` that had never heard of them, so every use raised `Unknown function`. A shipped
strategy template used one and could not run at all.

`library.py` was doing its part correctly: it declines to vectorize these and falls back to
`eval_row`. The fallback simply landed where the handler was not.

These tests run a real backtest rather than poking the evaluator, because the defect was in the
routing between layers -- a unit test against `eval_scalar` passed the whole time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _panel(bars: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(bars):
        for offset, symbol in enumerate(("AAA", "BBB")):
            c = 100.0 + offset * 5.0 + np.sin((i + offset) / 2.5) * 6.0 + i * 0.3
            rows.append(
                (pd.Timestamp("2024-01-01") + pd.Timedelta(days=i), symbol,
                 c - 0.5, c + 1.0, c - 1.0, c, 1_000_000.0)
            )
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"]).sort_index()
    )


def _run(entry_setup: str) -> dict:
    strategy = AdvancedStrategy(
        name="s", side="long", entry_setup=entry_setup, exit_rule="bars_held >= 2",
        max_positions=1, qty_type="percent", quantity=0.5,
    )
    result = run_backtest([strategy], _panel(), initial_capital=100_000.0)
    if isinstance(result, list):
        result = next(r for r in result if r.get("strategy_name") != "PORTFOLIO")
    return result


@pytest.mark.parametrize("expression", [
    "CountTrue(C, 5) >= 3",
    "TrueInRow(C, 5) >= 2",
])
def test_the_function_runs_at_all(expression: str) -> None:
    """Before the fix this raised ExpressionError: Unknown function."""
    result = _run(expression)

    curve = list(result.get("equity_curve") or [])
    assert curve and all(np.isfinite(curve)), f"{expression} produced no usable run"


def test_counttrue_is_bounded_by_its_period() -> None:
    """A count over a 5-bar window cannot exceed 5, and the run must actually trade.

    Without the second half this would pass against a function that always returned zero.
    """
    trading = _run("CountTrue(C, 5) >= 1")
    never = _run("CountTrue(C, 5) > 5")

    assert trading.get("trades"), "CountTrue never admitted a single bar; likely always zero"
    assert not never.get("trades"), (
        "a count over a 5-bar window exceeded 5, so the window is not being applied"
    )


def test_trueinrow_is_stricter_than_counttrue() -> None:
    """A run of N consecutive true bars implies at least N true bars in the window.

    So the TrueInRow condition can never admit a bar the CountTrue one rejects. This pins the
    run-length reset, which a plain sum would get wrong.

    Restricted to bars with a full window. Inside the warmup the two genuinely diverge, and that
    asymmetry is inherited deliberately: `eval_scalar` returns NaN from CountTrue when fewer than
    `period` bars exist but lets TrueInRow report the partial run. The row path mirrors the scalar
    path exactly, because two evaluators disagreeing about the language is the bug being fixed
    here -- so the divergence is copied rather than corrected, and any change belongs in both.
    """
    period = 5
    lenient = _run("CountTrue(C, 5) >= 3")
    strict = _run("TrueInRow(C, 5) >= 3")

    def _full_window(result):
        return {
            (t["symbol"], t["entry_date"])
            for t in result.get("trades", [])
            if int(t["entry_date"]) >= period - 1
        }

    lenient_entries = _full_window(lenient)
    strict_entries = _full_window(strict)

    assert strict_entries <= lenient_entries, (
        "TrueInRow admitted a bar CountTrue rejected, which is arithmetically impossible "
        "unless the consecutive-run reset is wrong"
    )


def test_condition_ast_matches_the_vectorized_rewrite_semantics() -> None:
    """Bug 33: `CountTrue(C < C[1], n)` must produce the same numbers on every path.

    The fast-compile rewrite turns this exact expression into a precomputed `down_days_n`
    matrix, so the row and scalar evaluators must agree with a CountTrue reference /
    `_down_days_in_row_2d` bar for bar and symbol for symbol — NaN below a full window for
    CountTrue, NaN-as-False for the condition, window inclusive of the current bar.
    """
    from photontest.expr_eval import RowContext, BarContext, eval_row, eval_scalar
    from photontest.expr_parser import parse_expression
    from photontest.indicators_v2 import _down_days_in_row_2d

    def _down_days_2d(C, window, dtype):
        """CountTrue(C < C[1], n): NaN as False, NaN below a full window (the reference)."""
        down = np.vstack([np.zeros((1, C.shape[1])), (C[1:] < C[:-1]).astype(np.float64)])
        out = np.full(C.shape, np.nan)
        csum = np.cumsum(down, axis=0)
        out[window - 1:] = csum[window - 1:] - np.vstack([np.zeros((1, C.shape[1])), csum[:-window]])
        return out.astype(dtype)

    rng = np.random.default_rng(7)
    d, n = 30, 3
    C = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=(d, n)), axis=0)
    C[4, 0] = np.nan
    C[11, 2] = np.nan
    all_data = {"C": C}

    for expression, helper, period in (
        ("CountTrue(C < C[1], 5)", _down_days_2d, 5),
        ("TrueInRow(C < C[1], 4)", _down_days_in_row_2d, 4),
    ):
        node = parse_expression(expression)
        expected = np.asarray(helper(C, period, np.float64), dtype=np.float64)

        for bar in range(d):
            row_ctx = RowContext(
                data={"C": C[bar]}, bar=bar, all_data=all_data, dtype=np.dtype(np.float64)
            )
            got_row = np.asarray(eval_row(node, row_ctx), dtype=np.float64)
            np.testing.assert_allclose(
                got_row, expected[bar], equal_nan=True, atol=0.0,
                err_msg=f"{expression}: eval_row diverges from the rewrite at bar {bar}",
            )
            for col in range(n):
                bar_ctx = BarContext(
                    data={"C": float(C[bar, col])},
                    data_arrays={"C": C[:, col]},
                    bar=bar,
                )
                got = float(eval_scalar(node, bar_ctx))
                want = float(expected[bar, col])
                assert (np.isnan(got) and np.isnan(want)) or got == want, (
                    f"{expression}: eval_scalar diverges at bar {bar} col {col}: "
                    f"{got} != {want}"
                )


def test_condition_ast_runs_end_to_end() -> None:
    """The documented condition form must run on the default engine path, not only where the
    fast-compile rewrite happens to apply — and an arbitrary condition (no rewrite exists for
    it) must run too."""
    for expression in (
        "CountTrue(C < C[1], 3) >= 2",
        "TrueInRow(C < C[1], 3) >= 1",
        "CountTrue(C > O, 4) >= 2",
    ):
        result = _run(expression)
        curve = list(result.get("equity_curve") or [])
        assert curve and all(np.isfinite(curve)), f"{expression} did not produce a run"


def test_wrong_arity_still_fails_clearly() -> None:
    """The condition form works now (Bug 33), so the remaining hard error is arity. It must
    name the real restriction rather than claim the function does not exist."""
    from photontest.expr_eval import ExpressionError

    with pytest.raises((ExpressionError, ValueError)) as excinfo:
        _run("CountTrue(C) >= 2")

    message = str(excinfo.value)
    assert "Unknown function" not in message, (
        "still reported as an unknown function, which sends the user looking for a typo"
    )
