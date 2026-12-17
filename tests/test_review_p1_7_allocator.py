"""Review batch P1-7: allocator and Library (2026-11-03 stack review).

GLO-04: the default allocator ranks by SetupScore under MaxPositions; under an
exposure cap it must fill in that same score order, not in symbol order.
"""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest

SYMBOLS = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")


def _bars(n_days: int = 80, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end="2026-03-06", periods=n_days, freq="D")
    rows = []
    for k, symbol in enumerate(SYMBOLS):
        close = 50.0 * (1 + k / 5) * np.exp(np.cumsum(rng.normal(0.0, 0.03, n_days)))
        open_ = close * np.exp(rng.normal(0.0, 0.02, n_days))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0.0, 0.01, n_days)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0.0, 0.01, n_days)))
        for i, day in enumerate(dates):
            rows.append((day, symbol, open_[i], high[i], low[i], close[i], 1e6))
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(
        ["date", "symbol"]
    ).sort_index()


def _entered(score: str, max_positions: int, options: dict) -> list[str]:
    strategy = AdvancedStrategy(
        name="s", side="long", setup_score=score, exit_rule="False",
        max_positions=max_positions, qty_type="percent", quantity=0.1,
        entry_setup="BarNum == 41",
    )
    real, paths = run_module.run_simulation, []

    def capture(*args, **kwargs):
        state = real(*args, **kwargs)
        paths.append(state.core_path)
        return state

    with patch.object(run_module, "run_simulation", capture):
        res = run_backtest([strategy], _bars(), initial_capital=1e6,
                           options={"liquidate_on_end": True, **options})
    assert paths == ["core" if options.get("bar_core") == "auto" else None]
    return sorted(t["symbol"] for t in res["trades"])


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("score", ["C", "-C"])
def test_default_allocator_exposure_cap_follows_score(score: str, bar_core: str) -> None:
    by_count = _entered(score, 2, {"bar_core": bar_core})
    by_cap = _entered(score, 10, {"bar_core": bar_core, "exposure_mode": "weight",
                                  "max_long_net_exposure": 0.25})
    realtest = _entered(score, 10, {"bar_core": bar_core, "allocator_mode": "realtest",
                                    "exposure_mode": "weight", "max_long_net_exposure": 0.25})
    assert by_count == (["EEE", "FFF"] if score == "C" else ["AAA", "DDD"])
    assert by_cap == by_count
    assert realtest == by_count


def _pick(allocator, scores: np.ndarray, max_positions: int) -> list[list[int]]:
    scores = np.asarray(scores, dtype=np.float64)
    S, N = scores.shape
    z = np.zeros((S, N), dtype=np.bool_)
    mask, _, _ = allocator(
        0, np.ones((S, 1, N), np.bool_), scores[:, None, :], np.zeros((S, 1, N), np.bool_),
        np.full((S, 1), -1, np.int32), np.zeros(S, np.int32), np.ones((1, N), np.bool_),
        z, z, z, z, np.full(S, max_positions), np.zeros(S, np.int64), np.zeros(S, np.int64),
        np.zeros((0, S), np.bool_), np.zeros(0, np.int32), False, False, False,
        np.ones(S, np.int64), True,
    )
    return [np.flatnonzero(mask[s]).tolist() for s in range(S)]


ALLOCATORS = ["allocate_entries_sequential", "allocate_entries_turns", "allocate_entries_global"]


@pytest.mark.parametrize("name", ALLOCATORS)
@pytest.mark.parametrize("magnitude", [1.0, 1e5, 1e8])
def test_large_score_ties_keep_symbol_order(name: str, magnitude: float) -> None:
    from photontest.engine import allocator

    assert _pick(getattr(allocator, name), np.full((1, 40), magnitude), 3) == [[0, 1, 2]]
    # two strategies, one slot each: ties go to the lower symbol, then the lower strategy
    assert _pick(getattr(allocator, name), np.full((2, 40), magnitude), 1) == [[0], [1]]


@pytest.mark.parametrize("name", ALLOCATORS)
def test_close_scores_are_not_reordered_by_a_tie_epsilon(name: str) -> None:
    from photontest.engine import allocator

    scores = np.ones((1, 500))
    scores[0, 400] = 1.0 + 1e-13
    assert _pick(getattr(allocator, name), scores, 1) == [[400]]


# --- Library (ALC-01, ALC-02, ALC-03, ALC-09, ALC-10) -------------------------------

def _resolve(library: dict, base: dict, **kwargs) -> dict:
    from photontest.engine.library import resolve_library

    kwargs.setdefault("symbols", ["X"])
    kwargs.setdefault("rank_mode", "realtest")
    kwargs.setdefault("use_available_bars", False)
    return resolve_library(library, base, **kwargs)


# The same expression as a plain item, a post-process item (a rolling call with
# UseAvailableBars off), a self-referencing item and a row-fallback item (an offset).
ITEM_KINDS = {
    "plain": "{e}",
    "post_process": "{e} + Sum(C,1)*0",
    "self_ref": "{e} + Nz(a[1])*0",
    "row_fallback": "{e} + CountTrue(C > 0, 1)*0",
}


@pytest.mark.parametrize("kind", list(ITEM_KINDS))
@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("If(vv,1,2)", [np.nan] * 4),
        ("If(vv > 0,1,2)", [np.nan] * 4),
        ("If(C > 2,1,2)", [2, 2, 1, 1]),
        ("If(C > 2 | vv > 0,1,2)", [np.nan, np.nan, 1, 1]),
    ],
)
def test_library_nan_if_same_for_all_item_kinds(kind: str, expr: str, expected: list) -> None:
    C = np.array([[1.0], [2.0], [3.0], [4.0]])
    base = {"C": C, "vv": np.full((4, 1), np.nan)}
    out = _resolve({"a": ITEM_KINDS[kind].format(e=expr)}, base,
                   realtest_nan_if_condition=True)
    np.testing.assert_array_equal(out["a"].ravel(), np.asarray(expected, dtype=np.float64))


@pytest.mark.parametrize("kind", list(ITEM_KINDS))
def test_library_if_without_nan_rule_is_missing_on_nan(kind: str) -> None:
    # If() follows if_value without the import flag too (native w3_expr/if_nan).
    C = np.array([[1.0], [2.0], [3.0], [4.0]])
    base = {"C": C, "vv": np.full((4, 1), np.nan)}
    got = _resolve({"a": ITEM_KINDS[kind].format(e="If(vv,1,2)")}, base)["a"].ravel()
    np.testing.assert_array_equal(got, [np.nan] * 4)


def test_sect_grouping_needs_exact_column() -> None:
    from photontest.expr_eval import ExpressionError

    C = np.array([[1.0, 2.0, 3.0, 4.0]] * 3)
    symbols = list("ABCD")
    with pytest.raises(ExpressionError, match="sect grouping"):
        _resolve({"a_sect_mom": "C*2", "r": "#BySect(#Rank(C))"}, {"C": C}, symbols=symbols)
    sect = np.array([[1.0, 1.0, 2.0, 2.0]] * 3)
    out = _resolve({"r": "#BySect(#Rank(C))"}, {"C": C, "sect": sect}, symbols=symbols)
    np.testing.assert_array_equal(out["r"][0], [2.0, 1.0, 2.0, 1.0])


@pytest.mark.parametrize("use_available_bars", [False, True])
@pytest.mark.parametrize("func", ["Sum", "Avg"])
def test_sum_computed_count_honours_warmup(func: str, use_available_bars: bool) -> None:
    base = {"C": np.array([[1.0], [2.0], [np.nan], [4.0], [5.0], [6.0], [7.0]])}
    literal = _resolve({"r": f"{func}(C,3)"}, base, use_available_bars=use_available_bars)
    for count in ("3", "1+2", "Max(3,2)"):
        out = _resolve({"k": count, "r": f"{func}(C,k)"}, base,
                       use_available_bars=use_available_bars)
        np.testing.assert_array_equal(out["r"], literal["r"])
    if not use_available_bars:
        assert np.isnan(literal["r"][:5]).all() and literal["r"][5, 0] == (15.0 if func == "Sum" else 5.0)


def test_ma_computed_count_is_refused() -> None:
    from photontest.expr_eval import ExpressionError

    base = {"C": np.array([[1.0], [2.0], [3.0], [4.0]])}
    with pytest.raises(ExpressionError, match="count must be a constant"):
        _resolve({"k": "1+2", "r": "MA(C,k)"}, base)


def test_realtest_rank_row_ties_use_integer_index_without_symbols() -> None:
    from photontest.engine.library import rank_row

    values = np.ones(12)
    np.testing.assert_array_equal(rank_row(values, mode="realtest"), np.arange(1.0, 13.0))
    names = [f"S{i}" for i in range(12)]  # with names, ties sort by name, as in RealTest
    assert rank_row(values, mode="realtest", symbols=names)[10] == 3.0


def test_category_reject_traced() -> None:
    from photontest.engine import codes
    from photontest.engine.allocator import allocate_entries_realtest

    S, N = 1, 2
    z = np.zeros((S, N), dtype=bool)
    trace: list[dict] = []
    sched_mask, _, sched_reason = allocate_entries_realtest(
        bar=0,
        entry_signals=np.ones((S, 1, N), dtype=bool),
        setup_scores=np.array([[[2.0, 1.0]]]),
        setup_skip_packed=np.zeros((S, 1, N), dtype=bool),
        is_in_universe=np.ones((1, N), dtype=bool),
        state_active=z, state_pend_entry=z.copy(), state_exited_this_bar=z.copy(),
        state_was_active_prev_close=z.copy(),
        sides=np.ones(S, dtype=np.int32),
        max_positions=np.full(S, 10, dtype=np.int32),
        max_setups=np.full(S, 10, dtype=np.int32),
        strat_order=np.array([0], dtype=np.int32),
        max_per_turn=np.array([99], dtype=np.int32),
        long_val=0.0, short_val=0.0, eq_mtm=1000.0,
        max_long_exposure=np.inf, max_short_exposure=np.inf,
        max_net_exposure=np.inf, max_gross_exposure=np.inf,
        group_long=None, group_short=None, group_caps=None, group_members=None,
        cat_counts=None, cat_ids=None, max_same_cat=0,
        max_invested=np.inf, max_long_invested=np.inf, max_short_invested=np.inf,
        max_new_entries=10,
        sizing_fn=lambda si, j, px: 1.0,
        prices=np.array([10.0, 10.0]),
        qty_round_step=0.0, reduce_flags=None, qty_min=0.0,
        stats_group_members=np.zeros((0, S), dtype=bool),
        stats_group_max_same_symbol=np.zeros((0,), dtype=np.int32),
        block_same_bar_reentry=False, entry_require_flat_prev_close=False,
        allow_multi_strategy_same_symbol=True, allow_opposite_same_sym=False,
        tracker_flags=None,
        trace_decisions=trace,
        category_values=np.full((S, 1, N), 7, dtype=np.int64),
        category_caps=np.ones(S, dtype=np.int64),
        state_entry_category=np.zeros((S, N), dtype=np.int64),
    )
    assert sched_mask.tolist() == [[True, False]]
    assert int(sched_reason[0, 1]) == codes.REJ_MAX_SAME_CATEGORY
    reject = [row for row in trace if row["symbol_index"] == 1]
    assert len(reject) == 1 and reject[0]["scheduled"] is False
    assert reject[0]["reason_code"] == codes.REJ_MAX_SAME_CATEGORY
    assert reject[0]["allocator_reject_detail"] == "max_same_category"


def test_nan_if_reaches_offsets_inside_row_items() -> None:
    # an offset of an If() on the per-bar path builds its own row context (review follow-up)
    C = np.array([[1.0], [2.0], [3.0], [4.0]])
    X = np.array([[1.0], [np.nan], [2.0], [2.0]])
    out = _resolve({"a": "(If(X > 1.5, 1, 5))[1] + Nz(a[1])*0"}, {"C": C, "X": X},
                   realtest_nan_if_condition=True)
    got = out["a"].ravel()
    assert np.isnan(got[2]) and got[3] == 1.0


def test_computed_count_outside_library_items_keeps_available_bars() -> None:
    from photontest.engine.library import eval_vectorized_static_ast
    from photontest.expr_parser import parse_expression

    C = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])
    for uab in (False, True):
        literal = eval_vectorized_static_ast(parse_expression("Sum(C,3)"), {"C": C},
                                             use_available_bars=uab)
        computed = eval_vectorized_static_ast(parse_expression("Sum(C,1+2)"), {"C": C},
                                              use_available_bars=uab)
        np.testing.assert_array_equal(computed, literal)
    # nested inside a post-processed Library call the computed count still matches the literal
    lit = _resolve({"r": "Highest(Sum(C,3),2)"}, {"C": C}, use_available_bars=True)["r"]
    comp = _resolve({"k": "1+2", "r": "Highest(Sum(C,k),2)"}, {"C": C}, use_available_bars=True)["r"]
    np.testing.assert_array_equal(comp, lit)
