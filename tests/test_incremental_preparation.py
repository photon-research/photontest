"""incremental_preparation: causal expressions extend from the session's stored rows, bit for bit."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.engine.session import StepSession
from photontest.expr_parser import parse_expression
from photontest.tf_resolve import evaluate_tf_expressions

@pytest.fixture(autouse=True)
def keep_every_output(monkeypatch):
    """The tests' formulas are tiny: keep every output regardless of its evaluation time."""
    import photontest.engine.window_cache as window_cache

    monkeypatch.setattr(window_cache, "STORE_MIN_SECONDS_PER_GB", 0.0)


SOURCES = {
    "row_local": "(C - O) / C",
    "boolean": "C > O and V > 100",
    "offset": "C - C[2]",
    "nested_offset": "(C[1] - C[3]) / C[3]",
    "boolean_offset": "(C > C[1])[0]",  # an Offset of a predicate stays on the row path
    "functions": "max(abs(C - O), H - L) / C",
}


def frame(rows: int, symbols=("AAA", "BBB", "CCC"), seed: int = 4) -> pd.DataFrame:
    """The first ``rows`` bars of one fixed history: a longer frame only appends bars."""
    rng = np.random.default_rng(seed)
    full = 120 * len(symbols)
    close = 50 + np.cumsum(rng.normal(0, 1, full))
    opens = close + rng.normal(0, 0.5, full)
    volume = rng.integers(50, 200, full).astype(float)
    index = pd.MultiIndex.from_product([
        pd.date_range("2026-03-02 10:00", periods=rows, freq="h"), symbols,
    ], names=["date", "symbol"])
    n = len(index)
    data = pd.DataFrame({"O": opens[:n], "H": np.maximum(opens, close)[:n] + 1.5,
                         "L": np.minimum(opens, close)[:n] - 1.5, "C": close[:n], "V": volume[:n]}, index=index)
    if rows > 8:
        data.loc[(index.levels[0][8], "BBB"), ["O", "H", "L", "C", "V"]] = np.nan  # a missing bar
    return data


def evaluate(data, *, incremental, dtype="float64"):
    return evaluate_tf_expressions(
        data, {key: parse_expression(source) for key, source in SOURCES.items()},
        sorted(set(data.index.get_level_values(1))), dtype=dtype, strict=True,
        _session_cache_scope="1h", incremental=incremental,
    )


def assert_exact(left, right):
    assert left.keys() == right.keys()
    for key in left:
        assert left[key].dtype == right[key].dtype, key
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_every_step_equals_a_full_evaluation(dtype):
    frames = {rows: frame(rows) for rows in range(12, 30)}
    session = StepSession(lambda rows: evaluate(frames[rows], incremental=True, dtype=dtype),
                          reuse_preparation=True)
    for rows in frames:
        session.advance(rows)
        assert_exact(session.result, evaluate(frames[rows], incremental=False, dtype=dtype))
    report = session._expression_cache.report
    assert set(report["extended"]) >= {"row_local", "boolean", "functions", "offset", "nested_offset"}
    assert report["fallbacks"] == {}


def test_extension_evaluates_only_the_tail(monkeypatch):
    import photontest.engine.library as library

    frames = {rows: frame(rows) for rows in (40, 41)}
    session = StepSession(lambda rows: evaluate(frames[rows], incremental=True), reuse_preparation=True)
    session.advance(40)
    shapes = []
    real = library.eval_vectorized_static_ast
    monkeypatch.setattr(library, "eval_vectorized_static_ast",
                        lambda expr, matrices, *a, **k: shapes.append(
                            {v.shape[0] for v in matrices.values() if hasattr(v, "shape")}) or real(expr, matrices, *a, **k))
    session.advance(41)
    assert shapes and all(max(rows) <= 1 + 3 + 2 for rows in shapes)  # new row + look-back + overlap
    assert_exact(session.result, evaluate(frames[41], incremental=False))


def test_a_revised_past_bar_recomputes_from_that_bar():
    base = frame(30)
    revised = base.copy()
    revised.loc[(revised.index.levels[0][10], "AAA"), ["O", "H", "L", "C"]] += 3.0
    frames = {0: base, 1: revised}
    session = StepSession(lambda key: evaluate(frames[key], incremental=True), reuse_preparation=True)
    session.advance(0)
    session.advance(1)
    assert_exact(session.result, evaluate(revised, incremental=False))


def test_an_overlap_mismatch_falls_back_to_the_full_history():
    frames = {rows: frame(rows) for rows in (20, 21)}
    session = StepSession(lambda rows: evaluate(frames[rows], incremental=True), reuse_preparation=True)
    session.advance(20)
    # Corrupt a stored row inside the overlap window, as a misclassified expression would look.
    cache = session._expression_cache
    (slot, entry), = cache._entries.items()
    damaged = {key: value.copy() for key, value in entry.outputs.items()}
    damaged["row_local"][19, 0] += 1.0
    for value in damaged.values():
        value.setflags(write=False)
    cache._entries[slot] = type(entry)(entry.metadata, entry.hashes, damaged, entry.rows)
    session.advance(21)
    assert session._expression_cache.report["fallbacks"]["row_local"] == "overlap rows differ from the stored rows"
    assert_exact(session.result, evaluate(frames[21], incremental=False))


def test_off_by_default_and_outside_a_session():
    frames = {rows: frame(rows) for rows in (20, 21)}
    session = StepSession(lambda rows: evaluate_tf_expressions(
        frames[rows], {key: parse_expression(source) for key, source in SOURCES.items()},
        ["AAA", "BBB", "CCC"], dtype="float64", strict=True, _session_cache_scope="1h"),
        reuse_preparation=True)
    session.advance(20)
    session.advance(21)
    assert session._expression_cache.report["extended"] == set()
    assert_exact(evaluate(frames[21], incremental=True), evaluate(frames[21], incremental=False))


def test_the_option_is_validated():
    from photontest.engine.options import validate_photon_options

    validate_photon_options({"incremental_preparation": True})
    with pytest.raises(ValueError, match="incremental_preparation"):
        validate_photon_options({"incremental_preparation": "yes"})


def test_a_symbol_gap_right_before_the_new_rows_stays_exact():
    def gappy(rows):
        data = frame(rows)
        dates = data.index.levels[0]
        for row in range(20, 26):  # BBB missing for six bars, longer than any look-back plus overlap
            if row < rows:
                data.loc[(dates[row], "BBB"), ["O", "H", "L", "C", "V"]] = np.nan
        return data
    frames = {rows: gappy(rows) for rows in (24, 26, 27, 28, 29)}
    session = StepSession(lambda rows: evaluate(frames[rows], incremental=True), reuse_preparation=True)
    for rows in frames:
        session.advance(rows)
        assert_exact(session.result, evaluate(frames[rows], incremental=False))
    assert session._expression_cache.report["fallbacks"] == {}


def percentrank_evaluate(data, *, incremental, window=6):
    """A derived PercentRank over a prepared matrix (own bars), as strategy clocks produce."""
    symbols = sorted(set(data.index.get_level_values(1)))
    dates = data.index.levels[0]
    close = data["C"].unstack().reindex(index=dates, columns=symbols).to_numpy()
    return evaluate_tf_expressions(
        data, {"pr": parse_expression(f"PercentRank(signal, {window})")}, symbols, dtype="float64",
        strict=True, _session_cache_scope="1h", incremental=incremental,
        extra_matrices={"signal": close * 2.0},
    )


@pytest.mark.parametrize("gap", [0, 3, 12])
def test_own_bar_percentrank_extends_exactly_across_gaps(gap):
    def gappy(rows):
        data = frame(rows)
        dates = data.index.levels[0]
        for row in range(30 - gap, 30):
            if row < rows:
                data.loc[(dates[row], "BBB"), ["O", "H", "L", "C", "V"]] = np.nan
        return data
    frames = {rows: gappy(rows) for rows in range(26, 36)}
    session = StepSession(lambda rows: percentrank_evaluate(frames[rows], incremental=True), reuse_preparation=True)
    for rows in frames:
        session.advance(rows)
        assert_exact(session.result, percentrank_evaluate(frames[rows], incremental=False))
    assert "pr" in session._expression_cache.report["extended"]
    assert session._expression_cache.report["fallbacks"] == {}


def test_appended_rows_reuse_the_stored_buffer_and_never_touch_published_rows():
    frames = {rows: frame(rows) for rows in (30, 31, 32, 33)}
    session = StepSession(lambda rows: evaluate(frames[rows], incremental=True), reuse_preparation=True)
    session.advance(30)
    session.advance(31)  # first extension allocates a buffer with spare rows
    published = session.result["row_local"]
    snapshot = published.copy()
    session.advance(32)
    grown = session.result["row_local"]
    assert np.shares_memory(grown, published) and grown.shape[0] == 32 and not grown.flags.writeable
    np.testing.assert_array_equal(published, snapshot)  # rows already published are unchanged
    assert_exact(session.result, evaluate(frames[32], incremental=False))
    session.advance(33)
    assert_exact(session.result, evaluate(frames[33], incremental=False))


def test_outputs_cheaper_than_the_threshold_are_not_kept(monkeypatch):
    import photontest.engine.window_cache as window_cache

    monkeypatch.setattr(window_cache, "STORE_MIN_SECONDS_PER_GB", 1e15)
    frames = {rows: frame(rows) for rows in (30, 31)}
    session = StepSession(lambda rows: evaluate(frames[rows], incremental=True), reuse_preparation=True)
    session.advance(30)
    (entry,) = session._expression_cache._entries.values()
    # Only the Offset row-path outputs the cache kept before the option remain.
    assert set(entry.outputs) == {"boolean_offset"}
    session.advance(31)
    assert_exact(session.result, evaluate(frames[31], incremental=False))


def test_an_unchanged_output_stays_kept_without_a_copy():
    data = frame(30)
    session = StepSession(lambda _: evaluate(data, incremental=True), reuse_preparation=True)
    session.advance()  # every output kept, with the time its full evaluation took
    first = session.result["row_local"]
    (entry,) = session._expression_cache._entries.values()
    cost = entry.costs["row_local"]
    session.advance()  # nothing changed: reused whole, still kept, same array
    session.advance()
    assert session.result["row_local"] is first
    assert "row_local" in session._expression_cache.report["reused"]
    (entry,) = session._expression_cache._entries.values()
    assert entry.costs["row_local"] == cost  # the full evaluation's cost is carried, not re-measured


def test_an_extended_output_keeps_its_full_evaluation_cost(monkeypatch):
    import photontest.engine.window_cache as window_cache

    frames = {rows: frame(rows) for rows in (30, 31, 32)}
    session = StepSession(lambda rows: evaluate(frames[rows], incremental=True), reuse_preparation=True)
    session.advance(30)
    (entry,) = session._expression_cache._entries.values()
    cost = entry.costs["row_local"]
    # A threshold just above the cost per byte of the full evaluation: the extended output goes.
    monkeypatch.setattr(window_cache, "STORE_MIN_SECONDS_PER_GB",
                        cost * 2**30 / session.result["row_local"].nbytes * 1.5)
    session.advance(31)
    assert "row_local" in session._expression_cache.report["extended"]
    (entry,) = session._expression_cache._entries.values()
    assert "row_local" not in entry.outputs
    session.advance(32)
    assert_exact(session.result, evaluate(frames[32], incremental=False))
