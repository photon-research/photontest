"""incremental_preparation: strategy-clock ATR, ADX and Highest/Lowest extend from the session's
stored rows and state, bit for bit equal to building them over the whole history."""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine import incremental_indicators
from photontest.engine.indicators import compute_indicators
from photontest.engine.session import StepSession
from photontest.expr_parser import parse_expression
from photontest.shared_cache import SharedDataCache
from photontest.tf_resolve import evaluate_tf_expressions
from tests.test_incremental_preparation import assert_exact, frame

SOURCES = {
    "atr": "atr_5",
    "atr_long": "atr_14",
    "adx": "adx_4",
    "pdi": "pdi_4",
    "mdi": "mdi_4",
    "high": "C > Highest(H, 6)",
    "low": "Lowest(L, 3)",
    "long_low": "Lowest(C, 25)",
    "volume": "Highest(V, 4)",
}
@pytest.fixture(autouse=True)
def keep_every_output(monkeypatch):
    """The tests' series are tiny: keep every output regardless of its evaluation time."""
    import photontest.engine.window_cache as window_cache

    monkeypatch.setattr(window_cache, "STORE_MIN_SECONDS_PER_GB", 0.0)


OPTIONS = [
    dict(use_available_bars=True, adx_use_available_bars=None, adx_realtest_seed=True),
    dict(use_available_bars=False, adx_use_available_bars=True, adx_realtest_seed=False),
]


def universe(data):
    """Membership with a symbol that leaves and returns."""
    dates = data.index.levels[0]
    mask = np.ones((len(dates), 3), dtype=bool)
    mask[30:37, 2] = False
    return mask


def evaluate(data, *, incremental, options, dtype="float64", members=False):
    symbols = sorted(set(data.index.get_level_values(1)))
    cache = SharedDataCache.from_df(data, dtype=dtype)
    if members:
        cache = cache.with_extra({"is_in_universe": universe(data)})
    return evaluate_tf_expressions(
        data, {key: parse_expression(source) for key, source in SOURCES.items()}, symbols,
        dtype=dtype, strict=True, prebuilt_cache=cache, base_indicator_options=options,
        _session_cache_scope="1h", incremental=incremental,
    )


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("options", OPTIONS)
@pytest.mark.parametrize("members", [False, True])
def test_every_step_equals_a_full_build(dtype, options, members):
    frames = {rows: frame(rows) for rows in [6, 9, 10, 14, *range(20, 45), 60, 61]}
    session = StepSession(lambda rows: evaluate(frames[rows], incremental=True, options=options,
                                                dtype=dtype, members=members), reuse_preparation=True)
    for rows in frames:
        session.advance(rows)
        assert_exact(session.result, evaluate(frames[rows], incremental=False, options=options,
                                              dtype=dtype, members=members))
    report = session._expression_cache.report
    assert {"atr_5", "atr_14", "adx_4", "pdi_4", "highest_H_6", "lowest_L_3", "lowest_C_25"} <= report["extended"]
    assert report["fallbacks"] == {}


@pytest.mark.parametrize("options", OPTIONS)
def test_outputs_equal_compute_indicators(options):
    data = frame(50)
    cache = SharedDataCache.from_df(data, dtype="float64").with_extra({"is_in_universe": universe(data)})
    requests = {"atr": {5, 14}, "adx": {4}, "highest_base": {"H": {6}, "V": {4}}, "lowest_base": {"L": {3}}}
    want = compute_indicators(cache, requests, dtype=np.float64, **options)
    for steps in ([50], [42, 50], [49, 50]):
        session = StepSession(lambda rows: incremental_indicators.build(
            SharedDataCache.from_df(frame(rows), dtype="float64").with_extra(
                {"is_in_universe": universe(frame(rows))}),
            requests, np.float64, options, _active_cache(), "1h"), reuse_preparation=True)
        for rows in steps:
            session.advance(rows)
        assert session.result.keys() == want.keys()
        for name, value in want.items():
            np.testing.assert_array_equal(session.result[name].view(np.uint8), value.view(np.uint8), err_msg=name)


def _active_cache():
    from photontest.engine.session import preparation_cache

    return preparation_cache()


def test_a_step_reruns_only_the_last_rows(monkeypatch):
    import photontest.engine.incremental_indicators as module

    frames = {rows: frame(rows) for rows in (60, 61)}
    session = StepSession(lambda rows: evaluate(frames[rows], incremental=True, options=OPTIONS[0]),
                          reuse_preparation=True)
    session.advance(60)
    lengths = []
    for name in ("atr_rows", "adx_rows", "highest_2d", "lowest_2d"):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, _real=real, **k: lengths.append(a[0].shape[0]) or _real(*a, **k))
    session.advance(61)
    assert lengths and max(lengths) <= 25 + 2  # the longest window plus the overlap
    assert max(lengths[:2]) <= incremental_indicators.CHECKPOINT_BACK + 1
    assert_exact(session.result, evaluate(frames[61], incremental=False, options=OPTIONS[0]))


def test_a_revised_past_bar_recomputes_exactly():
    base = frame(60)
    revised = base.copy()
    revised.loc[(revised.index.levels[0][57], "AAA"), ["O", "H", "L", "C"]] += 2.0  # inside the open period
    older = base.copy()
    older.loc[(older.index.levels[0][20], "BBB"), ["O", "H", "L", "C"]] -= 1.5  # before the saved state
    frames = {0: base, 1: revised, 2: older}
    session = StepSession(lambda key: evaluate(frames[key], incremental=True, options=OPTIONS[0]),
                          reuse_preparation=True)
    for key in frames:
        session.advance(key)
        assert_exact(session.result, evaluate(frames[key], incremental=False, options=OPTIONS[0]))


def test_unchanged_inputs_reuse_the_stored_arrays():
    data = frame(40)
    session = StepSession(lambda _: evaluate(data, incremental=True, options=OPTIONS[0]), reuse_preparation=True)
    session.advance()
    session.advance()
    assert {"atr_5", "adx_4", "highest_H_6"} <= session._expression_cache.report["reused"]
    assert_exact(session.result, evaluate(data, incremental=False, options=OPTIONS[0]))


def test_a_damaged_stored_row_falls_back_to_the_full_build():
    frames = {rows: frame(rows) for rows in (40, 41)}
    session = StepSession(lambda rows: evaluate(frames[rows], incremental=True, options=OPTIONS[0]),
                          reuse_preparation=True)
    session.advance(40)
    cache = session._expression_cache
    slot, entry = next((slot, entry) for slot, entry in cache._entries.items() if "adx_4" in entry.outputs)
    damaged = dict(entry.outputs, adx_4=entry.outputs["adx_4"].copy())
    damaged["adx_4"][38, 0] += 1.0
    cache._entries[slot] = type(entry)(entry.metadata, entry.hashes, damaged, entry.rows)
    session.advance(41)
    assert session._expression_cache.report["fallbacks"]["adx_4"] == "overlap rows differ from the stored rows"
    assert_exact(session.result, evaluate(frames[41], incremental=False, options=OPTIONS[0]))


def test_strategies_on_one_clock_share_each_stored_indicator():
    frames = {rows: frame(rows) for rows in (40, 41)}
    symbols = ["AAA", "BBB", "CCC"]

    def two_strategies(rows):
        return [evaluate_tf_expressions(
            frames[rows], {"x": parse_expression(source)}, symbols, dtype="float64", strict=True,
            base_indicator_options=OPTIONS[0], _session_cache_scope="1h", incremental=True,
        )["x"] for source in ("atr_5 > 1", "atr_5 + adx_4")]

    session = StepSession(two_strategies, reuse_preparation=True)
    for rows in frames:
        session.advance(rows)
    entries = [entry for entry in session._expression_cache._entries.values() if "atr_5" in entry.outputs]
    assert len(entries) == 1  # one stored ATR(5), not one per strategy
    assert "atr_5" in session._expression_cache.report["reused"]  # the second strategy reuses this step's rows
    for got, source in zip(session.result, ("atr_5 > 1", "atr_5 + adx_4")):
        want = evaluate_tf_expressions(frames[41], {"x": parse_expression(source)}, symbols, dtype="float64",
                                       strict=True, base_indicator_options=OPTIONS[0])["x"]
        np.testing.assert_array_equal(got, want)


def test_indicators_not_worth_their_memory_are_built_in_full_each_step(monkeypatch):
    import photontest.engine.window_cache as window_cache

    monkeypatch.setattr(window_cache, "STORE_MIN_SECONDS_PER_GB", 1e15)
    frames = {rows: frame(rows) for rows in (40, 41)}
    session = StepSession(lambda rows: evaluate(frames[rows], incremental=True, options=OPTIONS[0]),
                          reuse_preparation=True)
    for rows in frames:
        session.advance(rows)
        assert_exact(session.result, evaluate(frames[rows], incremental=False, options=OPTIONS[0]))
    stored = {key for entry in session._expression_cache._entries.values() for key in entry.outputs}
    assert not stored & {"atr_5", "adx_4", "highest_H_6"}


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_full_builds_on_column_blocks_equal_one_block(dtype):
    from photontest.engine.setup_scheduler import SetupScheduler, use_scheduler

    frames = {rows: frame(rows, symbols=("AAA", "BBB", "CCC", "DDD", "EEE")) for rows in (30, 31, 45)}
    with use_scheduler(SetupScheduler(3)):
        session = StepSession(lambda rows: evaluate(frames[rows], incremental=True, options=OPTIONS[1],
                                                    dtype=dtype), reuse_preparation=True)
        for rows in frames:
            session.advance(rows)
            assert_exact(session.result, evaluate(frames[rows], incremental=False, options=OPTIONS[1], dtype=dtype))
    assert {"atr_5", "adx_4"} <= session._expression_cache.report["extended"]
