"""The program diff must never report a row later than the first real change."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.program_diff import digest_program, first_changed_row, row_hashes
from photontest.engine.types import ScheduledRows


def test_row_hashes_follow_raw_bytes_per_row() -> None:
    a = np.arange(12.0).reshape(4, 3)
    b = a.copy()
    b[2, 1] = -0.0 if b[2, 1] == 0.0 else np.nextafter(b[2, 1], np.inf)
    ha, hb = row_hashes(a), row_hashes(b)
    assert ha.shape == (4,)
    assert np.flatnonzero(ha != hb).tolist() == [2]
    assert not np.array_equal(row_hashes(np.array([[0.0]])), row_hashes(np.array([[-0.0]])))
    assert not np.array_equal(row_hashes(np.array([[np.nan]])), row_hashes(np.array([[np.inf]])))
    assert not np.array_equal(row_hashes(a), row_hashes(a.astype(np.float32)))


def test_row_hashes_on_bar_axis_one_and_broadcast_views() -> None:
    planes = np.zeros((3, 5, 2))
    changed = planes.copy()
    changed[1, 4, 0] = 1.0
    assert np.flatnonzero(row_hashes(planes, axis=1) != row_hashes(changed, axis=1)).tolist() == [4]
    broadcast = np.broadcast_to(np.float64(np.nan), (3, 1000, 7))
    assert np.array_equal(
        row_hashes(broadcast, axis=1), row_hashes(np.full((3, 1000, 7), np.nan), axis=1)
    )
    odd = np.ones((6, 3), dtype=np.bool_)
    assert row_hashes(odd).shape == (6,)


def _matrices(rows: int, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(size=(rows, 3)), axis=0)
    return {
        "O": close.copy(),
        "H": close + 1.0,
        "L": close - 1.0,
        "C": close,
        "V": np.full_like(close, 1e6),
        "signal": rng.random((rows, 3)) > 0.5,
        "score": close / 10.0,
    }


def _program(matrices: dict[str, np.ndarray]):
    strategy = AdvancedStrategy(
        name="A",
        side="long",
        entry_setup="signal",
        setup_score="score",
        exit_rule="false",
        max_positions=2,
        qty_type="shares",
        quantity=1.0,
    )
    rows = len(matrices["C"])
    portfolio = compile_portfolio(
        [strategy], matrices, options={"use_prev_bar_for_entries": False}, initial_capital=1e4
    )
    portfolio.bar_dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    portfolio.symbols = ["X", "Y", "Z"]
    return portfolio


def test_append_only_reports_the_old_length() -> None:
    full = _matrices(40)
    old = digest_program(_program({k: v[:30] for k, v in full.items()}))
    new = digest_program(_program({k: v[:31] for k, v in full.items()}))
    assert first_changed_row(old, new) == (30, None)


def test_changed_row_is_found_in_prepared_and_compiled_fields() -> None:
    full = _matrices(40)
    old = digest_program(_program({k: v[:30] for k, v in full.items()}))
    revised = {k: v[:31].copy() for k, v in full.items()}
    revised["score"][17, 1] += 1.0
    row, field = first_changed_row(old, digest_program(_program(revised)))
    assert row == 17
    assert field is not None


def test_shared_array_is_hashed_once_per_digest_and_rechecked_next_time(monkeypatch):
    from photontest.engine import program_diff as module

    program = _program(_matrices(20))
    close = program.matrices["C"]
    program.matrices["same_close"] = close
    calls = []
    original = module.row_hashes
    def observed(values, axis=0):
        if values is close:
            calls.append(axis)
        return original(values, axis)
    monkeypatch.setattr(module, "row_hashes", observed)
    before = module.digest_program(program)
    assert calls == [0]
    np.testing.assert_array_equal(before.rows["matrices[C]"], original(close))
    np.testing.assert_array_equal(before.rows["matrices[same_close]"], original(close))
    close[6, 1] = np.nextafter(close[6, 1], np.inf)
    after = module.digest_program(program)
    assert calls == [0, 0]
    assert module.first_changed_row(before, after)[0] == 6


def test_scalar_changes_force_row_zero() -> None:
    full = _matrices(20)
    old = _program(full)
    new = _program(full)
    new.strategies[0].bars_per_year = 123.0
    assert first_changed_row(digest_program(old), digest_program(new)) == (
        0,
        "strategies[0].bars_per_year",
    )


def test_row_valued_fields_use_the_smallest_changed_row() -> None:
    full = _matrices(20)
    old, new = _program(full), _program(full)
    old.rt_source_settlement_rows = np.array([[-1, 12, 5]], dtype=np.int32)
    new.rt_source_settlement_rows = np.array([[-1, 14, 5]], dtype=np.int32)
    assert first_changed_row(digest_program(old), digest_program(new))[0] == 12
    new.rt_source_settlement_rows = np.array([[9, 12, 5]], dtype=np.int32)
    assert first_changed_row(digest_program(old), digest_program(new))[0] == 9
    new.rt_source_settlement_rows = np.array([[-1, 12, -1]], dtype=np.int32)
    assert first_changed_row(digest_program(old), digest_program(new))[0] == 5


def test_scheduled_rows_compare_logical_bars() -> None:
    from photontest.engine.program_diff import ProgramDigest, _add_bar_value

    def scheduled(values: np.ndarray, bar_to_row: np.ndarray) -> ScheduledRows:
        missing = np.full(values.shape[1], np.nan)
        return ScheduledRows(values, bar_to_row.astype(np.int32), missing)

    base = scheduled(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([-1, 0, -1, 1]))
    same = scheduled(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), np.array([-1, 0, -1, 1, 2]))
    moved = scheduled(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([-1, -1, 0, 1, -1]))
    digests = []
    for value, bars in ((base, 4), (same, 5), (moved, 5)):
        d = ProgramDigest(n_bars=bars)
        _add_bar_value(d, "x", value)
        digests.append(d)
    assert first_changed_row(digests[0], digests[1]) == (4, None)
    assert first_changed_row(digests[0], digests[2]) == (1, "x")


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.bool_, np.int8])
def test_row_hashes_handle_common_dtypes(dtype) -> None:
    values = (np.arange(35) % 3).reshape(7, 5).astype(dtype)
    changed = values.copy()
    changed[6, 4] = 2 if dtype is not np.bool_ else not changed[6, 4]
    assert np.flatnonzero(row_hashes(values) != row_hashes(changed)).tolist() == [6]


def test_a_bar_opening_a_new_period_changes_no_earlier_plan_row() -> None:
    from photontest.engine.program_diff import ProgramDigest, _add_plan
    from photontest.engine.strategy_clock import build_interval_clock_plan

    starts = pd.date_range("2024-01-02 00:00", periods=25, freq="h")
    days = pd.to_datetime(["2024-01-02", "2024-01-03"])

    def digest(bars: int, periods: int) -> ProgramDigest:
        plan = build_interval_clock_plan(
            starts[:bars], starts[:bars] + pd.Timedelta(hours=1),
            days[:periods], days[:periods] + pd.Timedelta(days=1), "1d", 365.0,
        )
        out = ProgramDigest(n_bars=bars)
        _add_plan(out, "plan", plan)
        return out, plan

    (old, old_plan), (new, new_plan) = digest(24, 1), digest(25, 2)
    # the new day's first bar leaves its period incomplete, which flips the summaries
    assert old_plan.diagnostics != new_plan.diagnostics
    assert old_plan.trailing_incomplete != new_plan.trailing_incomplete
    # only the last old row changes: its decision now executes on the new bar
    assert first_changed_row(old, new) == (23, "plan.next_execution_row")
