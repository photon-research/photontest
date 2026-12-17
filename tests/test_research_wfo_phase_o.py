from __future__ import annotations

from photontest.research.walk_forward import bar_count_window_bounds


def test_wfo_windows_have_strict_train_test_boundaries_and_disjoint_oos() -> None:
    windows = bar_count_window_bounds(24, 8, 4, 4, anchored=True)
    assert windows
    previous_oos = None
    for (is_lo, is_hi), (oos_lo, oos_hi) in windows:
        assert is_lo <= is_hi < oos_lo <= oos_hi
        if previous_oos is not None:
            assert previous_oos < oos_lo
        previous_oos = oos_hi


def test_rolling_wfo_does_not_look_into_the_current_test_block() -> None:
    windows = bar_count_window_bounds(20, 6, 3, 2, anchored=False)
    assert windows[0] == ((0, 5), (6, 8))
    for (is_lo, is_hi), (oos_lo, oos_hi) in windows:
        assert is_hi < oos_lo
        assert oos_hi - oos_lo + 1 == 3
