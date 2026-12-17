"""R8: every walk-forward surface must derive its windows from one owner.

Three modules needed bar-count windows, and the loop existed three times with identical
arithmetic down to the variable names — so an off-by-one could disagree between the research
core and the GUI while each looked correct in isolation. The arithmetic now lives in
`photontest.research.walk_forward.bar_count_window_bounds`; these tests prove the projections
agree with it and that the surface-level behaviour differences were preserved on purpose.

They deliberately do NOT test that the three *products* behave alike. True WFO, fixed-
parameter OOS validation and post-hoc stability analysis are different things; only the
window boundaries are shared.
"""
from __future__ import annotations

import pytest

from photontest.research.walk_forward import (
    _bar_count_windows,
    bar_count_window_bounds,
)

pd_wf = pytest.importorskip(
    "photondesk.services.walk_forward",
    reason="PhotonDesk backend not importable in this environment",
)

DATES = [f"2021-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(120)]


# Cover anchored and rolling, overlapping and non-overlapping, and a clamped final window.
CASES = [
    (60, 20, None),
    (60, 20, 10),
    (30, 10, 10),
    (40, 15, 25),
    (100, 19, 19),  # only one full block fits; trailing bars go unused
]


@pytest.mark.parametrize("is_bars,oos_bars,step", CASES)
@pytest.mark.parametrize("anchored", [True, False])
def test_index_list_projection_matches_the_bounds_owner(
    is_bars: int, oos_bars: int, step: int | None, anchored: bool
) -> None:
    """`_bar_count_windows` must be exactly the materialization of the bounds."""
    bounds = bar_count_window_bounds(
        len(DATES), is_bars, oos_bars, step, anchored=anchored
    )
    lists = _bar_count_windows(len(DATES), is_bars, oos_bars, step, anchored)

    assert len(lists) == len(bounds)
    for (is_pos, oos_pos), ((is_lo, is_hi), (oos_lo, oos_hi)) in zip(lists, bounds):
        assert is_pos == list(range(is_lo, is_hi + 1))
        assert oos_pos == list(range(oos_lo, oos_hi + 1))


@pytest.mark.parametrize("is_bars,oos_bars,step", CASES)
@pytest.mark.parametrize("anchored", [True, False])
def test_windows_from_spec_matches_the_bounds_owner(
    is_bars: int, oos_bars: int, step: int | None, anchored: bool
) -> None:
    bounds = bar_count_window_bounds(
        len(DATES), is_bars, oos_bars, step, anchored=anchored
    )
    gui = pd_wf.windows_from_spec(DATES, is_bars, oos_bars, step, anchored)

    assert len(gui) == len(bounds)
    for row, (is_idx, oos_idx) in zip(gui, bounds):
        assert tuple(row["is_idx"]) == is_idx
        assert tuple(row["oos_idx"]) == oos_idx


@pytest.mark.parametrize("is_bars,oos_bars,step", [(60, 20, 20), (30, 10, 10), (40, 15, 25)])
def test_compute_windows_matches_the_bounds_owner_and_stays_rolling(
    is_bars: int, oos_bars: int, step: int
) -> None:
    """`compute_windows` projects the same bounds into date strings, always rolling."""
    bounds = bar_count_window_bounds(len(DATES), is_bars, oos_bars, step, anchored=False)
    gui = pd_wf.compute_windows(DATES, is_bars, oos_bars, step)

    assert len(gui) == len(bounds)
    for i, (row, ((is_lo, is_hi), (oos_lo, oos_hi))) in enumerate(zip(gui, bounds)):
        assert row["window_number"] == i + 1
        assert row["is_start"] == DATES[is_lo]
        assert row["is_end"] == DATES[is_hi]
        assert row["oos_start"] == DATES[oos_lo]
        assert row["oos_end"] == DATES[oos_hi]
        assert row["oos_start_idx"] == oos_lo
        assert row["oos_end_idx"] == oos_hi
        # Rolling, not anchored: IS start advances with the window.
        assert is_lo == i * step


def test_only_complete_oos_blocks_are_emitted_and_trailing_bars_are_unused() -> None:
    """The real contract, which my first version of this test got wrong.

    It was named "clamped final window" and asserted only that bounds stay inside the
    timeline — which is trivially true. There is no clamping: the loop admits an offset only
    when the FULL oos block fits, so a partial trailing window is never produced. With
    120 bars, is=100, oos=19 exactly one window (0..99, 100..118) is emitted and bar 119 is
    simply unused. The old `min(..., total-1)` implied otherwise and could never fire.
    """
    bounds = bar_count_window_bounds(len(DATES), 100, 19, 19, anchored=False)

    assert bounds == [((0, 99), (100, 118))]
    _is, (oos_lo, oos_hi) = bounds[-1]
    assert oos_hi - oos_lo + 1 == 19, "final OOS block is not full width"
    assert oos_hi < len(DATES) - 1, "fixture no longer leaves a trailing unused bar"

    # Every block, in every configuration, is exactly oos_bars wide.
    for is_bars, oos_bars, step in CASES:
        for _is, (lo, hi) in bar_count_window_bounds(
            len(DATES), is_bars, oos_bars, step, anchored=False
        ):
            assert hi - lo + 1 == oos_bars, "a partial OOS block was emitted"
            assert hi < len(DATES)


def test_bounds_match_an_independently_computed_expectation() -> None:
    """An oracle the implementation cannot satisfy by being self-consistently wrong.

    The projection tests compare each surface against `bar_count_window_bounds`, which
    catches an adapter that maps the bounds badly but not arithmetic that is uniformly
    wrong. These expectations are worked out by hand from the definition: rolling IS starts
    at `i * step` and spans `in_sample_bars`; the OOS block follows immediately and spans
    `oos_bars`.
    """
    # 20 bars, is=5, oos=3, step=3 -> offsets 0,3,6,9,12 while 0+5+3<=20 ... 12+5+3=20 ok.
    assert bar_count_window_bounds(20, 5, 3, 3, anchored=False) == [
        ((0, 4), (5, 7)),
        ((3, 7), (8, 10)),
        ((6, 10), (11, 13)),
        ((9, 13), (14, 16)),
        ((12, 16), (17, 19)),
    ]
    # Anchored: IS always starts at 0 and grows; OOS blocks are identical to the above.
    assert bar_count_window_bounds(20, 5, 3, 3, anchored=True) == [
        ((0, 4), (5, 7)),
        ((0, 7), (8, 10)),
        ((0, 10), (11, 13)),
        ((0, 13), (14, 16)),
        ((0, 16), (17, 19)),
    ]
    # Overlapping OOS: step smaller than oos_bars.
    assert bar_count_window_bounds(14, 4, 4, 2, anchored=False) == [
        ((0, 3), (4, 7)),
        ((2, 5), (6, 9)),
        ((4, 7), (8, 11)),
        ((6, 9), (10, 13)),
    ]


def test_step_bars_zero_is_rejected_rather_than_silently_defaulted() -> None:
    """`0` is falsy, so `if step_bars` treated it as "unset" and used oos_bars instead.

    The guard below it could therefore never see a zero, and a caller asking for a
    nonsensical step got quietly working non-overlapping windows.
    """
    with pytest.raises(ValueError, match="step_bars must be >= 1"):
        bar_count_window_bounds(len(DATES), 60, 20, 0, anchored=False)

    with pytest.raises(ValueError, match="step_bars must be >= 1"):
        bar_count_window_bounds(len(DATES), 60, 20, -1, anchored=False)


# ------------------------------------------------- preserved surface differences


def test_core_raises_where_the_gui_surfaces_return_empty() -> None:
    """The behaviour difference is deliberate and must stay at the boundary.

    The core raises on a too-short timeline; both GUI bridges have always returned `[]`, and
    callers depend on that. Unifying it would have been a silent API break dressed up as
    consolidation.
    """
    short = DATES[:10]

    with pytest.raises(ValueError, match="need >="):
        bar_count_window_bounds(len(short), 60, 20, None, anchored=False)

    assert pd_wf.windows_from_spec(short, 60, 20) == []
    assert pd_wf.compute_windows(short, 60, 20, 20) == []


@pytest.mark.parametrize("bad", [(0, 20), (60, 0), (-1, 20)])
def test_non_positive_counts_raise_in_core_and_return_empty_in_the_gui(bad) -> None:
    is_bars, oos_bars = bad

    with pytest.raises(ValueError):
        bar_count_window_bounds(len(DATES), is_bars, oos_bars, None, anchored=False)

    assert pd_wf.windows_from_spec(DATES, is_bars, oos_bars) == []
    assert pd_wf.compute_windows(DATES, is_bars, oos_bars, 20) == []


def test_step_bars_defaults_to_non_overlapping_oos() -> None:
    """`step_bars=None` must mean "step by oos_bars", i.e. OOS blocks that do not overlap."""
    default = bar_count_window_bounds(len(DATES), 60, 20, None, anchored=False)
    explicit = bar_count_window_bounds(len(DATES), 60, 20, 20, anchored=False)

    assert default == explicit
    prev_hi = -1
    for _is, (oos_lo, oos_hi) in default:
        assert oos_lo > prev_hi, "OOS blocks overlap under the default step"
        prev_hi = oos_hi


def test_the_fifty_window_cap_is_gui_policy_not_window_math() -> None:
    """`compute_windows` caps at 50; the core does not. The cap must survive R8."""
    with pytest.raises(ValueError, match="Too many windows"):
        pd_wf.compute_windows(DATES, 10, 1, 1)

    # The core happily produces more than 50 — the cap is a GUI concern.
    assert len(bar_count_window_bounds(len(DATES), 10, 1, 1, anchored=False)) > 50


def test_anchored_must_be_stated_explicitly() -> None:
    """`anchored` deliberately has no default, and must not regain one.

    This module disagrees with itself about which mode is normal — `walk_forward_optimize`
    defaults `anchored=True`, as does PhotonDesk's `windows_from_spec` — so a default here
    would hand some future caller rolling windows where the surrounding convention is
    anchored. The two modes produce materially different in-sample windows, which is exactly
    the kind of difference that is invisible until a result is wrong.
    """
    import inspect

    param = inspect.signature(bar_count_window_bounds).parameters["anchored"]
    assert param.default is inspect.Parameter.empty, (
        "anchored regained a default; state it at every call site instead"
    )
    assert param.kind is inspect.Parameter.KEYWORD_ONLY, (
        "anchored must stay keyword-only so call sites read unambiguously"
    )
