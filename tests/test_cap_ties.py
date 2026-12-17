"""Wave E E1: an entry that lands exactly on an exposure cap passes (Rust session agreement 2026-11-16).

Sizing and the caps both read the decision-close equity, so N entries of weight w against a cap of N x w tie in
real numbers and the float sum decides by its last bits. A cap
blocks only beyond its own magnitude times 1e-9 (``cap_breached_above`` / ``cap_breached_below``), on the Python
loop and the Numba core alike.
"""
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from tests.test_step_inputs import _simulate, _digest

# 0.1 * 77777 / 7.3 shares at 7.3 three times sums a hair above 0.3 * 77777: the third entry used to be refused.
CAPITAL, PRICE, N, WEIGHT = 77777.0, 7.3, 3, 0.1


def _frame():
    symbols = [f"S{k}" for k in range(N)]
    index = pd.MultiIndex.from_product([pd.date_range("2025-01-06", periods=4), symbols], names=["date", "symbol"])
    frame = pd.DataFrame({"O": PRICE, "H": PRICE, "L": PRICE, "C": PRICE, "V": 1e9}, index=index)
    frame["entry"] = frame.index.get_level_values(0) == frame.index.get_level_values(0)[0]
    return frame


def _entries(side, options):
    strategy = AdvancedStrategy("S", side, "entry", "0", quantity=WEIGHT, qty_type="percent")
    strategy.max_positions = N
    strategy.entry_time = "next_open"
    base = {"use_prev_bar_for_entries": False, "liquidate_on_end": True, "exposure_mode": "weight",
            "qty_round_step": 0}
    _, loop, _ = _simulate([strategy], _frame(), dict(base, **options, bar_core="off"), CAPITAL)
    _, core, _ = _simulate([strategy], _frame(), dict(base, **options, bar_core="auto"), CAPITAL)
    assert core.core_path == "core"
    assert _digest(core) == _digest(loop)
    return len(loop.trades[0])


def _group(**caps):
    return {"stats_groups": {"G": {"strategies": ["S"], **caps}}}


CAPS = [
    ("long", {"max_long_net_exposure": .3}),
    ("long", {"max_gross_exposure": .3}),
    ("long", {"max_net_exposure": .3}),
    ("short", {"max_short_net_exposure": .3}),
    ("short", {"min_net_exposure": -.3}),
    ("long", _group(max_long_exposure=.3)),
    ("long", _group(max_gross_exposure=.3)),
    ("long", _group(max_net_exposure=.3)),
    ("short", _group(max_short_exposure=.3)),
    ("short", _group(min_net_exposure=-.3)),
]
DOLLARS = 23333.1  # 0.3 * 77777: the dollar caps tie the same way
DOLLAR_CAPS = [
    ("long", {"max_long_invested": DOLLARS}),
    ("short", {"max_short_invested": DOLLARS}),
    ("long", {"max_invested": DOLLARS}),
    ("long", {"exposure_groups": [{"strategies": [0], "max_gross": DOLLARS}]}),
    ("short", {"exposure_groups": [{"strategies": [0], "max_net": DOLLARS}]}),
    ("long", _group(max_long_invested=DOLLARS)),
    ("short", _group(max_invested=DOLLARS)),
]


@pytest.mark.parametrize("side,caps", CAPS)
def test_n_entries_of_weight_w_fill_a_cap_of_n_w_realtest_allocator(side, caps):
    assert _entries(side, dict(caps, allocator_mode="realtest")) == N


@pytest.mark.parametrize("side,caps", DOLLAR_CAPS)
def test_n_entries_land_exactly_on_a_dollar_cap_realtest_allocator(side, caps):
    assert _entries(side, dict(caps, allocator_mode="realtest")) == N


@pytest.mark.parametrize("side,caps", DOLLAR_CAPS[:5])
def test_n_entries_land_exactly_on_a_dollar_cap_at_the_fill_gate(side, caps):
    assert _entries(side, dict(caps)) == N


@pytest.mark.parametrize("side,caps", CAPS[:5])
def test_n_entries_of_weight_w_fill_a_cap_of_n_w_at_the_fill_gate(side, caps):
    # The Python selectors check the account caps when each fill commits (exposure_caps_breached / _expo_reason).
    assert _entries(side, dict(caps)) == N


def _scaled(caps, factor):
    if "stats_groups" in caps:
        group = caps["stats_groups"]["G"]
        return _group(**{k: v * factor for k, v in group.items() if k != "strategies"})
    return {k: v * factor for k, v in caps.items()}


@pytest.mark.parametrize("side,caps", CAPS)
def test_a_real_excess_is_still_refused(side, caps):
    # A cap a millionth tighter than the tie is breached by far more than the 1e-9 tolerance.
    assert _entries(side, dict(_scaled(caps, 1 - 1e-6), allocator_mode="realtest")) == N - 1
