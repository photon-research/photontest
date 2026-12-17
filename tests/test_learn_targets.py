"""Learn targets (``photontest/learn/targets.py``): the closed target parser, exact labels for each target kind,
membership, dated delistings against unknown endings and halts, prefix invariance and the test-end cut."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from photontest.learn import targets  # call targets.test_end_stop; importing the name would collect it as a test
from photontest.learn.targets import Labels, Target, labels, parse_target
from tests import learn_fixtures as lf

nan = np.nan


def _labels(text: str, O, C, member=None, dates=None, symbols=None, meta=None, context=None) -> Labels:
    O, C = np.asarray(O, dtype=np.float64), np.asarray(C, dtype=np.float64)
    dates = pd.bdate_range("2024-01-02", periods=len(C)) if dates is None else dates
    symbols = [f"S{j}" for j in range(C.shape[1])] if symbols is None else symbols
    member = np.isfinite(C) if member is None else member
    return labels(parse_target(text, context), O, C, member, dates, symbols, meta)


def _panel_labels(text: str, panel: lf.Panel) -> Labels:
    return labels(parse_target(text), panel.O, panel.C, panel.member, panel.dates, panel.symbols, panel.meta)


# --- the parser ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, kind, n, k, binary, canonical", [
    ("FwdRet(5)", "fwdret_open", 5, 6, False, "FwdRet(5)"),
    ("fwdret( 5 )", "fwdret_open", 5, 6, False, "FwdRet(5)"),
    ("FwdRet(5, Close)", "fwdret_close", 5, 5, False, "FwdRet(5, Close)"),
    ("FwdRet(5, C)", "fwdret_close", 5, 5, False, "FwdRet(5, Close)"),
    ("fwdret(3,close)", "fwdret_close", 3, 3, False, "FwdRet(3, Close)"),
    ("FwdVol(20)", "fwdvol", 20, 20, False, "FwdVol(20)"),
    ("FwdVol(2)", "fwdvol", 2, 2, False, "FwdVol(2)"),
    ("#PercentRank FwdRet(5)", "rank", 5, 6, False, "#PercentRank FwdRet(5)"),
    ("#PercentRank(FwdRet(5))", "rank", 5, 6, False, "#PercentRank FwdRet(5)"),
    ("#rtpctrank(FwdRet(5))", "rank", 5, 6, False, "#PercentRank FwdRet(5)"),
    ("FwdRet(5) > 0", "binary", 5, 6, True, "FwdRet(5) > 0"),
    ("FwdRet(5) = 0", "binary", 5, 6, True, "FwdRet(5) = 0"),
    ("FwdRet(5) <> 0", "binary", 5, 6, True, "FwdRet(5) <> 0"),
    ("0.01 <= FwdRet(1, Close)", "binary", 1, 1, True, "0.01 <= FwdRet(1, Close)"),
    ("FwdRet(5) > 0 and FwdRet(10, Close) < -0.02", "binary", 10, 10, True,
     "FwdRet(5) > 0 and FwdRet(10, Close) < -0.02"),
    ("not (FwdRet(3) >= 1e-3) or FwdRet(2, C) > 0", "binary", 3, 4, True,
     "not (FwdRet(3) >= 0.001) or FwdRet(2, Close) > 0"),
    ("FwdRet(5) > 0 and (FwdRet(3) > 0 or FwdRet(2) < 0)", "binary", 5, 6, True,
     "FwdRet(5) > 0 and (FwdRet(3) > 0 or FwdRet(2) < 0)"),
    ("FwdRet(5, Close) > 0 and FwdRet(4) > 0", "binary", 5, 5, True, "FwdRet(5, Close) > 0 and FwdRet(4) > 0"),
    ("(FwdRet(3) > 0 or FwdRet(2) < 0) and not (FwdRet(1) = 0)", "binary", 3, 4, True,
     "(FwdRet(3) > 0 or FwdRet(2) < 0) and not (FwdRet(1) = 0)"),
])
def test_allowed_targets_parse_to_kind_horizon_completion_and_canonical_text(text, kind, n, k, binary, canonical):
    target = parse_target(text)
    assert target == Target(kind=kind, n=n, k=k, binary=binary, canonical=canonical, text=text)
    again = parse_target(target.canonical)
    assert (again.kind, again.n, again.k, again.binary, again.canonical) == (kind, n, k, binary, canonical)


def test_parameters_fill_horizons_and_thresholds_case_insensitively():
    context = {"HOLD": 5, "thr": 0.01, "Wide": 10.0}
    target = parse_target("FwdRet(Hold) > Thr and FwdRet(wide, Close) > -THR", context)
    assert target.canonical == "FwdRet(5) > 0.01 and FwdRet(10, Close) > -0.01"
    assert (target.kind, target.n, target.k) == ("binary", 10, 10)
    assert target.text == "FwdRet(Hold) > Thr and FwdRet(wide, Close) > -THR"
    assert parse_target("FwdVol(hold)", context).canonical == "FwdVol(5)"
    assert parse_target("#PercentRank FwdRet(HOLD)", context).k == 6


@pytest.mark.parametrize("text, context, problem", [
    ("FwdVol(1)", None, "at least 2"),
    ("FwdVol(N)", {"n": 1}, "at least 2"),
    ("FwdRet(0)", None, "at least 1"),
    ("FwdRet(-1)", None, "at least 1"),
    ("FwdRet(2.5)", None, "whole number"),
    ("FwdRet(N)", {"n": 2.5}, "whole number"),
    ("FwdRet(N)", None, "N is not a Parameters name"),
    ("FwdRet(5) > Thr", None, "Thr is not a Parameters name"),
    ("FwdRet(5) > Thr", {"thr": "high"}, "Parameter Thr is not a number"),
    ("FwdRet(5) > C", None, "C is not a Parameters name"),
    ("FwdRet(5, O)", None, "Close"),
    ("FwdRet(5, Close, 1)", None, "FwdRet takes"),
    ("FwdVol(5, Close)", None, "FwdVol takes"),
    ("FwdRet(5)[1]", None, "not an allowed target"),
    ("FwdRet(5) * 2", None, "not an allowed target"),
    ("MA(FwdRet(5), 10)", None, "not an allowed target"),
    ("C / O - 1", None, "not an allowed target"),
    ("#Rank FwdRet(5)", None, "not an allowed target"),
    ("#PercentRank FwdRet(5, Close)", None, "#PercentRank reads FwdRet(n)"),
    ("#PercentRank FwdRet(5) > 50", None, "compares FwdRet"),
    ("FwdVol(20) > 0.02", None, "compares FwdRet"),
    ("FwdRet(5) > FwdRet(3)", None, "compares FwdRet"),
    ("FwdRet(5) > 0.1 + 0.2", None, "a number or a Parameters name"),
    ("FwdRet(5) > 0 and FwdRet(3)", None, "joins comparisons"),
    ("FwdRet(5) > 0 && FwdRet(3) > 0", None, "cannot be read"),
    ("not FwdRet(5) > 0", None, "cannot be read"),
    ("", None, "empty"),
])
def test_other_targets_are_refused_listing_the_allowed_forms(text, context, problem):
    with pytest.raises(ValueError) as excinfo:
        parse_target(text, context)
    message = str(excinfo.value)
    assert problem in message
    assert "FwdRet(n, Close)" in message and "#PercentRank FwdRet(n)" in message and "FwdVol(n)" in message


# --- exact labels on a hand panel ------------------------------------------------------------------------------------

# Three symbols, seven rows. S1 has no bar on row 3 (so no open and no close there).
HAND_O = [[10, 20, 40], [11, 20, 40], [12, 22, 44], [9, nan, 40], [10, 21, 42], [12, 20, 45], [15, 25, 50]]
HAND_C = [[10.5, 20, 41], [11.5, 19, 42], [11, 23, 43], [9.5, nan, 40], [11, 20, 44], [13, 21, 46], [14, 24, 48]]


def _vol2(c0, c1, c2):
    """std (ddof 1) of two log returns a and b is |a - b| / sqrt(2)."""
    return abs(math.log(c1 / c0) - math.log(c2 / c1)) / math.sqrt(2)


def test_open_to_open_return_labels_on_the_hand_panel():
    out = _labels("FwdRet(2)", HAND_O, HAND_C)
    expected = [[9 / 11 - 1, nan, 40 / 40 - 1],         # S1: its open on row 3 is missing
                [10 / 12 - 1, 21 / 22 - 1, 42 / 44 - 1],
                [12 / 9 - 1, nan, 45 / 40 - 1],         # S1: buys at the missing open
                [15 / 10 - 1, nan, 50 / 42 - 1],        # S1: no bar on the signal row, so not a member
                [nan] * 3, [nan] * 3, [nan] * 3]        # complete after the last row (k = 3)
    np.testing.assert_allclose(out.y, expected, rtol=0, atol=1e-15)
    assert out.y.dtype == np.float64 and out.k == 3
    assert out.counts == {"labels": 9, "missing": 2, "pending": 9, "delisting_valued": 0, "unknown_ending": 0,
                          "rows_below_5": 0}


def test_close_to_close_return_labels_on_the_hand_panel():
    out = _labels("FwdRet(2, Close)", HAND_O, HAND_C)
    expected = [[11 / 10.5 - 1, 23 / 20 - 1, 43 / 41 - 1],
                [9.5 / 11.5 - 1, nan, 40 / 42 - 1],
                [11 / 11 - 1, 20 / 23 - 1, 44 / 43 - 1],
                [13 / 9.5 - 1, nan, 46 / 40 - 1],
                [14 / 11 - 1, 24 / 20 - 1, 48 / 44 - 1],
                [nan] * 3, [nan] * 3]
    np.testing.assert_allclose(out.y, expected, rtol=0, atol=1e-15)
    assert out.k == 2 and out.counts["labels"] == 13 and out.counts["missing"] == 1 and out.counts["pending"] == 6


def test_forward_volatility_labels_and_a_missing_close_in_the_window():
    out = _labels("FwdVol(2)", HAND_O, HAND_C)
    c = np.asarray(HAND_C, dtype=np.float64)
    expected = np.full((7, 3), nan)
    for t in range(5):
        for j in range(3):
            if np.isfinite(c[t:t + 3, j]).all():
                expected[t, j] = _vol2(*c[t:t + 3, j])
    assert np.isnan(expected[1:4, 1]).all() and np.isfinite(expected[[0, 4], 1]).all()
    np.testing.assert_allclose(out.y, expected, rtol=1e-12, atol=0)
    assert out.k == 2


def test_rank_needs_five_symbols_with_a_label():
    out = _labels("#PercentRank FwdRet(2)", HAND_O, HAND_C)
    assert np.isnan(out.y).all()
    assert out.k == 3
    assert out.counts["rows_below_5"] == 4 and out.counts["labels"] == 0 and out.counts["missing"] == 11


def test_yes_no_label_is_missing_when_any_part_is_missing():
    out = _labels("FwdRet(2) > 0 or FwdRet(1, Close) < 0", HAND_O, HAND_C)
    expected = [[0, nan, 0],   # S1: FwdRet(2) is missing; FwdRet(1, Close) < 0 is true, the label is still missing
                [1, 0, 0],
                [1, nan, 1],
                [1, nan, 1],
                [nan] * 3, [nan] * 3, [nan] * 3]
    np.testing.assert_array_equal(out.y, np.asarray(expected, dtype=np.float64))
    assert out.k == 3 and out.counts["labels"] == 9
    unequal = _labels("not (FwdRet(2) <> 0)", HAND_O, HAND_C).y   # a missing value is unequal to 0 in NumPy
    np.testing.assert_array_equal(unequal[:4], [[0, nan, 1], [0, 0, 0], [0, nan, 0], [0, nan, 0]])


def test_rank_is_the_average_tie_percent_rank_among_members_with_a_label():
    values = [0.1, 0.2, 0.2, -0.1, 0.0, 0.2]
    O = np.array([[100.0] * 6, [100.0] * 6, [100.0 * (1 + v) for v in values]])
    C = O.copy()
    out = _labels("#PercentRank FwdRet(1)", O, C)
    # ascending ranks 3, 5, 5, 1, 2, 5 (ties share 4, 5, 6); 100 * (rank - 1) / (6 - 1)
    np.testing.assert_allclose(out.y[0], [40.0, 80.0, 80.0, 0.0, 20.0, 80.0], rtol=0, atol=1e-12)
    assert np.isnan(out.y[1:]).all()
    member = np.isfinite(C)
    member[0, 1] = False
    out = _labels("#PercentRank FwdRet(1)", O, C, member=member)
    np.testing.assert_allclose(out.y[0], [50.0, nan, 87.5, 0.0, 25.0, 87.5], rtol=0, atol=1e-12)
    member[0, 0] = False
    out = _labels("#PercentRank FwdRet(1)", O, C, member=member)
    assert np.isnan(out.y).all() and out.counts["rows_below_5"] == 1


def test_rank_without_ties_matches_the_script_percent_rank_and_ties_differ_on_purpose():
    from photontest.engine.library import compute_cross_sectional

    symbols = ["S0", "S1", "S2", "S3", "S4", "S5"]
    returns = np.array([0.03, -0.02, 0.05, 0.01, -0.04, 0.02])
    O = np.array([[10.0] * 6, [10.0] * 6, 10.0 * (1 + returns)])
    out = _labels("#PercentRank FwdRet(1)", O, O.copy(), symbols=symbols)
    np.testing.assert_allclose(out.y[0], [80.0, 20.0, 100.0, 40.0, 0.0, 60.0], rtol=0, atol=1e-12)
    script = compute_cross_sectional("#rtpctrank", O[2] / O[1] - 1, symbols=symbols)
    np.testing.assert_allclose(out.y[0], script, rtol=0, atol=1e-12)
    tied = np.array([0.1, 0.2, 0.2, -0.1, 0.0, 0.2])
    script = compute_cross_sectional("#rtpctrank", tied, symbols=symbols)   # the script breaks ties by symbol
    assert len(set(script[[1, 2, 5]])) == 3


def test_labels_exist_only_for_members_on_the_signal_bar():
    member = np.isfinite(np.asarray(HAND_C))
    member[1, 0] = False
    for text in ("FwdRet(2)", "FwdRet(2, Close)", "FwdVol(2)", "FwdRet(2) > 0"):
        plain, masked = _labels(text, HAND_O, HAND_C), _labels(text, HAND_O, HAND_C, member=member)
        assert np.isfinite(plain.y[1, 0]) and np.isnan(masked.y[1, 0])
        np.testing.assert_array_equal(np.where(member, plain.y, nan), masked.y)


def test_mismatched_shapes_are_refused():
    target = parse_target("FwdRet(1)")
    O = np.ones((4, 2))
    with pytest.raises(ValueError, match="shape"):
        labels(target, O, np.ones((4, 3)), np.ones((4, 2), bool), pd.bdate_range("2024-01-02", periods=4), ["A", "B"])
    with pytest.raises(ValueError, match="dates"):
        labels(target, O, O, np.ones((4, 2), bool), pd.bdate_range("2024-01-02", periods=3), ["A", "B"])
    with pytest.raises(ValueError, match="symbols"):
        labels(target, O, O, np.ones((4, 2), bool), pd.bdate_range("2024-01-02", periods=4), ["A"])
    with pytest.raises(ValueError, match="member"):
        labels(target, O, O, np.ones((4, 2)), pd.bdate_range("2024-01-02", periods=4), ["A", "B"])


def test_a_panel_shorter_than_the_horizon_has_only_pending_labels():
    out = _labels("FwdRet(5)", np.ones((3, 2)), np.ones((3, 2)))
    assert np.isnan(out.y).all() and out.counts["pending"] == 6 and out.counts["labels"] == 0
    out = _labels("FwdVol(5)", np.ones((3, 2)), np.ones((3, 2)))
    assert np.isnan(out.y).all() and out.counts["pending"] == 6


# --- endings: a dated delisting, an unknown ending, a halt that resumes ----------------------------------------------

ENDINGS = ["AAA", "DEL", "END", "HLT"]


def _ending_panel(meta=None):
    """Eight rows. DEL and END have their last bar on row 4; HLT has no bars on rows 3 and 4 and resumes on row 5."""
    rows = np.arange(8, dtype=np.float64)[:, None]
    O = (10.0 + rows) * np.array([1.0, 2.0, 3.0, 4.0])
    C = (10.5 + rows) * np.array([1.0, 2.0, 3.0, 4.0])
    for j in (1, 2):
        O[5:, j] = C[5:, j] = nan
    O[3:5, 3] = C[3:5, 3] = nan
    dates = pd.bdate_range("2024-01-02", periods=8)
    if meta is None:
        meta = {"DEL": {"delist_date": dates[4].strftime("%Y-%m-%d"), "delisting_source": "test"}}
    return O, C, dates, meta


def test_a_dated_delisting_values_the_label_at_the_last_close_and_other_endings_stay_missing():
    O, C, dates, meta = _ending_panel()
    out = _labels("FwdRet(2)", O, C, dates=dates, symbols=ENDINGS, meta=meta)
    # DEL (last bar 4, dated): rows 2 and 3 buy at the next open and settle at the close of row 4
    np.testing.assert_allclose(out.y[:5, 1], [26 / 22 - 1, 28 / 24 - 1, 29 / 26 - 1, 29 / 28 - 1, nan],
                               rtol=0, atol=1e-15)
    # END (last bar 4, no dated delisting): the same rows have no label
    np.testing.assert_allclose(out.y[:5, 2], [39 / 33 - 1, 42 / 36 - 1, nan, nan, nan], rtol=0, atol=1e-15)
    # HLT (no bars on rows 3-4, resumes on 5): rows that need an open in the halt have no label, and the bar
    # before the halt is not an ending
    np.testing.assert_allclose(out.y[:5, 3], [nan, nan, nan, nan, nan])
    assert np.isfinite(out.y[:5, 0]).all()
    assert out.counts["delisting_valued"] == 2 and out.counts["unknown_ending"] == 2


def test_a_dated_delisting_values_close_returns_but_not_volatility():
    O, C, dates, meta = _ending_panel()
    close = _labels("FwdRet(2, Close)", O, C, dates=dates, symbols=ENDINGS, meta=meta)
    np.testing.assert_allclose(close.y[:5, 1], [25 / 21 - 1, 27 / 23 - 1, 29 / 25 - 1, 29 / 27 - 1, nan],
                               rtol=0, atol=1e-15)
    assert np.isnan(close.y[3, 2]) and close.counts["delisting_valued"] == 1 and close.counts["unknown_ending"] == 1
    vol = _labels("FwdVol(2)", O, C, dates=dates, symbols=ENDINGS, meta=meta)
    assert np.isfinite(vol.y[2, 1]) and np.isnan(vol.y[3, 1]) and vol.counts["delisting_valued"] == 0
    assert vol.counts["unknown_ending"] == 1


def test_delisting_values_reach_ranks_and_yes_no_labels():
    O, C, dates, meta = _ending_panel()
    yes_no = _labels("FwdRet(2) > 0.1", O, C, dates=dates, symbols=ENDINGS, meta=meta)
    np.testing.assert_array_equal(yes_no.y[:5, 1], [1.0, 1.0, 1.0, 0.0, nan])
    assert yes_no.counts["delisting_valued"] == 2
    more = np.array([1.01, 0.99, 1.02])   # three more complete symbols: rows 2 and 3 then rank 6 members
    wide, wide_c = np.concatenate([O, O[:, :1] * more], axis=1), np.concatenate([C, C[:, :1] * more], axis=1)
    rank = _labels("#PercentRank FwdRet(2)", wide, wide_c, dates=dates, symbols=[*ENDINGS, "BBB", "CCC", "DDD"],
                   meta=meta)
    assert np.isfinite(rank.y[2, 1]) and np.isfinite(rank.y[3, 1]) and rank.counts["delisting_valued"] == 2


@pytest.mark.parametrize("meta", [
    {"DEL": {"DelistDate": "2024-01-08"}},
    {"DEL": {"delist_date": "2024-01-08 16:00:00"}},
])
def test_the_delisting_day_may_be_a_timestamp_or_the_delist_date_spelling(meta):
    O, C, dates, _ = _ending_panel()
    assert dates[4] == pd.Timestamp("2024-01-08")
    out = _labels("FwdRet(2)", O, C, dates=dates, symbols=ENDINGS, meta=meta)
    assert out.counts["delisting_valued"] == 2


@pytest.mark.parametrize("meta", [{}, {"DEL": {"delist_date": "2024-01-09"}}, {"DEL": {"delist_date": ""}}])
def test_a_delisting_on_another_day_or_without_a_date_is_an_unknown_ending(meta):
    O, C, dates, _ = _ending_panel()
    out = _labels("FwdRet(2)", O, C, dates=dates, symbols=ENDINGS, meta=meta)
    assert np.isnan(out.y[2:4, 1]).all()
    assert out.counts["delisting_valued"] == 0 and out.counts["unknown_ending"] == 4


def test_a_delisting_dated_on_the_last_row_is_not_an_ending():
    O, C, dates, _ = _ending_panel()
    meta = {"AAA": {"delist_date": dates[-1].strftime("%Y-%m-%d")}}
    out = _labels("FwdRet(2)", O, C, dates=dates, symbols=ENDINGS, meta=meta)
    np.testing.assert_array_equal(np.isfinite(out.y[:, 0]), np.arange(8) < 5)
    assert out.counts["delisting_valued"] == 0


def test_delisting_days_compare_in_the_panel_timezone():
    O, C, _, _ = _ending_panel()
    dates = pd.date_range("2024-01-02 15:00", periods=8, freq="B", tz="America/New_York")
    meta = {"DEL": {"delist_date": dates[4].strftime("%Y-%m-%d")}}
    out = _labels("FwdRet(2)", O, C, dates=dates, symbols=ENDINGS, meta=meta)
    assert out.counts["delisting_valued"] == 2


DAY_SYMBOLS = ["AAA", "DEL", "BBB", "CCC", "DDD", "EEE"]


def _intraday_delisting(later_print: bool):
    """Hourly bars from 09:00 to 14:00 on two days. DEL is delisted on day one: bars at 09:00 and 10:00, none at 11:00
    and 12:00, and with ``later_print`` one more bar at 13:00; no bars after that."""
    day = pd.date_range("2024-03-05 09:00", periods=6, freq="h")
    dates = day.append(day + pd.Timedelta(days=1))
    rows = np.arange(len(dates), dtype=np.float64)[:, None]
    O = (10.0 + rows) * np.array([1.0, 2.0, 1.1, 0.9, 1.2, 0.8])
    C = O * np.array([1.01, 1.01, 0.99, 1.02, 0.98, 1.0])
    O[2:, 1] = C[2:, 1] = nan
    if later_print:
        O[4, 1], C[4, 1] = 30.0, 30.3
    return O, C, dates, {"DEL": {"delist_date": "2024-03-05"}}


@pytest.mark.parametrize("text", ["FwdRet(1)", "FwdRet(2)", "FwdRet(1, Close)", "#PercentRank FwdRet(1)",
                                  "FwdRet(2) > 0 and FwdRet(1, Close) > 0"])
@pytest.mark.parametrize("later_print", [False, True])
def test_a_label_complete_on_the_delisting_day_does_not_change_with_a_later_print_that_day(text, later_print):
    O, C, dates, meta = _intraday_delisting(later_print)
    full = _labels(text, O, C, dates=dates, symbols=DAY_SYMBOLS, meta=meta)
    for stop in range(1, len(dates) + 1):
        cut = _labels(text, O[:stop], C[:stop], dates=dates[:stop], symbols=DAY_SYMBOLS, meta=meta)
        done = np.arange(stop) + full.k <= stop - 1
        np.testing.assert_array_equal(cut.y[done], full.y[:stop][done], err_msg=f"panel of {stop} rows")
        assert np.isnan(cut.y[~done]).all()


def test_a_delisting_values_only_labels_that_complete_after_the_delisting_day():
    O, C, dates, meta = _intraday_delisting(later_print=True)
    # Data through 12:00: DEL's last bar is at 10:00, but the 09:00 label completes at 11:00 on the delisting day,
    # when a later print that day could still come (it does, at 13:00), so it has no label.
    cut = _labels("FwdRet(1)", O[:4], C[:4], dates=dates[:4], symbols=DAY_SYMBOLS, meta=meta)
    assert np.isnan(cut.y[0, 1]) and cut.counts["delisting_valued"] == 0
    # When DEL really ends at 10:00: FwdRet(4) from 09:00 would complete at 14:00, still on the delisting day, so it
    # has no label; FwdRet(5) completes on the next day's first bar and settles at the 10:00 close.
    O, C, dates, meta = _intraday_delisting(later_print=False)
    four = _labels("FwdRet(4)", O, C, dates=dates, symbols=DAY_SYMBOLS, meta=meta)
    assert np.isnan(four.y[0, 1]) and four.counts["delisting_valued"] == 0
    five = _labels("FwdRet(5)", O, C, dates=dates, symbols=DAY_SYMBOLS, meta=meta)
    assert five.y[0, 1] == C[1, 1] / O[1, 1] - 1 and five.counts["delisting_valued"] == 1
    for out in (four, five):
        assert out.counts["labels"] + out.counts["missing"] + out.counts["pending"] == int(np.isfinite(C).sum())


# --- the shared fixtures: counts, prefix invariance, planted edge ----------------------------------------------------

TARGETS = ["FwdRet(5)", "FwdRet(5, Close)", "FwdVol(5)", "#PercentRank FwdRet(5)",
           "FwdRet(5) > 0 and FwdRet(2, Close) > -0.01", "not (FwdRet(3) > 0)"]


@pytest.mark.parametrize("text", TARGETS)
def test_every_member_cell_is_a_label_missing_or_pending(text):
    panel = lf.awkward()
    out = _panel_labels(text, panel)
    counts = out.counts
    assert counts["labels"] + counts["missing"] + counts["pending"] == int(panel.member.sum())
    assert counts["labels"] == int(np.isfinite(out.y).sum())
    assert counts["pending"] == int(panel.member[len(panel.dates) - out.k:].sum())
    assert counts["unknown_ending"] > 0
    assert (counts["delisting_valued"] > 0) == ("FwdVol" not in text)


@pytest.mark.parametrize("text", TARGETS)
def test_labels_complete_by_a_row_do_not_change_when_later_rows_change_or_go(text):
    panel = lf.awkward()
    full = _panel_labels(text, panel)
    k = full.k
    delisting = panel.events["delisting"][1]
    moved = False
    for T in (delisting - 1, delisting, delisting + 2, delisting + k + 3, len(panel.dates) - 2):
        done = np.arange(len(panel.dates)) + k <= T
        changed = _panel_labels(text, lf.future_changed(panel, T))
        cut = _panel_labels(text, panel.cut(T + 1))
        np.testing.assert_array_equal(changed.y[done], full.y[done])
        np.testing.assert_array_equal(cut.y[done[:T + 1]], full.y[done])
        assert np.isnan(cut.y[~done[:T + 1]]).all()
        moved |= not np.array_equal(changed.y, full.y, equal_nan=True)
    assert moved  # the changed prices did reach later labels


def test_the_prefix_check_covers_delisting_valued_labels():
    panel = lf.awkward()
    out = _panel_labels("FwdRet(5)", panel)
    j, last = panel.events["delisting"]
    assert np.isfinite(out.y[last - 5:last, j]).all()
    assert np.isnan(_panel_labels("FwdRet(5)", lf.unknown_ending(lf.awkward(), j, last)).y[last - 5:last, j]).all()


def test_fixture_events_leave_the_expected_bars_missing():
    panel = lf.awkward(days=320)
    j, first = panel.events["late"]
    assert np.isnan(panel.C[:first, j]).all() and np.isfinite(panel.C[first:, j]).all()
    j, row = panel.events["missing_open"]
    assert np.flatnonzero(np.isnan(panel.O[:, j])).tolist() == [row]
    j, start, stop = panel.events["halt"]
    assert np.flatnonzero(np.isnan(panel.C[:, j])).tolist() == list(range(start, stop))
    j, last = panel.events["delisting"]
    assert np.isnan(panel.C[last + 1:, j]).all() and np.isfinite(panel.C[last, j])
    assert panel.meta[panel.symbols[j]]["delist_date"] == panel.dates[last].strftime("%Y-%m-%d")
    j, last = panel.events["unknown_ending"]
    assert np.isnan(panel.C[last + 1:, j]).all() and panel.symbols[j] not in panel.meta
    assert panel.options()["instrument_metadata_by_symbol"] == panel.meta
    assert np.isfinite(panel.C).any(axis=1).all()


def test_fixture_frames_are_valid_bars_and_repeat_by_seed():
    from photontest.data_validation import validate_ohlcv_matrices

    panel = lf.awkward()
    validate_ohlcv_matrices(panel.O, panel.H, panel.L, panel.C, panel.V)
    frame = panel.frame(Edge=panel.feature)
    assert list(frame.columns) == ["O", "H", "L", "C", "V", "Edge"]
    assert len(frame) == int(np.isfinite(panel.C).sum())
    assert frame.index.names == ["date", "symbol"]
    row = frame.loc[(panel.dates[10], panel.symbols[0])]
    assert row["C"] == panel.C[10, 0] and row["Edge"] == pytest.approx(row["C"] / row["O"] - 1)
    pd.testing.assert_frame_equal(lf.awkward().frame(), frame.drop(columns="Edge"))
    assert not np.array_equal(lf.awkward(seed=2).C, panel.C, equal_nan=True)
    changed = lf.future_changed(panel, 100)
    validate_ohlcv_matrices(changed.O, changed.H, changed.L, changed.C, changed.V)
    np.testing.assert_array_equal(changed.C[:101], panel.C[:101])
    assert not np.allclose(changed.C[101:], panel.C[101:], equal_nan=True)


def _mean_rank_correlation(feature, y):
    from scipy.stats import spearmanr

    values = []
    for t in range(len(y)):
        ok = np.isfinite(feature[t]) & np.isfinite(y[t])
        if ok.sum() >= 5:
            values.append(spearmanr(feature[t, ok], y[t, ok])[0])
    return float(np.mean(values))


def test_the_planted_edge_shows_and_the_walk_without_one_does_not():
    pytest.importorskip("scipy")
    for seed in (1, 2):
        edge, plain = lf.planted_edge(seed=seed), lf.no_edge(seed=seed)
        assert _mean_rank_correlation(edge.feature, _panel_labels("FwdRet(5)", edge).y) > 0.1
        assert abs(_mean_rank_correlation(plain.feature, _panel_labels("FwdRet(5)", plain).y)) < 0.05


# --- the test-end cut ------------------------------------------------------------------------------------------------

INTRADAY = pd.to_datetime(["2024-01-02 09:30:00", "2024-01-02 10:30:00", "2024-01-03 09:30:00",
                           "2024-01-03 10:30:00", "2024-01-04 09:30:00"])


@pytest.mark.parametrize("options, stop", [
    ({"analysis_end": "2024-01-03"}, 4),              # a date-only end covers the whole day
    ({"analysis_end": "2024-01-03 09:30:00"}, 3),     # a timestamp end is inclusive
    ({"analysis_end": pd.Timestamp("2024-01-03")}, 2),
    ({"end_date": "2024-01-03"}, 4),
    ({"analysis_end": "2024-01-02", "end_date": "2024-01-04"}, 2),
    ({"analysis_start": "2024-01-03"}, 5),
    ({}, 5),
    (None, 5),
    ({"analysis_end": "2023-12-29"}, 0),
])
def test_test_end_stop_follows_the_period_rule(options, stop):
    assert targets.test_end_stop(INTRADAY, options) == stop
    assert targets.test_end_stop(INTRADAY.tz_localize("America/New_York"), options) == stop


def test_test_end_stop_on_an_empty_grid():
    assert targets.test_end_stop(pd.DatetimeIndex([]), {"analysis_end": "2024-01-03"}) == 0


@pytest.mark.parametrize("tz", [None, "America/New_York"])
@pytest.mark.parametrize("end", ["2024-01-03", "2024-01-03 09:30:00", "2024-01-02 10:30", "2024-01-05"])
@pytest.mark.parametrize("key", ["analysis_end", "end_date"])
def test_test_end_stop_matches_the_column_cut(monkeypatch, tz, end, key):
    from photontest.columns import TRUSTED_COLUMN_MODULES_ENV, Column
    from photontest.feature_providers import (
        compute_feature_providers,
        load_feature_providers,
        normalize_feature_provider_specs,
    )

    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "tests.columns_fixtures")
    dates = INTRADAY if tz is None else INTRADAY.tz_localize(tz)
    close = np.array([[10.0, 20.0], [11.0, 19.0], [12.0, 21.0], [11.0, 22.0], [13.0, 20.0]])
    mats = {"O": close * 0.99, "H": close * 1.01, "L": close * 0.98, "C": close, "V": np.full(close.shape, 1e3)}
    cache = SimpleNamespace(all_dates=dates, symbols=["AAA", "BBB"])
    loaded = load_feature_providers(normalize_feature_provider_specs(
        {"feature_providers": [Column("tests.columns_fixtures:up_day", alias="Up", causal_check="off")]}),
        engine_mode="backtest")
    outputs, _ = compute_feature_providers(loaded, cache, mats, engine_mode="backtest", options={key: end})
    shown = np.isfinite(outputs["Up"]).any(axis=1)
    assert targets.test_end_stop(dates, {key: end}) == int(shown.sum())
    assert not shown[int(shown.sum()):].any()
