"""A Photon bar index must never be reported where a date is expected.

The defect this pins was found by an adversarial review of a reconciliation finding. The
match table put Photon's raw bar index (`2356`) in `exit_date_pt` next to RealTest's
`2026-06-11` in `exit_date_rt`. Read side by side, that looked like Photon holding six
weeks past the oracle boundary. Mapping the index gives `2026-06-13` — a one-day
difference. The wrong reading became the stated mechanism in a document.

Three separate diagnostic scripts had each grown their own `_map_bar_index_dates`
workaround, which is the signal that the builder, not its callers, should resolve this.
"""

from __future__ import annotations

import pandas as pd
import pytest

from photontest.realtest_evaluation import (
    _map_bar_index_or_date,
    build_trade_match_table_with_pt_dates,
)


@pytest.fixture
def dates() -> pd.DatetimeIndex:
    return pd.to_datetime(["2026-06-09", "2026-06-10", "2026-06-11", "2026-06-12", "2026-06-13"])


def test_bar_index_resolves_to_its_date(dates: pd.DatetimeIndex) -> None:
    got = _map_bar_index_or_date(pd.Series([0, 2, 4]), dates)
    assert list(got) == list(pd.to_datetime(["2026-06-09", "2026-06-11", "2026-06-13"]))


def test_timestamps_pass_through_unharmed(dates: pd.DatetimeIndex) -> None:
    """A date string must not be mistaken for an index, nor silently dropped."""
    got = _map_bar_index_or_date(pd.Series(["2026-06-10", "2026-06-12"]), dates)
    assert list(got) == list(pd.to_datetime(["2026-06-10", "2026-06-12"]))


def test_mixed_column_resolves_both_kinds(dates: pd.DatetimeIndex) -> None:
    """The real match table carries both: RealTest dates and Photon indices."""
    got = _map_bar_index_or_date(pd.Series([1, "2026-06-13"]), dates)
    assert list(got) == list(pd.to_datetime(["2026-06-10", "2026-06-13"]))


def test_out_of_range_index_is_not_silently_wrapped(dates: pd.DatetimeIndex) -> None:
    """Better NaT than a plausible wrong date; 99 must not become the last bar."""
    assert pd.isna(_map_bar_index_or_date(pd.Series([99]), dates).iloc[0])


def test_no_dates_available_still_parses_timestamps() -> None:
    got = _map_bar_index_or_date(pd.Series(["2026-06-10"]), None)
    assert got.iloc[0] == pd.Timestamp("2026-06-10")


def _trades(exit_value: object, *, entry: object) -> pd.DataFrame:
    return pd.DataFrame(
        [{"strategy": "S", "symbol": "AAA", "entry_date": entry, "exit_date": exit_value, "pnl": 1.0}]
    )


def test_match_table_emits_a_resolved_exit_date(dates: pd.DatetimeIndex) -> None:
    """The fix: the reviewer's confusion is impossible to repeat from the table alone."""
    table = build_trade_match_table_with_pt_dates(
        _trades("2026-06-11", entry="2026-06-09"),
        _trades(4, entry=0),
        pt_dates=dates,
    )
    assert table["match_side"].tolist() == ["both"]
    row = table.iloc[0]
    assert row["exit_date_pt_mapped"] == pd.Timestamp("2026-06-13")
    assert row["entry_date_pt_mapped"] == pd.Timestamp("2026-06-09")
    # One bar of divergence, which is the true finding — not six weeks.
    assert (row["exit_date_pt_mapped"] - pd.Timestamp(row["exit_date_rt"])).days == 2


def test_raw_columns_are_preserved_for_existing_consumers(dates: pd.DatetimeIndex) -> None:
    """`pnl_component_attribution` reads `exit_date_pt` as a number. Do not break it."""
    table = build_trade_match_table_with_pt_dates(
        _trades("2026-06-11", entry="2026-06-09"),
        _trades(4, entry=0),
        pt_dates=dates,
    )
    assert pd.to_numeric(table["exit_date_pt"], errors="coerce").iloc[0] == 4


def test_entry_keying_is_unchanged_by_the_refactor(dates: pd.DatetimeIndex) -> None:
    """The mapper was extracted from inline code; matching must behave identically."""
    matched = build_trade_match_table_with_pt_dates(
        _trades("2026-06-11", entry="2026-06-10"),
        _trades(4, entry=1),
        pt_dates=dates,
    )
    assert matched["match_side"].tolist() == ["both"], "same entry bar must still match"

    unmatched = build_trade_match_table_with_pt_dates(
        _trades("2026-06-11", entry="2026-06-10"),
        _trades(4, entry=3),
        pt_dates=dates,
    )
    assert sorted(unmatched["match_side"]) == ["pt_only", "rt_only"]


def test_mapping_without_pt_dates_does_not_invent_dates() -> None:
    """With no index available a bar number must stay unresolved, not become epoch."""
    table = build_trade_match_table_with_pt_dates(
        _trades("2026-06-11", entry="2026-06-09"),
        _trades(4, entry="2026-06-09"),
        pt_dates=None,
    )
    assert pd.isna(table.iloc[0]["exit_date_pt_mapped"])


# --- defects found by an adversarial phase review of the fix itself ---------------
#
# Both of these were introduced by the normalisation change above, which is the useful
# lesson: a fix for a reporting defect created a worse matching defect and a silent
# regression on ordinary input.


def test_unresolvable_keys_do_not_join_to_each_other(dates: pd.DatetimeIndex) -> None:
    """The Cartesian fail-open.

    pandas joins NaT to NaT. Once unresolvable bar indices mapped to NaT instead of a
    distinct epoch timestamp, two unresolvable RealTest entries met two unresolvable Photon
    entries and produced FOUR confident `both` rows. That corrupts the presence counts a
    reconciliation gate is built on — strictly worse than the wrong-date reporting bug this
    normalisation was added to fix.
    """
    bad_rt = pd.DataFrame(
        [
            {"strategy": "S", "symbol": "AAA", "entry_date": 900, "exit_date": 901, "pnl": 1.0},
            {"strategy": "S", "symbol": "AAA", "entry_date": 901, "exit_date": 902, "pnl": 2.0},
        ]
    )
    bad_pt = pd.DataFrame(
        [
            {"strategy": "S", "symbol": "AAA", "entry_date": 950, "exit_date": 951, "pnl": 3.0},
            {"strategy": "S", "symbol": "AAA", "entry_date": 951, "exit_date": 952, "pnl": 4.0},
        ]
    )
    table = build_trade_match_table_with_pt_dates(bad_rt, bad_pt, pt_dates=dates)
    counts = table["match_side"].value_counts().to_dict()
    assert counts.get("both", 0) == 0, "unresolvable entry keys must never match"
    assert counts == {"rt_only": 2, "pt_only": 2}


def test_resolvable_rows_still_match_alongside_unresolvable_ones(dates: pd.DatetimeIndex) -> None:
    """Holding bad rows out of the join must not cost the good rows their match."""
    rt = pd.DataFrame(
        [
            {"strategy": "S", "symbol": "AAA", "entry_date": 900, "exit_date": 901, "pnl": 1.0},
            {"strategy": "S", "symbol": "BBB", "entry_date": "2026-06-10", "exit_date": "2026-06-11", "pnl": 9.0},
        ]
    )
    pt = pd.DataFrame(
        [
            {"strategy": "S", "symbol": "AAA", "entry_date": 950, "exit_date": 951, "pnl": 3.0},
            {"strategy": "S", "symbol": "BBB", "entry_date": 1, "exit_date": 2, "pnl": 9.0},
        ]
    )
    table = build_trade_match_table_with_pt_dates(rt, pt, pt_dates=dates)
    assert table["match_side"].value_counts().to_dict() == {"both": 1, "rt_only": 1, "pt_only": 1}
    matched = table[table["match_side"] == "both"].iloc[0]
    assert matched["symbol"] == "BBB"


def test_datetime_columns_are_not_read_as_bar_indices() -> None:
    """The silent regression on ordinary input.

    `pd.to_numeric` on a datetime64 column SUCCEEDS, returning epoch nanoseconds. So a real
    timestamp looked like an enormous out-of-range bar number and became NaT — which then
    fed the Cartesian defect above. Timestamp-typed columns must bypass the numeric branch
    entirely.
    """
    stamps = pd.Series(pd.to_datetime(["2024-01-02", "2024-01-03"]))
    got = _map_bar_index_or_date(stamps, pd.DatetimeIndex(pd.to_datetime(["2020-01-01"])))
    assert list(got) == list(stamps), "a datetime column must pass through unchanged"


def test_timestamp_typed_tradelists_still_match() -> None:
    """End-to-end form of the regression, which is how the suite actually caught it."""
    rows = pd.DataFrame(
        [
            {
                "strategy": "S",
                "symbol": "BTC",
                "entry_date": pd.Timestamp("2024-01-02"),
                "exit_date": pd.Timestamp("2024-01-03"),
                "pnl": 10.0,
            }
        ]
    )
    table = build_trade_match_table_with_pt_dates(rows, rows.copy(), pt_dates=None)
    assert table["match_side"].tolist() == ["both"]
