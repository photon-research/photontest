"""A non-nanosecond datetime index (pandas 3 builds microseconds) gives the same trades and dates on Rust as on
Python; the Rust glue converts every timestamp to nanoseconds before its millisecond grid."""
from __future__ import annotations

import pytest

from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from tests.engine_corpus import CORPUS, result_items


def _with_unit(frame, unit):
    out = frame.copy()
    out.index = out.index.set_levels(out.index.levels[0].as_unit(unit), level=0)
    out.attrs.update(frame.attrs)
    return out


@pytest.mark.parametrize("unit", ["us", "ms", "s"])
@pytest.mark.parametrize("case", CORPUS, ids=lambda case: case.name)
def test_datetime_index_unit_keeps_rust_dates(case, unit):
    strategies, frame, options = case.build()
    reference = result_items(run_backtest(strategies, frame, case.initial_capital, {**options, "core": "rust"}))
    if any(row.get("core_path") != "rust" for row in reference):
        pytest.skip("this case runs on Python")
    strategies, frame, options = case.build()
    if frame.index.levels[0].as_unit(unit).as_unit("ns").equals(frame.index.levels[0]) is False:
        pytest.skip(f"the dates do not fit {unit}")
    got = result_items(run_backtest(strategies, _with_unit(frame, unit), case.initial_capital,
                                    {**options, "core": "rust"}))
    assert [row.get("core_path") for row in got] == ["rust"] * len(got)
    report = compare_results(reference, got, kind="case", exact=True)
    assert report.passed, report
