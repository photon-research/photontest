"""Structural complexity regression for named-clock preparation."""
from pathlib import Path


def test_named_clock_aggregates_source_rows_before_emitting_periods():
    source = (Path(__file__).parents[1] / "rust_core/src/data.rs").read_text()
    method = source.split("pub fn prepare_named", 1)[1].split("\n    }\n}", 1)[0]

    source_row_pass = method.find("for i in 0..self.base.len()")
    period_output = method.find("for k in 0..plan.ends.len()")
    assert source_row_pass >= 0, "named aggregation should visit source rows in one pass"
    assert period_output > source_row_pass, "source rows should be accumulated before output periods"
    assert method.count("for i in 0..self.base.len()") == 1, "do not rescan the full base history per period"
    assert "(0..self.base.len()).filter" not in method, "do not collect owner rows by rescanning history per period"
