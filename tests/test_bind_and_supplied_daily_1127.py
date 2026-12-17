"""DataValueFile binding and supplied Daily lookups keep the old grid and lookup results (W4.6 speedups, 11-27)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from photontest import realtest_execution as rx

D6, D7 = pd.Timestamp("2025-01-06"), pd.Timestamp("2025-01-07")


def _bind(tmp_path, rows, csv, tags="#DataValueFile"):
    path = tmp_path / "dvf.csv"
    path.write_text("Date,Symbol,x\n" + csv)
    frame = pd.DataFrame({"O": 1.0, "H": 1.0, "L": 1.0, "C": 1.0, "V": 1.0},
                         index=pd.MultiIndex.from_tuples(rows, names=["date", "symbol"]))
    out, _ = rx._bind_data_value_files(frame, tmp_path / "script.rts", {},
                                       data_items=[("DataValueFile", "dvf.csv"), ("x", tags)])
    return out["x"].tolist()


def test_a_row_without_a_symbol_never_takes_another_symbols_value(tmp_path):
    # (D7, A) has no bar, so A's D7 value has no slot; the symbol-less D7 row must not take it.
    assert np.isnan(_bind(tmp_path, [(D6, "A"), (D7, None)], "2025-01-07,A,42\n")).all()
    assert _bind(tmp_path, [(D6, "A"), (D7, None)], "2025-01-06,A,41\n2025-01-07,A,42\n")[0] == 41.0


def test_a_row_without_a_symbol_pads_as_its_own_column(tmp_path):
    with pytest.warns(UserWarning, match="no value for nan"):
        values = _bind(tmp_path, [(D6, "A"), (D7, None)], "2025-01-06,A,41\n", "#DataValueFile #DVFPad")
    assert values == [41.0, 0.0]


def test_a_row_without_a_date_is_the_date_grid_error(tmp_path):
    with pytest.raises(ValueError, match="date grid must be unique, increasing and non-null"):
        _bind(tmp_path, [(D6, "A"), (pd.NaT, "A")], "2025-01-06,A,41\n")


def test_repeated_rows_are_refused(tmp_path):
    with pytest.raises(ValueError, match="non-unique"):
        _bind(tmp_path, [(D6, "A"), (D6, "A")], "2025-01-06,A,41\n")


def _supplied(daily, strategies):
    pytest.importorskip("photon_rust_core")
    from photontest.engine.core import corpus
    from photontest.engine.rust import sessions

    _, frame, options, _ = corpus.coarse_case(0, "open")
    prepared = sessions.prepare(frame, strategies, {**options, "tf_data": {"1d": daily}})
    return [item["supplied"] for clock in prepared.clocks for item in sessions._clock_unique_plans(clock)
            if "supplied" in item]


def _case():
    from photontest.engine.core import corpus

    strategies, _, options, _ = corpus.coarse_case(0, "open")
    return strategies, options["tf_data"]["1d"]


def test_integer_daily_symbols_find_their_days_like_text_ones():
    strategies, daily = _case()
    base = _supplied(daily, strategies)
    numbered = daily.rename(index={"D00": 7}, level="symbol")
    numbered.attrs = dict(daily.attrs)
    renamed = [dataclasses.replace(st, symbols=["7" if s == "D00" else s for s in st.symbols]) for st in strategies]
    supplied = _supplied(numbered, renamed)
    assert supplied == base
    assert any(row[0] is not None for rows in supplied for row in rows)


def test_a_daily_source_without_volume_has_missing_volume():
    strategies, daily = _case()
    base = _supplied(daily, strategies)
    no_volume = daily.drop(columns="V")
    no_volume.attrs = dict(daily.attrs)
    supplied = _supplied(no_volume, strategies)
    assert [[row[:4] for row in rows] for rows in supplied] == [[row[:4] for row in rows] for rows in base]
    matched = [row for rows in supplied for row in rows if row[0] is not None]
    # R6 (Rust review 1203): a missing supplied value is written as null (JSON has no NaN); Rust reads it as NaN.
    assert matched and all(row[4] is None for row in matched)


def test_long_form_daily_columns_read_like_the_cache():
    strategies, daily = _case()
    base = _supplied(daily, strategies)
    long_form = daily.rename(columns={"O": "Open", "H": "High", "L": "Low", "C": "Close", "V": "Volume"})
    long_form.attrs = dict(daily.attrs)
    assert _supplied(long_form, strategies) == base
