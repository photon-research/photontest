"""Row 60 (plan 543): selector snapshots on Rust from run.py's own arguments, compared with the Python loop.

The snapshots are Python's (selectors.build_selector_snapshots) on both cores; the Rust glue now passes run.py's
market, session boundary and feature-provider identity, and the providers' outputs among the matrices (run.py builds
the snapshots from mats0 after the providers ran). A selector alias is a matrix read in any field on both cores
(bind_selector_aliases rewrites every expression field). Start-labelled bars, other markets ([PY] raises a KeyError
building a crypto selector), other clocks and Data definitions stay refused."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from photontest.selectors import normalize_selector_spec

pytest.importorskip("photon_rust_core")

SYMBOLS = ("AAA", "BBB", "CCC")
PROVIDER = "tests.feature_provider_helpers:build_quality_provider"
EQUITY = dict(timeframe="5m", bar_label="close", time_index_guard="off")


def _frame(stamps):
    k = np.arange(len(stamps))
    frames = []
    for i, symbol in enumerate(SYMBOLS):
        close = 100 + 4 * np.sin(k * .37 * (i + 1) + i) + .05 * k
        frames.append(pd.DataFrame({"date": stamps, "symbol": symbol, "O": close - .2, "H": close + .5,
                                    "L": close - .5, "C": close, "V": 1000. + k}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _equity_frame():
    days = pd.bdate_range("2024-01-02", periods=5)
    return _frame(pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=35 + 5 * i) for d in days for i in range(12)]))


def _strategy(freeze, score="C", **fields):
    contract = normalize_selector_spec(
        dict(freeze_time=freeze, universe="is_in_universe", eligible="V > 0", score=score, top_n=1),
        scope_id="strategy::selected", scope_kind="strategy", path="selector",
    ).to_dict()
    spec = dict(name="Selected", side="long", entry_setup="SelectedToday", exit_rule="BarsHeld >= 2",
                qty_type="shares", quantity=10, max_positions=1)
    return AdvancedStrategy(**{**spec, **fields}, _selector_contract=contract)


def _matches(strategy, frame, options):
    results = {core: run_backtest(strategy, frame, 100_000., {**options, "liquidate_on_end": True, "core": core})
               for core in ("python", "rust_only")}
    assert results["rust_only"]["core_path"] == "rust"
    assert results["python"]["trades"]
    report = compare_results(results["python"], results["rust_only"], kind="case")
    assert report.passed, report.text()


CASES = {
    "provider_output_score": lambda: (_strategy("09:45", score="quality_gate"), _equity_frame(),
                                      {**EQUITY, "feature_providers": [PROVIDER]}),
    "alias_in_exit_rule": lambda: (_strategy("09:45", exit_rule="BarsHeld >= 1 and SelectionScore > 100"),
                                   _equity_frame(), EQUITY),
    "alias_in_entry_limit": lambda: (_strategy("09:45", entry_limit="SelectionScore + 1"), _equity_frame(), EQUITY),
    "alias_without_prev_bar": lambda: (_strategy("09:45"), _equity_frame(),
                                       {**EQUITY, "use_prev_bar_for_entries": False}),
}


@pytest.mark.parametrize("case", list(CASES))
def test_selector_runs_match_python(case):
    _matches(*CASES[case]())


@pytest.mark.parametrize("options,match", [
    ({**EQUITY, "bar_label": "start"}, "completed-bar labels"),
    ({**EQUITY, "market": "crypto"}, "intraday equity clock"),
    # a Data item's clock needs the source bar size declared (source_clock: else the ValueError on both cores)
    ({**EQUITY, "flexdata_timeframe": "5m", "data_definitions": {"X": {"expression": "C", "bar_size": "5m"}}},
     "Data definitions"),
])
def test_selector_shapes_still_refused(options, match):
    with pytest.raises(RustFallbackRefused, match=match):
        run_backtest(_strategy("09:45"), _equity_frame(), 100_000., {**options, "core": "rust_only"})
