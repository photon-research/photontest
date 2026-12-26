"""Row 51 (plan 543): input data shapes the Python engine accepts run on Rust with the same values.

[PY] SharedDataCache.from_df stores a bool or text input column as 0/1 or as the codes 1..n of its sorted labels
(shared_cache.encode_categorical_column, which the Rust glue now calls too), numbers in an object column as numbers; `in_universe` and `universe` are plain
data columns; run.py's frame boundary (_normalize_df_for_cache) renames (Date, Ticker)-style levels and long OHLCV
names; a BarNum / bar_num column is run.py's ValueError on both cores. A partial `is_in_universe` mask stays refused
(the core's universe is a finite close; [PY] gates entries, latency fills and spills on the mask)."""
from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused

pytest.importorskip("photon_rust_core")

SYMBOLS = ("AAA", "BBB", "CCC", "DDD")


def _frame(rows=60):
    rng = np.random.default_rng(51)
    dates = pd.bdate_range("2024-01-02", periods=rows)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (rows, len(SYMBOLS))), axis=0))
    index = pd.MultiIndex.from_product([dates, SYMBOLS], names=["date", "symbol"])
    close = close.ravel()
    open_ = close * (1 + rng.normal(0, .003, close.size))
    # a valid bar: the high and low hold both the open and the close
    return pd.DataFrame(dict(O=open_, H=np.maximum(open_, close) * 1.01, L=np.minimum(open_, close) * 0.99,
                             C=close, V=1e6), index=index)


def _per_symbol(frame, values):
    return frame.index.get_level_values("symbol").map(dict(zip(SYMBOLS, values)))


def _strategy(entry_setup):
    return AdvancedStrategy(name="Shapes", side="long", entry_setup=entry_setup, exit_rule="BarsHeld >= 2",
                            qty_type="percent", quantity=0.2, max_positions=3)


def _matches(frame, entry_setup, options=None):
    results = {core: run_backtest(_strategy(entry_setup), frame, 100_000., {**(options or {}), "core": core})
               for core in ("python", "rust_only")}
    assert results["rust_only"]["core_path"] == "rust"
    assert results["python"]["trades"]
    report = compare_results(results["python"], results["rust_only"], kind="case")
    assert report.passed, report.text()
    return results["python"]


def _sector(frame):
    frame["Sector"] = _per_symbol(frame, ["Tech", "Energy", "Tech", "Banks"]).astype(object)
    return frame


def _flag(frame):
    up = (frame.C > frame.C.groupby(level="symbol").shift(1)).to_numpy()
    flag = np.where(up, True, False).astype(object)
    flag[::7] = None
    frame["Flag"] = flag
    return frame


def _mixed(frame):
    # text and numbers in one column: [PY] codes the sorted labels "10" < "9" < "n/a"
    frame["Mixed"] = _per_symbol(frame, [9, "n/a", 10, 9]).astype(object)
    return frame


def _plain_universe(name):
    def build(frame):
        frame[name] = (np.arange(len(frame)) % 3 != 0).astype(float)
        return frame
    return build


CASES = {
    "text_codes": (_sector, "C > C[1] and Sector >= 2"),  # Banks 1, Energy 2, Tech 3
    "text_codes_ranked": (_sector, "C > C[1] and #Rank(Sector) <= 2"),
    "object_bools_with_missing": (_flag, "Flag > 0.5"),
    "text_and_numbers": (_mixed, "C > C[1] and Mixed == 2"),
    "universe_is_plain": (_plain_universe("universe"), "C > C[1] and universe > 0"),
    "in_universe_is_plain": (_plain_universe("in_universe"), "C > C[1] and in_universe > 0"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_input_columns_match_python(case):
    build, entry = CASES[case]
    _matches(build(_frame()), entry)


def test_text_codes_decide_the_entries():
    # The codes are the sorted labels' positions: only Energy (BBB) and Tech (AAA, CCC) pass Sector >= 2.
    python = _matches(_sector(_frame()), "C > C[1] and Sector >= 2")
    assert {trade["symbol"] for trade in python["trades"]} == {"AAA", "BBB", "CCC"}


NUMBERS = np.round(np.random.default_rng(3).normal(0, 12, 240), 1)
WAYS = {
    "floats": lambda: list(NUMBERS),
    "numbers or None": lambda: np.where(np.arange(240) % 9 == 0, None, NUMBERS),
    "decimals": lambda: [Decimal(str(value)) for value in NUMBERS],
    "mixed types": lambda: [int(value) if row % 5 == 0 else np.float32(value) if row % 5 == 1 else float(value) for row, value in enumerate(NUMBERS)],
    "bools and numbers": lambda: [bool(value > 0) if row % 4 == 0 else np.bool_(value > 0) if row % 4 == 1 else value for row, value in enumerate(NUMBERS)],
}


@pytest.mark.parametrize("entry", ["Signal > 9.5", "#Rank(Signal) <= 1", "Signal = 0.1 or Signal < -0.2"])
@pytest.mark.parametrize("way", WAYS)
def test_numbers_in_an_object_column_stay_numbers(way, entry):
    """Until 0.11.1 both engines took them for text: each became its place among the sorted labels, 10 below 9."""
    frame = _frame()
    column = pd.Series(list(WAYS[way]()), index=frame.index, dtype=object)
    plain = pd.Series([np.nan if value is None else float(value) for value in column], index=frame.index)
    numbers, objects = _matches(frame.assign(Signal=plain), entry), _matches(frame.assign(Signal=column), entry)
    assert objects["trades"] == numbers["trades"]
    np.testing.assert_array_equal(objects["equity_curve"], numbers["equity_curve"])


def test_frame_with_other_level_names_and_long_price_names_matches():
    frame = _frame().rename(columns=dict(O="open", H="high", L="low", C="close", V="volume"))
    frame.index = frame.index.set_names(["Date", "Ticker"])
    _matches(frame, "C > C[1]")


@pytest.mark.parametrize("column", ["BarNum", "bar_num"])
def test_bar_counter_column_is_the_python_error_on_both_cores(column):
    frame = _frame()
    frame[column] = 1.0
    for core in ("python", "rust_only"):
        with pytest.raises(ValueError, match="collides with the engine's bar counter"):
            run_backtest(_strategy("C > C[1]"), frame, 100_000., {"core": core})


def test_partial_is_in_universe_mask_keeps_a_rule_strategy_to_the_members():
    frame = _plain_universe("is_in_universe")(_frame())
    rust = run_backtest(_strategy("C > C[1]"), frame, 100_000., {"core": "rust_only"})
    script = run_backtest(_strategy("C > C[1] and is_in_universe > 0"), frame, 100_000., {"core": "rust_only"})
    assert rust["trades"] and rust["trades"] == script["trades"]
