"""SharedDataCache reads its axes from the MultiIndex codes; they must equal the label path exactly."""
import numpy as np
import pandas as pd
import pytest

from photontest.shared_cache import SharedDataCache, _index_axes


def _label_axes(index):
    all_dates = index.get_level_values("date").unique().sort_values()
    symbols = index.get_level_values("symbol").unique().tolist()
    return (all_dates, symbols, all_dates.get_indexer(index.get_level_values("date")),
            pd.Index(symbols).get_indexer(index.get_level_values("symbol")))


def _frame(seed, *, shuffle, symbol_first=False, unused_levels=False, tz=None, string_dtype=None):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=40, freq="D", tz=tz)
    symbols = [f"S{k:02d}" for k in rng.permutation(12)]
    rows = [(d, s) for s in symbols for d in dates[rng.integers(0, 10):rng.integers(25, 40)]]
    if shuffle:
        rows = [rows[i] for i in rng.permutation(len(rows))]
    index = pd.MultiIndex.from_tuples(rows, names=["date", "symbol"])
    if string_dtype:
        index = index.set_levels(index.levels[1].astype(string_dtype), level=1)
    frame = pd.DataFrame({c: rng.uniform(10, 20, len(rows)) for c in "OHLCV"}, index=index)
    frame["H"] = frame[["O", "H", "L", "C"]].max(axis=1)
    frame["L"] = frame[["O", "H", "L", "C"]].min(axis=1)
    if unused_levels:
        frame = frame[frame.index.get_level_values("symbol") != symbols[3]]
    if symbol_first:
        frame = frame.swaplevel()
    return frame


def _product(symbols, periods=5):
    index = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=periods), symbols], names=["date", "symbol"])
    return index


EDGE_INDEXES = {
    "product_daily": _product(["A", "B"]),
    "single_symbol": _product(["A"]),
    "mixed_numeric_symbols": pd.MultiIndex.from_arrays(
        [pd.to_datetime(["2024-01-01"] * 2), pd.Index([2**53 + 1, 1.5], dtype=object)], names=["date", "symbol"]),
    "duplicate_symbol_labels": pd.MultiIndex(
        levels=[pd.date_range("2024-01-01", periods=2), pd.Index(["A", "A"])], codes=[[0, 1], [0, 1]],
        names=["date", "symbol"], verify_integrity=False),
    "categorical_symbols": pd.MultiIndex.from_arrays(
        [pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]), pd.Categorical(["B", "A", "B"])],
        names=["date", "symbol"]),
}


@pytest.mark.parametrize("name", sorted(EDGE_INDEXES))
def test_code_axes_equal_label_axes_on_edge_indexes(name):
    index = EDGE_INDEXES[name]
    try:
        want = _label_axes(index)
    except Exception as exc:  # the label path's error stays the error
        with pytest.raises(type(exc)):
            _index_axes(index)
        return
    got = _index_axes(index)
    pd.testing.assert_index_equal(got[0], want[0], exact=True)
    assert got[0].freq == want[0].freq
    assert got[1] == want[1]
    np.testing.assert_array_equal(got[2], want[2])
    np.testing.assert_array_equal(got[3], want[3])


CASES = [dict(shuffle=False), dict(shuffle=True), dict(shuffle=True, symbol_first=True),
         dict(shuffle=True, unused_levels=True), dict(shuffle=False, tz="UTC"),
         dict(shuffle=True, string_dtype="string[pyarrow]")]


@pytest.mark.parametrize("case", CASES)
def test_code_axes_equal_label_axes(case):
    frame = _frame(7, **case)
    got, want = _index_axes(frame.index), _label_axes(frame.index)
    pd.testing.assert_index_equal(got[0], want[0], exact=True)
    assert got[0].freq == want[0].freq
    assert got[1] == want[1] and [type(s) for s in got[1]] == [type(s) for s in want[1]]
    np.testing.assert_array_equal(got[2], want[2])
    np.testing.assert_array_equal(got[3], want[3])
    assert got[2].dtype == want[2].dtype and got[3].dtype == want[3].dtype


@pytest.mark.parametrize("case", CASES)
def test_cache_matrices_follow_the_frame(case):
    frame = _frame(11, **case)
    cache = SharedDataCache.from_df(frame)
    dates, symbols = list(cache.all_dates), list(cache.symbols)
    assert dates == sorted(set(frame.index.get_level_values("date")))
    assert symbols == list(dict.fromkeys(frame.index.get_level_values("symbol")))
    for date, symbol, close in zip(frame.index.get_level_values("date"), frame.index.get_level_values("symbol"),
                                   frame["C"]):
        assert cache.C[dates.index(date), symbols.index(symbol)] == close
    assert np.isnan(cache.C).sum() == cache.C.size - len(frame)


def test_duplicate_pairs_still_refused():
    frame = _frame(3, shuffle=False)
    with pytest.raises(ValueError, match="duplicate semantic"):
        SharedDataCache.from_df(pd.concat([frame, frame.iloc[:2]]))
