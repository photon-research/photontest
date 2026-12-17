
import numpy as np
import pandas as pd
import pytest

from photontest.shared_cache import SharedDataCache, decode_cache_extra_value
from photontest.indicators_v2 import IndicatorCacheV2


def make_multi_df():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    symbols = ["AAA", "BBB"]
    rows = []
    for s in symbols:
        for i, d in enumerate(dates):
            o = 10 + i + (0 if s == "AAA" else 1)
            h = o + 1
            l = o - 1
            c = o + 0.5
            v = 1000 + i
            rows.append((d, s, o, h, l, c, v))
    df = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()
    return df


def test_shared_cache_shapes_and_mappings():
    df = make_multi_df()
    cache = SharedDataCache.from_df(df, dtype="float32")

    # Shapes
    assert cache.C.shape[0] == len(df.index.get_level_values("date").unique())
    assert cache.C.shape[1] == len(df.index.get_level_values("symbol").unique())

    # Dtype
    assert cache.C.dtype == np.float32

    # Mappings
    for s in cache.symbols:
        assert s in cache.symbol_to_col
    for d in cache.all_dates:
        assert d in cache.date_to_row

    # Round-trip some values
    all_dates = sorted(df.index.get_level_values("date").unique())
    for s in cache.symbols:
        j = cache.symbol_to_col[s]
        for d in all_dates[:3]:  # sample
            r = cache.date_to_row[d]
            exp = df.loc[(d, s)]["C"]
            got = cache.C[r, j]
            assert np.isclose(got, float(exp), equal_nan=True)


def test_shared_cache_aligns_unique_extra_index_level_by_date():
    dates = pd.to_datetime(["2020-01-01", "2020-01-02"])
    frame = pd.DataFrame(
        [
            (dates[0], "AAA", "X", 10.0, 11.0, 9.0, 10.5, 100.0, 1.0),
            (dates[1], "AAA", "X", 20.0, 21.0, 19.0, 20.5, 200.0, 2.0),
            (dates[0], "BBB", "Y", 30.0, 31.0, 29.0, 30.5, 300.0, 3.0),
        ],
        columns=["date", "symbol", "venue", "O", "H", "L", "C", "V", "factor"],
    ).set_index(["date", "symbol", "venue"])

    cache = SharedDataCache.from_df(frame)

    assert cache.C[cache.date_to_row[dates[0]], cache.symbol_to_col["AAA"]] == 10.5
    assert cache.C[cache.date_to_row[dates[1]], cache.symbol_to_col["AAA"]] == 20.5
    assert cache.C[cache.date_to_row[dates[0]], cache.symbol_to_col["BBB"]] == 30.5
    assert np.isnan(cache.C[cache.date_to_row[dates[1]], cache.symbol_to_col["BBB"]])
    assert cache.extra_matrices["factor"][cache.date_to_row[dates[1]], cache.symbol_to_col["AAA"]] == 2.0




def test_indicator_requests_build_only_the_requested_families():
    df = make_multi_df()
    cache = SharedDataCache.from_df(df, dtype="float64")
    built = IndicatorCacheV2.from_cache(cache, {"ma": {3}}).matrices

    assert set(built) == {"ma_3"}




def test_serial_variance_and_esd_base_compute_without_unbound_base_map():
    df = make_multi_df()
    cache = SharedDataCache.from_df(df, dtype="float64")

    indicators = IndicatorCacheV2.from_cache(
        cache, {"variance_base": {"C": {3}}, "esd_base": {"C": {3}}}, use_available_bars=True,
    )

    assert np.isfinite(indicators.matrices["variance_C_3"][-1]).all()
    assert np.isfinite(indicators.matrices["esd_C_3"][-1]).all()






def test_shared_cache_encodes_categorical_extra_columns():
    df = make_multi_df().reset_index()
    df["sector"] = np.where(df["symbol"] == "AAA", "tech", "energy")
    df = df.set_index(["date", "symbol"]).sort_index()
    cache = SharedDataCache.from_df(df, dtype="float64")

    assert cache.extra_matrices is not None
    assert "sector" in cache.extra_matrices
    sector = cache.extra_matrices["sector"]
    assert np.isfinite(sector).all()
    assert float(sector[0, 0]) != float(sector[0, 1])
    assert "categorical_columns" in (cache.build_metadata or {})


def test_shared_cache_preserves_nullable_object_bool_extra_columns():
    df = make_multi_df().reset_index()
    df["CanTrade"] = np.where(df["symbol"] == "AAA", True, False).astype(object)
    df.loc[(df["date"] == pd.Timestamp("2020-01-03")) & (df["symbol"] == "BBB"), "CanTrade"] = np.nan
    df = df.set_index(["date", "symbol"]).sort_index()

    cache = SharedDataCache.from_df(df, dtype="float32")

    assert cache.extra_matrices is not None
    can_trade = cache.extra_matrices["CanTrade"]
    aaa = cache.symbol_to_col["AAA"]
    bbb = cache.symbol_to_col["BBB"]
    jan_1 = cache.date_to_row[pd.Timestamp("2020-01-01")]
    jan_3 = cache.date_to_row[pd.Timestamp("2020-01-03")]
    assert can_trade.dtype == np.float32
    assert float(can_trade[jan_1, aaa]) == 1.0
    assert float(can_trade[jan_1, bbb]) == 0.0
    assert np.isnan(can_trade[jan_3, bbb])
    assert "categorical_columns" not in (cache.build_metadata or {})


def test_shared_cache_decodes_categorical_extra_values():
    df = make_multi_df().reset_index()
    df["contract"] = np.where(df["symbol"] == "AAA", "ESH5", "NQH5")
    df = df.set_index(["date", "symbol"]).sort_index()
    cache = SharedDataCache.from_df(df, dtype="float64")

    assert decode_cache_extra_value(cache, "contract", 0, 0) == "ESH5"
    assert decode_cache_extra_value(cache, "contract", 0, 1) == "NQH5"
















def test_shared_cache_cells_match_frame_rows_for_shuffled_sparse_input():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2024-01-01", periods=40, freq="h")
    symbols = ["S3", "S1", "S2", "S0"]
    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    frame = pd.DataFrame(
        {"C": rng.uniform(10, 20, len(index)), "Extra": rng.normal(size=len(index))},
        index=index,
    )
    frame["O"] = frame["C"] * 0.99
    frame["H"] = frame["C"] * 1.01
    frame["L"] = frame["C"] * 0.98
    frame["V"] = rng.integers(1, 100, len(index)).astype(float)
    frame = frame.iloc[rng.permutation(len(frame))]
    frame = frame[rng.random(len(frame)) > 0.2]
    cache = SharedDataCache.from_df(frame, dtype="float64")
    for column in ("O", "H", "L", "C", "V", "Extra"):
        matrix = cache.get_matrix(column)
        expected = np.full(matrix.shape, np.nan)
        for (date, symbol), value in frame[column].items():
            expected[cache.date_to_row[date], cache.symbol_to_col[symbol]] = value
        np.testing.assert_array_equal(matrix, expected)
    assert cache.symbols == list(dict.fromkeys(frame.index.get_level_values("symbol")))
