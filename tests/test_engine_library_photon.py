import numpy as np
import pytest


def test_topo_sort_library_order_and_cycle_error():
    from photontest.engine.library import topo_sort_library

    order, self_refs = topo_sort_library({"a": "MA(C,10)", "b": "#rank(a)", "c": "b < 40"})
    assert order == ["a", "b", "c"]
    assert self_refs == set()

    order2, self_refs2 = topo_sort_library({"ATHC": "if(isnan(ATHC[1]) | (C > ATHC[1]), C, ATHC[1])"})
    assert order2 == ["ATHC"]
    assert self_refs2 == {"ATHC"}

    with pytest.raises(ValueError, match="cycle"):
        topo_sort_library({"a": "b + 1", "b": "a + 1"})

    with pytest.raises(ValueError, match="Same-bar self-reference"):
        topo_sort_library({"x": "x + 1"})


def test_topo_sort_ignores_ohlcv_and_special_names_and_keeps_cycle_detection():
    from photontest.engine.library import topo_sort_library

    order, self_refs = topo_sort_library(
        {
            "a": "C + nan",
            "b": "a + O",
            "c": "if(isnan(c[1]), H, c[1])",
            "d": "b + true",
        }
    )

    assert order == ["a", "b", "c", "d"]
    assert self_refs == {"c"}

    with pytest.raises(ValueError, match="cycle"):
        topo_sort_library({"x": "y + 1", "y": "z + 1", "z": "x + 1"})


def test_rank_row_default_vs_realtest_tie_break():
    from photontest.engine.library import rank_row

    vals = [10.0, 10.0, 5.0]
    r_default = rank_row(vals, mode="default", symbols=["B", "A", "C"])
    r_rt = rank_row(vals, mode="realtest", symbols=["B", "A", "C"])
    assert r_default[0] == r_default[1]
    assert r_rt[0] != r_rt[1]


def test_cross_sectional_ops_pctrank_percentile_zscore_sanity():
    from photontest.engine.library import compute_cross_sectional

    base = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    pc = compute_cross_sectional("pctrank", base)
    assert np.allclose(pc, np.array([100 / 3, 200 / 3, 100.0], dtype=np.float64))

    p50 = compute_cross_sectional("percentile", base, p=50.0)
    assert np.allclose(p50, np.array([2.0, 2.0, 2.0], dtype=np.float64))

    z = compute_cross_sectional("zscore", base)
    assert np.isfinite(z).all()


def test_cross_sectional_ops_denserank_highest_lowest_sanity():
    from photontest.engine.library import compute_cross_sectional

    base = np.array([3.0, 3.0, 1.0, np.nan], dtype=np.float64)

    dense = compute_cross_sectional("denserank", base)
    assert np.allclose(dense[:3], np.array([2.0, 2.0, 1.0], dtype=np.float64), equal_nan=True)
    assert np.isnan(dense[3])

    highest = compute_cross_sectional("highest", base)
    assert np.allclose(highest, np.array([3.0, 3.0, 3.0, 3.0], dtype=np.float64), equal_nan=True)

    lowest = compute_cross_sectional("lowest", base)
    assert np.allclose(lowest, np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64), equal_nan=True)

