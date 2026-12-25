from __future__ import annotations

import numpy as np

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.engine.indicator_registry import apply_post_process
from photontest.engine.library import preprocess_library, resolve_library
from photontest.indicators_v2 import _bbbotf_2d, _bbpctf_2d, _bbtopf_2d, _bbtrendf_2d, _bbwidthf_2d
from tests.engine_fixtures import make_ohlcv


def _base_mats() -> dict[str, np.ndarray]:
    c = np.array(
        [
            [10.0, 20.0],
            [11.0, 18.0],
            [13.0, 19.0],
            [12.0, 17.0],
            [15.0, 22.0],
            [16.0, 24.0],
        ],
        dtype=np.float64,
    )
    o = c - np.array(
        [
            [0.6, 0.5],
            [0.2, 0.4],
            [0.7, 0.3],
            [0.1, 0.2],
            [0.8, 0.6],
            [0.4, 0.5],
        ],
        dtype=np.float64,
    )
    h = c + 1.0
    l = c - 1.0
    v = np.full_like(c, 100.0)
    return {"O": o, "H": h, "L": l, "C": c, "V": v}


def test_apply_post_process_supports_filtered_bollinger_family_for_arbitrary_series():
    inner = np.asarray([[1.0], [2.0], [4.0], [7.0], [11.0], [16.0]], dtype=np.float64)

    np.testing.assert_allclose(
        apply_post_process("bbtopf", inner, 3, 2.0, dtype=np.float64, use_available_bars=True),
        _bbtopf_2d(inner, 3, 2.0, np.float64, use_available_bars=True),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        apply_post_process("bbbotf", inner, 3, 2.0, dtype=np.float64, use_available_bars=True),
        _bbbotf_2d(inner, 3, 2.0, np.float64, use_available_bars=True),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        apply_post_process("bbpctf", inner, 3, 2.0, dtype=np.float64, use_available_bars=True),
        _bbpctf_2d(inner, 3, 2.0, np.float64, use_available_bars=True),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        apply_post_process("bbwidthf", inner, 3, 2.0, dtype=np.float64, use_available_bars=True),
        _bbwidthf_2d(inner, 3, 2.0, np.float64, use_available_bars=True),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        apply_post_process("bbtrendf", inner, 3, 5, 2.0, dtype=np.float64, use_available_bars=True),
        _bbtrendf_2d(inner, 3, 5, 2.0, np.float64, use_available_bars=True),
        equal_nan=True,
    )


def test_resolve_library_supports_filtered_bollinger_family():
    mats = _base_mats()
    library = {
        "spread": "C - O",
        "top": "BBTopF(spread, 3, 2)",
        "bot": "BBBotF(spread, 3, 2)",
        "pct": "BBPctF(spread, 3, 2)",
        "width": "BBWidthF(spread, 3, 2)",
        "trend": "BBTrendF(spread, 3, 5, 2)",
    }
    requests, parsed, classifications = preprocess_library(library)

    assert classifications["top"] == "post_process"
    assert classifications["trend"] == "post_process"
    assert requests == {}

    out = resolve_library(
        library,
        mats,
        parsed_asts=parsed,
        classifications=classifications,
        use_available_bars=True,
        dtype=np.float64,
    )

    spread = mats["C"] - mats["O"]
    np.testing.assert_allclose(out["spread"], spread, equal_nan=True)
    np.testing.assert_allclose(out["top"], _bbtopf_2d(spread, 3, 2.0, np.float64, use_available_bars=True), equal_nan=True)
    np.testing.assert_allclose(out["bot"], _bbbotf_2d(spread, 3, 2.0, np.float64, use_available_bars=True), equal_nan=True)
    np.testing.assert_allclose(out["pct"], _bbpctf_2d(spread, 3, 2.0, np.float64, use_available_bars=True), equal_nan=True)
    np.testing.assert_allclose(out["width"], _bbwidthf_2d(spread, 3, 2.0, np.float64, use_available_bars=True), equal_nan=True)
    np.testing.assert_allclose(out["trend"], _bbtrendf_2d(spread, 3, 5, 2.0, np.float64, use_available_bars=True), equal_nan=True)


def test_a_library_item_reads_the_prepared_outer_bands():
    library = {"top": "BBTop(3, 2)", "below": "C < BBBot(3, 2)"}
    requests, parsed, classifications = preprocess_library(library)
    assert requests == {"bb": {(3, 2.0)}}
    mats = _base_mats()
    mats["bbtop_3_2.0"], mats["bbbot_3_2.0"] = mats["C"] + 1.0, mats["C"] + 2.0
    out = resolve_library(library, mats, parsed_asts=parsed, classifications=classifications, dtype=np.float64)
    np.testing.assert_array_equal(out["top"], mats["bbtop_3_2.0"])
    assert out["below"].all()


def test_run_backtest_photon_supports_filtered_bollinger_block():
    df = make_ohlcv(n_bars=96, symbols=("AAA", "BBB"), seed=52)
    strat = AdvancedStrategy(
        name="filtered_bollinger_block",
        side="long",
        entry_setup=(
            "BBTopF(C - O, 20, 2) == BBTopF(C - O, 20, 2) & "
            "BBBotF(C - O, 20, 2) == BBBotF(C - O, 20, 2) & "
            "BBPctF(C - O, 20, 2) == BBPctF(C - O, 20, 2) & "
            "BBWidthF(C - O, 20, 2) == BBWidthF(C - O, 20, 2) & "
            "BBTrendF(C - O, 20, 50, 2) == BBTrendF(C - O, 20, 50, 2)"
        ),
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "filtered_bollinger_block"
    assert len(out["equity_curve"]) == 96