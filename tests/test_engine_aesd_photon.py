from __future__ import annotations

import numpy as np

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.engine.indicator_registry import apply_post_process
from photontest.engine.library import preprocess_library, resolve_library
from photontest.indicators_v2 import _aesd_2d
from tests.engine_fixtures import make_ohlcv


def _base_mats() -> dict[str, np.ndarray]:
    c = np.array(
        [
            [10.0, 20.0],
            [11.0, 19.0],
            [13.0, 18.5],
            [12.0, 18.0],
            [15.0, 22.0],
            [14.5, 21.0],
        ],
        dtype=np.float64,
    )
    o = c - np.array(
        [
            [0.4, 0.6],
            [0.7, 0.3],
            [0.2, 0.4],
            [0.6, 0.5],
            [0.3, 0.7],
            [0.5, 0.2],
        ],
        dtype=np.float64,
    )
    h = c + 1.0
    l = c - 1.0
    v = np.array(
        [
            [100.0, 120.0],
            [105.0, 110.0],
            [130.0, 90.0],
            [125.0, 95.0],
            [140.0, 100.0],
            [150.0, 115.0],
        ],
        dtype=np.float64,
    )
    return {"O": o, "H": h, "L": l, "C": c, "V": v}


def test_apply_post_process_supports_aesd_with_factor_matrix():
    inner = np.asarray([[1.0], [2.0], [4.0], [7.0], [11.0], [16.0]], dtype=np.float64)
    factor = np.asarray([[3.0], [3.0], [4.0], [5.0], [6.0], [4.0]], dtype=np.float64)
    out = apply_post_process("aesd", inner, factor, dtype=np.float64, use_available_bars=True)
    np.testing.assert_allclose(out, _aesd_2d(inner, factor, np.float64), equal_nan=True)


def test_resolve_library_supports_aesd_with_adaptive_factor_formula():
    mats = _base_mats()
    library = {
        "spread": "C - O",
        "factor": "Avg(V, 3) / 10",
        "risk": "AESD(spread, factor)",
    }
    requests, parsed, classifications = preprocess_library(library)

    assert classifications["risk"] == "post_process"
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
    factor = out["factor"]
    np.testing.assert_allclose(out["risk"], _aesd_2d(spread, factor, np.float64), equal_nan=True)


def test_run_backtest_photon_supports_aesd_block():
    df = make_ohlcv(n_bars=96, symbols=("AAA", "BBB"), seed=61)
    strat = AdvancedStrategy(
        name="aesd_block",
        side="long",
        entry_setup="AESD(C - O, 20) == AESD(C - O, 20) & AESD(C - O, MA(5)) == AESD(C - O, MA(5))",
        exit_rule="bars_held >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.5,
    )

    out = run_backtest_photon(strat, df, 1000.0, {"engine": "photon"})

    assert isinstance(out, dict)
    assert out["engine"] == "photon"
    assert out["strategy_name"] == "aesd_block"
    assert len(out["equity_curve"]) == 96