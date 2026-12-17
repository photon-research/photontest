"""V2 indicator-library parity tests against V1 implementations.

Verifies that the relocated V2 indicator library (``photontest.indicators_v2``)
numba/bottleneck implementations produce results matching V1's Python
implementations within float32 tolerance. The execution core that once shared a
package with this library has been retired; only the leaf indicators remain.
"""

import numpy as np
import pandas as pd
import pytest

D, N = 200, 5
SEED = 42


def make_v2_synthetic_df(n_symbols=5, n_bars=200, seed=42):
    """Synthetic MultiIndex OHLCV DataFrame for indicator-library tests.

    Returns a ``(date, symbol)`` MultiIndex DataFrame sorted by ``(date, symbol)``.
    Prices are random walks clamped to >= 1.0 with OHLC relationships preserved
    (L <= O,C <= H). Previously lived in the deleted ``tests/conftest_v2.py``.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_bars)
    symbols = [f"SYM{i}" for i in range(n_symbols)]
    rows = []
    for sym in symbols:
        price = 100.0 + rng.standard_normal(n_bars).cumsum()
        price = np.maximum(price, 1.0)
        for i, dt in enumerate(dates):
            o = price[i]
            h = o * (1 + rng.uniform(0, 0.03))
            l = o * (1 - rng.uniform(0, 0.03))
            c = rng.uniform(l, h)
            v = rng.integers(1000, 100000)
            rows.append((dt, sym, o, h, l, c, v))
    df = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
    return df.set_index(["date", "symbol"]).sort_index()


@pytest.fixture
def synthetic_arrays():
    rng = np.random.default_rng(SEED)
    C = (100 + rng.standard_normal((D, N)).cumsum(axis=0)).astype(np.float32)
    C = np.maximum(C, 1.0)
    H = C * (1 + rng.uniform(0, 0.02, (D, N))).astype(np.float32)
    L = C * (1 - rng.uniform(0, 0.02, (D, N))).astype(np.float32)
    V = rng.integers(1000, 100000, (D, N)).astype(np.float32)
    return C, H, L, V


class TestTier1WilderRMA:
    def test_wilder_rma_parity(self, synthetic_arrays):
        C, H, L, V = synthetic_arrays
        from photontest.indicators_v2 import wilder_rma_2d
        from photontest.indicators_v2 import _wilder_ema_2d

        v2 = wilder_rma_2d(C, 14)
        v1 = _wilder_ema_2d(C, 14, np.float32)
        np.testing.assert_allclose(
            v2, v1, rtol=1e-4, atol=1e-4, err_msg="wilder_rma parity failure"
        )

    def test_wilder_rma_period_1(self, synthetic_arrays):
        C = synthetic_arrays[0]
        from photontest.indicators_v2 import wilder_rma_2d

        result = wilder_rma_2d(C, 1)
        np.testing.assert_allclose(result, C, rtol=1e-5)

    def test_public_rma_parity(self, synthetic_arrays):
        C = synthetic_arrays[0]
        from photontest.indicators_v2 import rma_2d
        from photontest.indicators_v2 import _rma_2d

        v2 = rma_2d(C, 14, use_available_bars=True)
        v1 = _rma_2d(C, 14, np.float32, use_available_bars=True)
        np.testing.assert_allclose(
            v2, v1, rtol=1e-4, atol=1e-4, err_msg="public rma parity failure"
        )


class TestTier1EMA:
    def test_ema_parity(self, synthetic_arrays):
        C = synthetic_arrays[0]
        from photontest.indicators_v2 import ema_2d
        from photontest.indicators_v2 import _ema_2d

        v2 = ema_2d(C, 20)
        v1 = _ema_2d(C, 20, np.float32)
        np.testing.assert_allclose(v2, v1, rtol=1e-4, atol=1e-4)


class TestTier1RSI:
    def test_rsi_parity(self, synthetic_arrays):
        C = synthetic_arrays[0]
        from photontest.indicators_v2 import rsi_2d
        from photontest.indicators_v2 import _rsi_wilder_2d

        v2 = rsi_2d(C, 14)
        v1 = _rsi_wilder_2d(C, 14, np.float32)
        mask = ~np.isnan(v1)
        np.testing.assert_allclose(
            v2[mask], v1[mask], rtol=1e-3, atol=0.5, err_msg="RSI parity failure"
        )


class TestTier1ATR:
    def test_atr_first_finite_bar_is_the_high_low_seed(self):
        from photontest.indicators_v2 import atr_2d

        H = np.array([[12.0], [15.0], [14.0]], dtype=np.float32)
        L = np.array([[10.0], [11.0], [12.0]], dtype=np.float32)
        C = np.array([[11.0], [14.0], [13.0]], dtype=np.float32)

        v2 = atr_2d(H, L, C, 3)
        assert np.isnan(v2[0, 0])
        assert np.isnan(v2[1, 0])
        np.testing.assert_allclose(
            v2[2, 0], (2.0 + 4.0 + 2.0) / 3.0, rtol=1e-6, atol=1e-6
        )


class TestTier1ADX:
    def test_realtest_first_bar_seed_alignment(self):
        from photontest.indicators_v2 import adx_2d

        high = np.array([11, 12, 13, 14, 15, 14, 12, 11], dtype=np.float32)[:, None]
        low = np.array([9, 9, 10, 11, 12, 10, 8, 7], dtype=np.float32)[:, None]
        close = np.array([10, 11, 12, 13, 14, 11, 9, 10], dtype=np.float32)[:, None]

        adx, _, _ = adx_2d(high, low, close, 3, realtest_seed=True)

        assert adx[5, 0] == pytest.approx(66.666664, abs=1e-5)

class TestTier2SMA:
    def test_sma_parity(self, synthetic_arrays):
        C = synthetic_arrays[0]
        from photontest.indicators_v2 import sma_2d
        from photontest.indicators_v2 import _sma_2d

        v2 = sma_2d(C, 20)
        v1 = _sma_2d(C, 20, np.float32)
        np.testing.assert_allclose(v2, v1, rtol=1e-4, atol=1e-3)

    def test_sma_use_available_bars_false(self, synthetic_arrays):
        C = synthetic_arrays[0]
        from photontest.indicators_v2 import sma_2d
        from photontest.indicators_v2 import _sma_2d

        v2 = sma_2d(C, 20, use_available_bars=False)
        v1 = _sma_2d(C, 20, np.float32, use_available_bars=False)
        mask = ~np.isnan(v1)
        np.testing.assert_allclose(v2[mask], v1[mask], rtol=1e-4, atol=1e-3)


class TestTier2RollingMinMax:
    def test_lowest_parity(self, synthetic_arrays):
        C = synthetic_arrays[0]
        from photontest.indicators_v2 import lowest_2d
        from photontest.indicators_v2 import _roll_min_2d

        v2 = lowest_2d(C, 20)
        v1 = _roll_min_2d(C, 20, np.float32)
        np.testing.assert_allclose(v2, v1, rtol=1e-4, atol=1e-3)

    def test_highest_parity(self, synthetic_arrays):
        C = synthetic_arrays[0]
        from photontest.indicators_v2 import highest_2d
        from photontest.indicators_v2 import _roll_max_2d

        v2 = highest_2d(C, 20)
        v1 = _roll_max_2d(C, 20, np.float32)
        np.testing.assert_allclose(v2, v1, rtol=1e-4, atol=1e-3)

    @pytest.mark.parametrize(
        "function_name",
        ["sma_2d", "lowest_2d", "highest_2d", "roll_sum_2d", "stddev_2d"],
    )
    def test_window_longer_than_slice_has_bounded_available_bar_semantics(
        self, function_name
    ):
        import photontest.indicators_v2 as indicators

        values = np.asarray([[3.0], [1.0], [2.0]], dtype=np.float32)
        function = getattr(indicators, function_name)
        available = function(values, 10, use_available_bars=True)
        full_window = function(values, 10, use_available_bars=False)

        assert available.shape == values.shape
        assert np.isfinite(available).any()
        assert np.isnan(full_window).all()


class TestTier3ROC:
    def test_roc_parity(self, synthetic_arrays):
        C = synthetic_arrays[0]
        from photontest.indicators_v2 import roc_2d
        from photontest.indicators_v2 import _roc_2d

        v2 = roc_2d(C, 20)
        v1 = _roc_2d(C, 20, np.float32)
        mask = ~np.isnan(v1)
        np.testing.assert_allclose(v2[mask], v1[mask], rtol=1e-3, atol=0.5)


class TestIndicatorCacheV2:
    def test_from_cache_basic(self):
        from photontest.indicators_v2 import IndicatorCacheV2
        from photontest.shared_cache import SharedDataCache
        from photontest.expr_analysis import collect_indicator_requests
        from photontest.advanced_strategy import AdvancedStrategy

        df = make_v2_synthetic_df()
        cache = SharedDataCache.from_df(df)
        strat = AdvancedStrategy(
            name="Test",
            side="long",
            entry_setup="C > ma_50 & RMA(14) == RMA(14)",
            exit_rule="rsi_14 > 50",
            max_positions=5,
            qty_type="percent",
            quantity=0.1,
        )
        requests = collect_indicator_requests([strat])
        ic = IndicatorCacheV2.from_cache(cache, requests)
        assert "ma_50" in ic.matrices
        assert "rma_14" in ic.matrices
        assert "rsi_14" in ic.matrices
        assert ic.matrices["ma_50"].shape == cache.C.shape
        assert ic.matrices["rma_14"].shape == cache.C.shape
        assert ic.matrices["rsi_14"].shape == cache.C.shape

    def test_from_cache_promoted_slice2_families(self):
        from photontest.indicators_v2 import IndicatorCacheV2
        from photontest.shared_cache import SharedDataCache
        from photontest.advanced_strategy import AdvancedStrategy
        from photontest.expr_analysis import collect_indicator_requests

        df = make_v2_synthetic_df()
        cache = SharedDataCache.from_df(df)
        strat = AdvancedStrategy(
            name="Promoted",
            side="long",
            entry_setup=(
                "TR() > 0 & HMA(10) > KAMA(10) & ZLEMA(10) > AEMA(10) & "
                "MFI(14) > 0 & NATR(14) > 0 & CMF(14) == CMF(14) & ADL() == ADL() & "
                "CRSI(3, 2, 20) >= 0 & STOCHRSI(14, 14, 3) >= 0 & "
                "SuperTrend(7, 3) == SuperTrend(7, 3) & SAR(0.02, 0.2) == SAR(0.02, 0.2) & "
                "KCTOP(20, 2) >= KCBOT(20, 2) & KCMID(20, 2) == KCMID(20, 2) & "
                "DCTOP(20) >= DCBOT(20) & DCMID(20) == DCMID(20) & "
                "Beta(C, O, 20) == Beta(C, O, 20) & Spearman(C, O, 20) <= 1 & StdErr(C, O, 20) >= 0 & StdErr(C, 20) >= 0 & SumSQ(C, 20) >= 0 & Kurtosis(C, 20) >= -10 & Skewness(C, 20) >= -10 & RSquared(C, 20) >= 0"
            ),
            exit_rule="HVOL(20) >= 0",
            max_positions=3,
            qty_type="percent",
            quantity=0.1,
        )

        requests = collect_indicator_requests([strat])
        ic = IndicatorCacheV2.from_cache(cache, requests)

        for key in (
            "TR",
            "TrueRange",
            "hma_10",
            "kama_10",
            "aema_10",
            "zlema_10",
            "mfi_14",
            "natr_14",
            "cmf_14",
            "adl",
            "crsi_3_2_20",
            "stochrsi_14_14_3_3",
            "supertrend_7_3.0",
            "sar_0.02_0.2",
            "kctop_20_2.0",
            "kcbot_20_2.0",
            "kcmid_20_2.0",
            "dctop_20",
            "dcbot_20",
            "dcmid_20",
            "beta_C_O_20",
            "spearman_C_O_20",
            "stderr_C_O_20",
            "stderr_C_20",
            "sumsq_C_20",
            "kurtosis_C_20",
            "skewness_C_20",
            "rsquared_C_20",
            "hvol_20",
        ):
            assert key in ic.matrices
            assert ic.matrices[key].shape == cache.C.shape

        assert np.isfinite(ic.matrices["TR"][1:]).any()
        assert np.isfinite(ic.matrices["hma_10"]).any()
        assert np.isfinite(ic.matrices["supertrend_7_3.0"]).any()

    def test_from_cache_medium_oscillator_families(self):
        from photontest.indicators_v2 import IndicatorCacheV2
        from photontest.shared_cache import SharedDataCache
        from photontest.advanced_strategy import AdvancedStrategy
        from photontest.expr_analysis import collect_indicator_requests

        df = make_v2_synthetic_df()
        cache = SharedDataCache.from_df(df)
        strat = AdvancedStrategy(
            name="MediumOsc",
            side="long",
            entry_setup=(
                "WILLR(14) <= 0 & CMO(14) == CMO(14) & "
                "TSI(25, 13) == TSI(25, 13) & TRIX(15) == TRIX(15) & "
                "PPO(12, 26) == PPO(12, 26)"
            ),
            exit_rule="UO(7, 14, 28) >= 0",
            max_positions=2,
            qty_type="percent",
            quantity=0.1,
        )

        requests = collect_indicator_requests([strat])
        ic = IndicatorCacheV2.from_cache(cache, requests)

        for key in (
            "willr_14",
            "cmo_14",
            "tsi_25_13",
            "trix_15",
            "ppo_12_26",
            "uo_7_14_28",
        ):
            assert key in ic.matrices
            assert ic.matrices[key].shape == cache.C.shape

    def test_from_cache_fixed_volatility_families(self):
        from photontest.indicators_v2 import IndicatorCacheV2
        from photontest.shared_cache import SharedDataCache
        from photontest.advanced_strategy import AdvancedStrategy
        from photontest.expr_analysis import collect_indicator_requests

        df = make_v2_synthetic_df()
        cache = SharedDataCache.from_df(df)
        strat = AdvancedStrategy(
            name="FixedVol",
            side="long",
            entry_setup="Variance(C, 20) >= 0 & ESD(C, 20) >= 0 & ChaikinVol(10) == ChaikinVol(10)",
            exit_rule="BBTrend(20, 50, 2) == BBTrend(20, 50, 2)",
            max_positions=2,
            qty_type="percent",
            quantity=0.1,
        )

        requests = collect_indicator_requests([strat])
        ic = IndicatorCacheV2.from_cache(cache, requests)

        for key in (
            "variance_C_20",
            "esd_C_20",
            "chaikinvol_10",
            "bbtrend_20_50_2.0",
        ):
            assert key in ic.matrices
            assert ic.matrices[key].shape == cache.C.shape
            assert np.isfinite(ic.matrices[key][20:]).any()

        assert requests["variance_base"] == {"C": {20}}
        assert requests["esd_base"] == {"C": {20}}
        assert requests["chaikinvol"] == {10}
        assert (20, 50, 2.0) in requests["bbtrend"]

    def test_from_cache_medium_volume_families(self):
        from photontest.indicators_v2 import IndicatorCacheV2
        from photontest.shared_cache import SharedDataCache
        from photontest.advanced_strategy import AdvancedStrategy
        from photontest.expr_analysis import collect_indicator_requests

        df = make_v2_synthetic_df()
        cache = SharedDataCache.from_df(df)
        strat = AdvancedStrategy(
            name="MediumVol",
            side="long",
            entry_setup=(
                "PVT() == PVT() & EOM(14) == EOM(14) & " "VO(12, 26) == VO(12, 26)"
            ),
            exit_rule="ChaikinOsc(3, 10) == ChaikinOsc(3, 10)",
            max_positions=2,
            qty_type="percent",
            quantity=0.1,
        )

        requests = collect_indicator_requests([strat])
        ic = IndicatorCacheV2.from_cache(cache, requests)

        for key in (
            "pvt",
            "eom_14",
            "vo_12_26",
            "chaikinosc_3_10",
        ):
            assert key in ic.matrices
            assert ic.matrices[key].shape == cache.C.shape
            assert np.isfinite(ic.matrices[key]).any()

    def test_from_cache_helper_indicator_families(self):
        from photontest.indicators_v2 import IndicatorCacheV2
        from photontest.shared_cache import SharedDataCache
        from photontest.advanced_strategy import AdvancedStrategy
        from photontest.expr_analysis import collect_indicator_requests

        df = make_v2_synthetic_df()
        cache = SharedDataCache.from_df(df)
        strat = AdvancedStrategy(
            name="HelperPromotion",
            side="long",
            entry_setup="KER(10) > 0.2 & ATHC() >= ATHC()[1]",
            exit_rule="bars_held >= 1",
            max_positions=2,
            qty_type="percent",
            quantity=0.1,
        )

        requests = collect_indicator_requests([strat])
        ic = IndicatorCacheV2.from_cache(cache, requests)

        for key in ("ker_10", "athc"):
            assert key in ic.matrices
            assert ic.matrices[key].shape == cache.C.shape
            assert np.isfinite(ic.matrices[key]).any()

        ker = ic.matrices["ker_10"]
        assert np.nanmin(ker) >= 0.0
        assert np.nanmax(ker) <= 1.0 + 1e-6
