"""P1.4: native/live OHLC/cache validation default is STRICT (fail-closed).

The public/native ``run_backtest`` default must REJECT invalid OHLC (high<low,
negative prices) by raising — not silently warn-and-continue. ``warn`` remains
available for exploratory/research loaders, but only when passed explicitly.

Locks ``DEFAULT_PHOTON_CACHE_VALIDATION_MODE == "strict"`` (options.py) and the
end-to-end native default through ``run_backtest`` / ``resolve_cache_build_options``.
``DEFAULT_PHOTON_SYMBOL_SKIP_MODE`` is intentionally left at ``"warn"`` (no finding
requires flipping it).
"""
import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest
from photontest.engine.options import (
    DEFAULT_PHOTON_CACHE_VALIDATION_MODE,
    DEFAULT_PHOTON_SYMBOL_SKIP_MODE,
    resolve_cache_build_options,
)


def _strat():
    return AdvancedStrategy(
        name="b", side="long", entry_setup="C > C[1]",
        exit_rule="bars_held >= 2", max_positions=1,
        qty_type="percent", quantity=1.0,
    )


def _bad_df(mutate) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=8, freq="D")
    rows = [(dt, "AAA", c - 0.1, c + 0.4, c - 0.4, c, 1000.0)
            for dt, c in ((d_, 10.0 + i) for i, d_ in enumerate(dates))]
    df = (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
          .set_index(["date", "symbol"]).sort_index())
    return mutate(df)


def _h_below_l(df):
    df.iloc[3, df.columns.get_loc("H")] = df.iloc[3, df.columns.get_loc("L")] - 5.0
    return df


def _negative_close(df):
    df.iloc[4, df.columns.get_loc("C")] = -1.0
    return df


# --- Module-level constant: native/live default is strict (fail-closed) ---

def test_default_cache_validation_mode_is_strict():
    assert DEFAULT_PHOTON_CACHE_VALIDATION_MODE == "strict"


def test_symbol_skip_default_unchanged_warn():
    # P1.4 must NOT touch symbol-skip default.
    assert DEFAULT_PHOTON_SYMBOL_SKIP_MODE == "warn"


def test_resolve_defaults_to_strict_validation_warn_symbol_skip():
    resolved = resolve_cache_build_options(None)
    assert resolved["validation_mode"] == "strict"
    assert resolved["symbol_skip_mode"] == "warn"


# --- Native default REJECTS invalid OHLC by raising ---

@pytest.mark.parametrize("mutate", [_h_below_l, _negative_close])
def test_native_default_rejects_invalid_ohlc(mutate):
    with pytest.raises((ValueError, RuntimeError)):
        run_backtest([_strat()], _bad_df(mutate), initial_capital=100000.0)  # default == strict


# --- warn remains opt-in: explicit warn surfaces + does NOT raise ---

@pytest.mark.parametrize("mutate", [_h_below_l, _negative_close])
def test_explicit_warn_surfaces_does_not_raise(mutate):
    res = run_backtest(
        [_strat()], _bad_df(mutate), initial_capital=100000.0,
        options={"data_validation_mode": "warn"},
    )
    result = res[0] if isinstance(res, list) else res
    assert result["build_warning_details"], "explicit warn must surface the malformed bar"
