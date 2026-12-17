from __future__ import annotations

import inspect
import numpy as np
import pandas as pd
from pathlib import Path

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run as photon_engine
from photontest.engine import run_backtest as run_backtest_photon
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.python_strategy import PythonStrategy
from photontest.shared_cache import SharedDataCache


ROOT = Path(__file__).resolve().parents[1]


def _make_df() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    rows = []
    for date, close in zip(dates, [10.0, 11.0, 12.0, 13.0], strict=True):
        rows.append((date, "AAA", close - 0.1, close + 0.2, close - 0.2, close, 1000.0))
    frame = (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"])
        .sort_index()
    )
    frame.attrs["account_model"] = "usd_cash_equities"
    frame.attrs["python_worker_boundary"] = "diagnostic_in_process"
    frame.attrs["instrument_metadata_by_symbol"] = {
        "AAA": {"price_currency": "USD", "point_value": 1}
    }
    return frame


def _capture_cache_build_kwargs(monkeypatch) -> list[dict[str, object]]:
    captured: list[dict[str, object]] = []
    original = SharedDataCache.__dict__["from_df"].__func__
    signature = inspect.signature(original)

    def wrapped(cls, df_or_cache, *args, **kwargs):
        bound = signature.bind_partial(cls, df_or_cache, *args, **kwargs)
        captured.append(dict(bound.arguments))
        return original(cls, df_or_cache, *args, **kwargs)

    monkeypatch.setattr(SharedDataCache, "from_df", classmethod(wrapped))
    return captured


def _capture_boundary_validation_modes(monkeypatch) -> list[str]:
    # L5 validates clean frames here, then skips duplicate constructor validation.
    captured: list[str] = []
    original = photon_engine._validate_dataframe_boundary

    def wrapped(df, mode, **kwargs):
        captured.append(mode)
        return original(df, mode, **kwargs)

    monkeypatch.setattr(photon_engine, "_validate_dataframe_boundary", wrapped)
    return captured


class _NoEntryProtocolStrategy(PythonStrategy):
    name = "proto"
    side = "long"
    max_positions = 1
    qty_type = "percent"
    quantity = 1.0

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        return np.zeros_like(cache.C, dtype=bool)

    def compile_scores(self, cache: SharedDataCache) -> np.ndarray:
        return np.ones_like(cache.C, dtype=np.float32)

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return False


def test_advanced_fast_defaults_to_strict_validation(monkeypatch) -> None:
    """P1.4: native/live default validation_mode is 'strict' (fail-closed)."""
    boundary_modes = _capture_boundary_validation_modes(monkeypatch)
    captured = _capture_cache_build_kwargs(monkeypatch)
    strategy = AdvancedStrategy(
        name="strict_default",
        side="long",
        entry_setup="C > O",
        exit_rule="bars_held >= 2",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,
    )

    run_backtest_advanced_fast(
        strategy,
        _make_df(),
        initial_capital=1000.0,
        options={"shared_indicators": False, "use_arrays_multi": True},
    )

    assert boundary_modes == ["strict"]
    assert any(call.get("validation_mode") == "off" for call in captured)


def test_advanced_fast_respects_explicit_warn_override(monkeypatch) -> None:
    boundary_modes = _capture_boundary_validation_modes(monkeypatch)
    captured = _capture_cache_build_kwargs(monkeypatch)
    strategy = AdvancedStrategy(
        name="warn_override",
        side="long",
        entry_setup="C > O",
        exit_rule="bars_held >= 2",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,
    )

    run_backtest_advanced_fast(
        strategy,
        _make_df(),
        initial_capital=1000.0,
        options={
            "shared_indicators": False,
            "use_arrays_multi": True,
            "data_validation_mode": "warn",
        },
    )

    assert boundary_modes == ["warn"]
    assert any(call.get("validation_mode") == "off" for call in captured)


def test_protocol_defaults_to_strict_validation(monkeypatch) -> None:
    """P1.4: native/live default validation_mode is 'strict' (fail-closed)."""
    captured = _capture_cache_build_kwargs(monkeypatch)

    run_backtest_protocol(
        _NoEntryProtocolStrategy(),
        _make_df(),
        initial_capital=1000.0,
        options={},
    )

    assert any(call.get("validation_mode") == "strict" for call in captured)


def test_protocol_respects_explicit_warn_override(monkeypatch) -> None:
    captured = _capture_cache_build_kwargs(monkeypatch)

    run_backtest_protocol(
        _NoEntryProtocolStrategy(),
        _make_df(),
        initial_capital=1000.0,
        options={"data_validation_mode": "warn"},
    )

    assert any(call.get("validation_mode") == "warn" for call in captured)


def test_advanced_fast_defaults_to_warn_symbol_skip(monkeypatch) -> None:
    captured = _capture_cache_build_kwargs(monkeypatch)
    strategy = AdvancedStrategy(
        name="warn_skip_default",
        side="long",
        entry_setup="C > O",
        exit_rule="bars_held >= 2",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,
    )

    run_backtest_advanced_fast(
        strategy,
        _make_df(),
        initial_capital=1000.0,
        options={"shared_indicators": False, "use_arrays_multi": True},
    )

    assert any(call.get("symbol_skip_mode") == "warn" for call in captured)


def test_advanced_fast_respects_explicit_symbol_skip_off(monkeypatch) -> None:
    captured = _capture_cache_build_kwargs(monkeypatch)
    strategy = AdvancedStrategy(
        name="skip_off_override",
        side="long",
        entry_setup="C > O",
        exit_rule="bars_held >= 2",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,
    )

    run_backtest_advanced_fast(
        strategy,
        _make_df(),
        initial_capital=1000.0,
        options={
            "shared_indicators": False,
            "use_arrays_multi": True,
            "symbol_skip_mode": "off",
        },
    )

    assert any(call.get("symbol_skip_mode") == "off" for call in captured)


def test_protocol_defaults_to_warn_symbol_skip(monkeypatch) -> None:
    captured = _capture_cache_build_kwargs(monkeypatch)

    run_backtest_protocol(
        _NoEntryProtocolStrategy(),
        _make_df(),
        initial_capital=1000.0,
        options={},
    )

    assert any(call.get("symbol_skip_mode") == "warn" for call in captured)


def test_protocol_respects_explicit_symbol_skip_off(monkeypatch) -> None:
    captured = _capture_cache_build_kwargs(monkeypatch)

    run_backtest_protocol(
        _NoEntryProtocolStrategy(),
        _make_df(),
        initial_capital=1000.0,
        options={"symbol_skip_mode": "off"},
    )

    assert any(call.get("symbol_skip_mode") == "off" for call in captured)


def test_photon_run_defaults_to_strict_validation_and_warn_symbol_skip(monkeypatch) -> None:
    """P1.4: native/live default validation_mode is 'strict' (fail-closed);
    symbol_skip_mode stays 'warn' (no finding requires flipping it)."""
    boundary_modes = _capture_boundary_validation_modes(monkeypatch)
    captured = _capture_cache_build_kwargs(monkeypatch)
    strategy = AdvancedStrategy(
        name="photon_default_policy",
        side="long",
        entry_setup="C > O",
        exit_rule="bars_held >= 2",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,
    )

    run_backtest_photon(
        strategy,
        _make_df(),
        initial_capital=1000.0,
        options={"engine": "photon"},
    )

    assert boundary_modes == ["strict"]
    assert any(call.get("validation_mode") == "off" for call in captured)
    assert any(call.get("symbol_skip_mode") == "warn" for call in captured)


def test_data_validation_policy_doc_tracks_current_contract() -> None:
    doc = (ROOT / "docs/reference/DATA_VALIDATION_AND_SYMBOL_SKIP_POLICY.md").read_text(encoding="utf-8")

    assert "run_backtest_advanced_fast" in doc
    assert "run_backtest_protocol" in doc
    assert 'warn` by default' in doc
    assert "recon_3way.py" in doc
    assert "strict` with `max_skipped_symbols=0`" in doc
    assert 'attrs["symbols_failed"]' in doc
    assert "tests/test_data_yfinance_synthetic_policy.py" in doc


def test_photon_run_respects_explicit_data_integrity_overrides(monkeypatch) -> None:
    boundary_modes = _capture_boundary_validation_modes(monkeypatch)
    captured = _capture_cache_build_kwargs(monkeypatch)
    strategy = AdvancedStrategy(
        name="photon_override_policy",
        side="long",
        entry_setup="C > O",
        exit_rule="bars_held >= 2",
        max_positions=1,
        qty_type="percent",
        quantity=1.0,
    )

    run_backtest_photon(
        strategy,
        _make_df(),
        initial_capital=1000.0,
        options={
            "engine": "photon",
            "data_validation_mode": "warn",
            "symbol_skip_mode": "off",
            "symbol_skip_threshold": 0.5,
            "max_skipped_symbols": 3,
        },
    )

    assert boundary_modes == ["warn"]
    assert any(call.get("validation_mode") == "off" for call in captured)
    assert any(call.get("symbol_skip_mode") == "off" for call in captured)
    assert any(call.get("symbol_skip_threshold") == 0.5 for call in captured)
    assert any(call.get("max_skipped_symbols") == 3 for call in captured)
