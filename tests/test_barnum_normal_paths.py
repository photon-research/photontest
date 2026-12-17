from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import (
    _compile_probe_portfolio,
    probe_entry_signal_matches,
    run_full_backtest,
)
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.app_services.services.run_spec_builder import (
    build_run_spec_from_portfolio,
)
from photontest.engine import run_backtest as run_backtest_photon
from photontest.rts_import import import_rts


FIXTURES = Path(__file__).parent / "fixtures" / "rts_compatibility"


def _late_listing_with_missing_row() -> pd.DataFrame:
    rows = [
        ("2025-01-06", "AAA", 100.0),
        ("2025-01-07", "AAA", 101.0),
        ("2025-01-09", "AAA", 103.0),
        ("2025-01-07", "BBB", 200.0),
        ("2025-01-08", "BBB", 201.0),
        ("2025-01-09", "BBB", 202.0),
    ]
    frame = pd.DataFrame(rows, columns=["date", "symbol", "C"])
    for name in ("O", "H", "L"):
        frame[name] = frame["C"]
    frame["V"] = 1_000.0
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index(["date", "symbol"])[
        ["O", "H", "L", "C", "V"]
    ].sort_index()
    frame.attrs.update(timeframe="1d", bar_label="close")
    return frame


def _strategy() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="bar-number",
        side="long",
        entry_setup="bar_num == 1",
        exit_rule="False",
        setup_score="bar_num",
        max_positions=2,
        qty_type="shares",
        quantity=1.0,
        entry_time="this_close",
        exit_time="this_close",
    )


EXPECTED_BAR_NUM = np.array(
    [[1.0, 0.0], [2.0, 1.0], [0.0, 2.0], [3.0, 3.0]],
    dtype=np.float64,
)


@pytest.mark.parametrize("use_library_data_block", [False, True])
def test_direct_normal_path_uses_per_symbol_barnum_for_both_aliases(
    monkeypatch, use_library_data_block: bool
) -> None:
    import photontest.engine.run as run_module

    captured: dict[str, np.ndarray] = {}

    class _CapturedMatrices(Exception):
        pass

    def _capture_compile(_strategies, matrices, *_args, **_kwargs):
        captured.update(matrices)
        raise _CapturedMatrices

    monkeypatch.setattr(run_module, "compile_portfolio", _capture_compile)
    with pytest.raises(_CapturedMatrices):
        run_backtest_photon(
            _strategy(),
            _late_listing_with_missing_row(),
            10_000.0,
            {
                "use_library_data_block": use_library_data_block,
            },
        )

    np.testing.assert_array_equal(captured["BarNum"], EXPECTED_BAR_NUM)
    np.testing.assert_array_equal(captured["bar_num"], EXPECTED_BAR_NUM)
    assert captured["BarNum"] is captured["bar_num"]


@pytest.mark.parametrize("use_library_data_block", [False, True])
def test_managed_probe_uses_per_symbol_barnum_without_mutating_source(
    use_library_data_block: bool,
) -> None:
    frame = _late_listing_with_missing_row()
    source_before = frame.copy(deep=True)

    compiled = _compile_probe_portfolio(
        _strategy(),
        frame,
        engine_options={"use_library_data_block": use_library_data_block},
    )
    probe = probe_entry_signal_matches(
        _strategy(),
        frame,
        max_dates=100,
        engine_options={"use_library_data_block": use_library_data_block},
    )

    np.testing.assert_array_equal(
        compiled.strategies[0].entry_signals,
        EXPECTED_BAR_NUM == 1.0,
    )
    assert probe["entry_matches"] == 2
    assert probe["symbols_with_matches"] == 2
    pd.testing.assert_frame_equal(frame, source_before)


@pytest.mark.parametrize(
    "fixture_name", ["late_listing.rts", "late_listing_running_top.rts"]
)
def test_normal_rts_late_listing_fixture_enters_each_symbols_first_bar(
    fixture_name: str,
) -> None:
    config, notes = import_rts(FIXTURES / fixture_name)
    assert not [note for note in notes if note.level == "error"]
    spec, _warnings, errors = build_run_spec_from_portfolio(
        PortfolioConfig.from_dict(config),
        extra_options={
            "time_index_guard": "off",
            "instrument_metadata_by_symbol": {
                symbol: {"price_currency": "USD", "point_value": 1.0}
                for symbol in ("AAA", "BBB")
            },
        },
    )
    assert not errors

    result = run_full_backtest(f"bar-num-{fixture_name}", spec)

    assert [(trade["strategy"], trade["symbol"]) for trade in result.trades] == [
        ("Probe", "AAA"),
        ("Probe", "BBB"),
    ]
