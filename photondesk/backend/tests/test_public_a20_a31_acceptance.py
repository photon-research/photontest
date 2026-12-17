"""Small public-path acceptance checks for managed A20 and A31 workflows."""

from __future__ import annotations

import ast
import csv
from pathlib import Path

import numpy as np
import pytest

from photondesk.models import SessionCreate, SessionUpdate
from photondesk.services.code_export import export_portfolio_config_to_python
from photondesk.services.session_store import SessionStore
from photondesk.db import get_connection, init_db
from photontest.app_services.adapters.photontest_adapter import run_full_backtest
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import (
    PortfolioConfig,
    StrategyConfig,
)


SYMBOL = "SYNTH"
INSTRUMENT_METADATA = {SYMBOL: {"price_currency": "USD", "point_value": 1}}


def _write_csv(path: Path, header: list[str], rows: list[tuple[object, ...]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _fine_rows(*, missing: set[tuple[int, int]] | None = None, zero_history: bool = False):
    missing = missing or set()
    rows = []
    for day in range(4):
        for bar, hour in enumerate((9, 10, 11)):
            if (day, bar) in missing:
                continue
            close = 100.0 + 100.0 * day + float(bar)
            volume = 0.0 if zero_history and day < 2 else 10.0 * (day + 1)
            rows.append(
                (
                    f"2025-01-{6 + day:02d} {hour:02d}:00",
                    SYMBOL,
                    close,
                    close,
                    close,
                    close,
                    volume,
                )
            )
    return rows


def _run_options(config: PortfolioConfig) -> dict:
    return {
        **dict(config.engine_options),
        "use_portfolio_config": True,
        "portfolio_config_json": config.to_json(),
    }


def _session_function_config(fine_csv: Path) -> PortfolioConfig:
    return PortfolioConfig(
        name="A31 managed acceptance",
        data_source=str(fine_csv),
        start_date="2025-01-06",
        end_date="2025-01-09",
        initial_capital=100_000.0,
        engine_options={
            "timeframe": "1h",
            "flexdata_timeframe": "1h",
            "bar_label": "end",
            "time_index_guard": "off",
            "liquidate_on_end": True,
            "bars_per_session": 3,
            "instrument_metadata_by_symbol": INSTRUMENT_METADATA,
        },
        strategies=[
            StrategyConfig(
                name="SessionFunctions",
                decision_timeframe="1h",
                entry_setup=(
                    "RelVol(2) > 0 and SameBarAvg(C, 2) > 0 "
                    "and MostRecent(C) > 0"
                ),
                exit_rule="False",
                entry_time="this_close",
                qty_type="shares",
                quantity=1,
                max_positions=1,
            ),
            # Keep the run genuinely mixed-clock while this inactive peer
            # leaves the session-function strategy's economics unchanged.
            StrategyConfig(
                name="InactiveDailyPeer",
                decision_timeframe="1d",
                entry_setup="False",
                exit_rule="False",
                qty_type="shares",
                quantity=1,
            ),
        ],
    )


def _run_session_function_case(fine_csv: Path):
    config = _session_function_config(fine_csv)
    return run_full_backtest(
        "a31-managed",
        RunSpec(
            config.name,
            config.data_source,
            config.start_date,
            config.end_date,
            config.initial_capital,
            _run_options(config),
        ),
    )


def _managed_config(fine_csv: Path, daily_csv: Path) -> PortfolioConfig:
    return PortfolioConfig(
        name="A20 managed acceptance",
        description="Saved descriptor-backed MTF test",
        data_source=str(fine_csv),
        start_date="2025-01-06",
        end_date="2025-01-07",
        initial_capital=100_000.0,
        engine_options={
            "timeframe": "1h",
            "flexdata_timeframe": "1h",
            "bar_label": "end",
            "bars_per_session": 2,
            "time_index_guard": "off",
            "liquidate_on_end": True,
            "fee_model": "commission",
            "instrument_metadata_by_symbol": INSTRUMENT_METADATA,
            "tf_data": {
                "1d": {
                    "data_source": str(daily_csv),
                    "start_date": "2025-01-03",
                    "end_date": "2025-01-07",
                    "options": {"bar_label": "end"},
                }
            },
        },
        strategies=[
            StrategyConfig(
                name="DailyWarmup",
                decision_timeframe="1d",
                entry_setup="C[1] > 500",
                exit_rule="False",
                entry_time="next_open",
                qty_type="shares",
                quantity=1,
                max_positions=1,
            )
        ],
    )


def _trade_economics(result):
    return [
        {
            key: trade.get(key)
            for key in (
                "symbol",
                "entry_timestamp",
                "entry_price",
                "exit_timestamp",
                "exit_price",
                "shares",
                "pnl",
            )
        }
        for trade in result.trades
    ]


def test_a20_saved_descriptor_reopen_edit_export_preserves_run_economics(tmp_path):
    """A saved managed descriptor survives edit/reopen and exported execution."""
    fine_csv = tmp_path / "fine.csv"
    daily_csv = tmp_path / "daily.csv"
    header = ["date", "symbol", "open", "high", "low", "close", "volume"]
    _write_csv(
        fine_csv,
        header,
        [
            ("2025-01-06 09:00", SYMBOL, 100, 100, 100, 100, 1),
            ("2025-01-06 10:00", SYMBOL, 101, 101, 101, 101, 1),
            ("2025-01-07 09:00", SYMBOL, 102, 102, 102, 102, 1),
            ("2025-01-07 10:00", SYMBOL, 103, 103, 103, 103, 1),
        ],
    )
    _write_csv(
        daily_csv,
        header,
        [
            ("2025-01-03", SYMBOL, 600, 600, 600, 600, 1),
            ("2025-01-06", SYMBOL, 601, 601, 601, 601, 1),
            ("2025-01-07", SYMBOL, 602, 602, 602, 602, 1),
        ],
    )
    config = _managed_config(fine_csv, daily_csv)

    db_path = tmp_path / "sessions.db"
    init_db(db_path)
    connection = get_connection(db_path)
    try:
        store = SessionStore(connection)
        saved = store.create(
            SessionCreate(
                name=config.name,
                portfolio_config=config.to_dict(),
                data_source=config.data_source,
                start_date=config.start_date,
                end_date=config.end_date,
            )
        )
        edited = dict(saved.portfolio_config)
        edited["description"] = "Edited after save"
        store.update(saved.id, SessionUpdate(portfolio_config=edited))
        reopened = store.get(saved.id)
    finally:
        connection.close()

    assert reopened is not None
    reopened_config = PortfolioConfig.from_dict(reopened.portfolio_config)
    descriptor = reopened_config.engine_options["tf_data"]["1d"]
    assert descriptor["data_source"] == str(daily_csv)
    assert descriptor["start_date"] == "2025-01-03"
    assert reopened_config.description == "Edited after save"

    direct = run_full_backtest(
        "a20-direct",
        RunSpec(
            reopened_config.name,
            reopened_config.data_source,
            reopened_config.start_date,
            reopened_config.end_date,
            reopened_config.initial_capital,
            _run_options(reopened_config),
        ),
    )
    code = export_portfolio_config_to_python(reopened_config.to_dict(), run_label="A20")
    ast.parse(code)
    namespace = {}
    exec(compile(code, "<a20-export>", "exec"), namespace)
    exported_spec = namespace["build_run_spec"]()
    exported = namespace["run_full_backtest"]("a20-export", exported_spec)

    assert _trade_economics(exported) == _trade_economics(direct)
    assert exported.entry_signal_matches == direct.entry_signal_matches
    np.testing.assert_allclose(
        exported.equity_curves["Combined"], direct.equity_curves["Combined"]
    )
    assert exported.input_manifest["metadata"]["tf_data_sources"]["1d"][
        "data_identity"
    ]["content_sha256"]


@pytest.mark.parametrize(
    ("missing", "zero_history", "expected_matches"),
    [
        (set(), False, 6),
        ({(1, 1)}, False, 4),
        ({(1, 2)}, False, 4),
        (set(), True, 3),
    ],
)
def test_a31_managed_session_functions_remain_causal_for_public_run(
    tmp_path, missing, zero_history, expected_matches
):
    """Managed hourly SameBar/RelVol respects missing and zero-history inputs."""
    fine_csv = tmp_path / "session-functions.csv"
    _write_csv(
        fine_csv,
        ["date", "symbol", "open", "high", "low", "close", "volume"],
        _fine_rows(missing=missing, zero_history=zero_history),
    )
    result = _run_session_function_case(fine_csv)

    assert result.entry_signal_matches == expected_matches
    assert len(result.trades) == 1
    assert result.trades[0]["shares"] == 1.0
    assert result.input_manifest["data_identity"]["row_count"] == len(
        _fine_rows(missing=missing, zero_history=zero_history)
    )


def test_a31_future_rows_do_not_change_prior_public_session_function_trade(tmp_path):
    """Changing a later session cannot alter the first eligible managed trade."""
    header = ["date", "symbol", "open", "high", "low", "close", "volume"]
    baseline_csv = tmp_path / "baseline.csv"
    mutated_csv = tmp_path / "mutated.csv"
    baseline_rows = _fine_rows()
    mutated_rows = [
        row[:-5] + (999.0, 999.0, 999.0, 999.0, 999.0)
        if str(row[0]).startswith("2025-01-09")
        else row
        for row in baseline_rows
    ]
    _write_csv(baseline_csv, header, baseline_rows)
    _write_csv(mutated_csv, header, mutated_rows)

    baseline = _run_session_function_case(baseline_csv)
    mutated = _run_session_function_case(mutated_csv)

    assert baseline.trades and mutated.trades
    for key in ("entry_timestamp", "entry_price", "shares"):
        assert mutated.trades[0][key] == baseline.trades[0][key]
