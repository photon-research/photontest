"""Offline managed daily-history example with a fine hourly execution source.

The Daily strategy uses an independently loaded daily CSV for its prior-close
condition, while the four-row hourly CSV supplies the execution bars.  This is
an authoring and warmup demonstration, not performance evidence.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest.app_services.adapters.photontest_adapter import run_full_backtest
from photontest.app_services.domain.models import ResultModel, RunSpec
from photontest.app_services.domain.portfolio_config import (
    PortfolioConfig,
    StrategyConfig,
)


SYMBOL = "SYNTH"
INITIAL_CAPITAL = 100_000.0
INSTRUMENT_METADATA = {
    SYMBOL: {"price_currency": "USD", "point_value": 1},
}


def _write_csv(path: Path, rows: Iterable[tuple[Any, ...]]) -> None:
    """Write the normal local multi-symbol OHLCV CSV shape."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "symbol", "open", "high", "low", "close", "volume"])
        writer.writerows(rows)


def _portfolio(fine_csv: Path) -> PortfolioConfig:
    return PortfolioConfig(
        name="ManagedDailyHistory",
        initial_capital=INITIAL_CAPITAL,
        account_model="usd_cash_equities",
        data_source=str(fine_csv),
        start_date="2025-01-06",
        end_date="2025-01-07",
        engine_options={
            "instrument_metadata_by_symbol": INSTRUMENT_METADATA,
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
                commission_fixed=0.5,
            )
        ],
    )


def _run_spec(fine_csv: Path, daily_csv: Path) -> RunSpec:
    config = _portfolio(fine_csv)
    options = {
        "use_portfolio_config": True,
        "portfolio_config_json": config.to_json(),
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
    }
    return RunSpec(
        portfolio_name=config.name,
        data_source=str(fine_csv),
        start_date="2025-01-06",
        end_date="2025-01-07",
        initial_capital=INITIAL_CAPITAL,
        engine_options=options,
    )


def run_example() -> ResultModel:
    """Create the two CSVs and run the canonical managed adapter pipeline."""
    with TemporaryDirectory(prefix="photontest-managed-daily-") as raw_tmp:
        tmp = Path(raw_tmp)
        fine_csv = tmp / "fine.csv"
        daily_csv = tmp / "daily.csv"
        _write_csv(
            fine_csv,
            [
                ("2025-01-06 09:00", SYMBOL, 100, 100, 100, 100, 1),
                ("2025-01-06 10:00", SYMBOL, 101, 101, 101, 101, 1),
                ("2025-01-07 09:00", SYMBOL, 102, 102, 102, 102, 1),
                ("2025-01-07 10:00", SYMBOL, 103, 103, 103, 103, 1),
            ],
        )
        _write_csv(
            daily_csv,
            [
                ("2025-01-03", SYMBOL, 600, 600, 600, 600, 1),
                ("2025-01-06", SYMBOL, 101, 101, 101, 101, 1),
                ("2025-01-07", SYMBOL, 103, 103, 103, 103, 1),
            ],
        )
        return run_full_backtest(
            "managed-daily-history-example",
            _run_spec(fine_csv, daily_csv),
        )


def main() -> None:
    result = run_example()
    trade = result.trades[0]
    print("Managed daily-history example; authoring and warmup mechanics only.")
    print(
        f"{trade['entry_timestamp']} entry at {trade['entry_price']:g}; "
        f"{len(result.trades)} trade(s)"
    )
    source = result.input_manifest["metadata"]["tf_data_sources"]["1d"]
    print(
        f"daily source warmup: {source['date_start']} -> {source['date_end']}; "
        f"content_sha256={source['data_identity']['content_sha256']}"
    )


if __name__ == "__main__":
    main()
