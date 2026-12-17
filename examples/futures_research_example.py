"""Bounded contract-level futures research example.

This intentionally uses one named contract and synthetic daily bars. It demonstrates
the account model and contract multiplier without pretending to model a continuous
series, contract selection, held-position rolling, session-specific fills, or margin
calls. Replace the data only after defining those economics explicitly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.python_strategy import PythonStrategy
from photontest.shared_cache import SharedDataCache


class FuturesPulse(PythonStrategy):
    name = "futures_pulse"
    side = "long"
    max_positions = 1
    qty_type = "shares"
    quantity = 1

    def compile_entries(self, cache: SharedDataCache) -> np.ndarray:
        signals = np.zeros_like(cache.C, dtype=bool)
        signals[5::10] = True
        return signals

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return bars_held >= 4


def synthetic_contract_bars() -> pd.DataFrame:
    dates = pd.date_range("2024-03-01", periods=45, freq="B")
    close = 5_000.0 + np.linspace(0.0, 80.0, len(dates)) + 12.0 * np.sin(
        np.arange(len(dates)) / 3.0
    )
    frame = pd.DataFrame(
        {
            "date": dates,
            "symbol": "ESM24",
            "O": close - 1.0,
            "H": close + 4.0,
            "L": close - 4.0,
            "C": close,
            "V": 100_000.0,
        }
    ).set_index(["date", "symbol"])
    # Direct Python strategies are diagnostic/in-process unless promoted through
    # the registered worker boundary.
    frame.attrs["python_worker_boundary"] = "diagnostic_in_process"
    return frame


def main() -> None:
    result = run_backtest_protocol(
        FuturesPulse(),
        synthetic_contract_bars(),
        initial_capital=1_000_000.0,
        options={
            "market": "futures",
            "bars_per_session": 1,
            "account_model": "usd_futures_margin",
            "point_value": 50.0,
            "instrument_metadata_by_symbol": {
                "ESM24": {
                    "price_currency": "USD",
                    "point_value": 50.0,
                    "tick_size": 0.25,
                }
            },
            # A named contract has no implicit continuous-series roll. A real
            # continuous series must declare its adjustment and roll-cost source.
            "continuous_futures_policy": "not_applicable",
            "roll_cost_policy": "none",
            "liquidate_on_end": True,
        },
    )
    print(
        f"trades={len(result['trades'])} final_equity={result['final_equity']:.2f} "
        f"account_model={result['input_manifest']['account_model']}"
    )


if __name__ == "__main__":
    main()
