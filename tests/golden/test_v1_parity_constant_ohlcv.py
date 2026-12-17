"""V1 parity anchor (frozen): constant-OHLCV final equity must survive V1 deletion.

Mirrors tests/test_engine_parity_photon.py but freezes the expected value as a
committed golden, so removing the V1 code path cannot silently change V3 output.
"""
from __future__ import annotations

import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from tests.golden.conftest import load_or_regen


def _constant_ohlcv(n_bars: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_bars, freq="D", name="date")
    df = pd.DataFrame(
        {"O": 100.0, "H": 100.0, "L": 100.0, "C": 100.0, "V": 1000.0}, index=dates
    )
    df["symbol"] = "AAA"
    return df.reset_index().set_index(["date", "symbol"]).sort_index()


def _strategy() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="parity_photon", side="long", entry_setup="C > 0",
        exit_rule="BarsHeld >= 2", exit_time="this_close",  # pinned pre-2026-07-30 default
        max_positions=1, qty_type="shares", quantity=1,
    )


def test_v3_matches_frozen_v1_constant_ohlcv():
    df = _constant_ohlcv()
    out = run_backtest([_strategy()], df, initial_capital=1000.0)
    res = out[0] if isinstance(out, list) else out
    produced = {
        "final_equity": float(res["final_equity"]),
        "n_bars": int(len(res["portfolio_equity_curve"])),
        "n_trades": int(len(res["trades"])),
    }
    golden = load_or_regen("v1_parity_constant_ohlcv", produced)
    assert produced["n_bars"] == golden["n_bars"]
    assert produced["n_trades"] == golden["n_trades"]
    assert abs(produced["final_equity"] - golden["final_equity"]) < 1e-9
