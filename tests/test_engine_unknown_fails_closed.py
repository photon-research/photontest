"""An unknown ``engine`` string must fail CLOSED — raise ``ValueError``.

Since 2026-07-30 there is nothing to fall through INTO: the V1/V0 bodies are removed
(`docs/specs/CLEANUP_PLAN_2026-07-30.md`), and this file's old mock-the-legacy-body checks
are replaced by pins on the new contract: unknown names refuse, removed names refuse with the
migration message, and the deprecated ``advanced_fast`` alias routes to the default V3
engine. The refusal/alias pins also live in ``tests/golden/test_v1_engine_removed.py``; this
copy guards the dispatcher's user-facing error text.
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast


def _df() -> pd.DataFrame:
    d = pd.date_range("2020-01-01", periods=10, freq="D", name="date")
    df = pd.DataFrame(
        {"O": 100.0, "H": 100.0, "L": 100.0, "C": 100.0, "V": 1000.0}, index=d
    )
    df["symbol"] = "AAA"
    return df.reset_index().set_index(["date", "symbol"]).sort_index()


def _strat() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="s", side="long", entry_setup="C > 0",
        exit_rule="BarsHeld >= 2", max_positions=1, qty_type="shares", quantity=1,
    )


def test_unknown_engine_raises_value_error():
    with pytest.raises(ValueError) as ei:
        run_backtest_advanced_fast(_strat(), _df(), 1000.0, {"engine": "bogus"})
    message = str(ei.value)
    assert "bogus" in message, "error message must name the unknown engine"
    assert "photon" in message.lower(), "error message must point at the real engine"


@pytest.mark.parametrize("name", ["v1", "legacy"])
def test_removed_engines_raise_with_migration_message(name):
    with pytest.raises(ValueError, match="removed on 2026-07-30"):
        run_backtest_advanced_fast(_strat(), _df(), 1000.0, {"engine": name})


def test_v2_still_raises_its_retirement_message():
    with pytest.raises(ValueError, match="retired"):
        run_backtest_advanced_fast(_strat(), _df(), 1000.0, {"engine": "v2"})


def test_advanced_fast_alias_runs_the_default_engine():
    result = run_backtest_advanced_fast(_strat(), _df(), 1000.0, {"engine": "advanced_fast"})
    default = run_backtest_advanced_fast(_strat(), _df(), 1000.0, {})
    assert result["final_equity"] == default["final_equity"]
