from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import (
    build_advanced_strategy_from_config,
    validate_portfolio_config,
)
from photontest.app_services.domain.portfolio_config import (
    PortfolioConfig,
    StrategyConfig,
)
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.python_strategy import PythonStrategy
from photontest.realtest_execution import _strategy_from_dict
from photontest.realtest_strategy_elements import strategy_element_disposition
from photontest.rts_import import import_rts


def _strategy(
    name: str,
    symbol: str,
    *,
    allow_no_volume: bool | None,
    exit_rule: str = "False",
    exit_time: str = "this_close",
) -> AdvancedStrategy:
    return AdvancedStrategy(
        name=name,
        side="long",
        symbols=[symbol],
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
        allow_no_volume=allow_no_volume,
        entry_setup="entry",
        exit_rule=exit_rule,
        exit_time=exit_time,
    )


def _run(
    matrices: dict[str, np.ndarray],
    strategies: list[AdvancedStrategy],
    *,
    rt_skip_zero_volume_fills: bool = False,
):
    symbols = ["AAA", "BBB"][: matrices["C"].shape[1]]
    portfolio = compile_portfolio(
        strategies,
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10_000.0,
        symbols=symbols,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            "use_prev_bar_for_entries": False,
            "liquidate_on_end": False,
            "rt_skip_zero_volume_fills": rt_skip_zero_volume_fills,
        },
    )
    return portfolio, state


def _matrices(*, flat: bool, rows: int = 2, columns: int = 2) -> dict[str, np.ndarray]:
    close = np.full((rows, columns), 100.0)
    high = close.copy() if flat else close + 1.0
    entry = np.zeros((rows, columns), dtype=bool)
    entry[0] = True
    return {
        "O": close.copy(),
        "H": high,
        "L": close.copy(),
        "C": close.copy(),
        "V": np.zeros((rows, columns)),
        "entry": entry,
        "exit": np.zeros((rows, columns), dtype=bool),
        "is_in_universe": np.ones((rows, columns), dtype=bool),
    }


def test_bar_fill_policies_round_trip_and_compile_without_truthy_coercion() -> None:
    config = StrategyConfig(
        name="policy",
        entry_setup="O > 0",
        exit_rule="False",
        allow_missing_bar=False,
        allow_no_volume=False,
    )

    restored = StrategyConfig.from_dict(config.to_dict())
    strategy = build_advanced_strategy_from_config(restored)
    portfolio = compile_portfolio(
        [strategy],
        _matrices(flat=True, columns=1),
        options={"use_prev_bar_for_entries": False},
        initial_capital=1_000.0,
    )

    assert restored.allow_missing_bar is False
    assert restored.allow_no_volume is False
    assert strategy.allow_missing_bar is False
    assert strategy.allow_no_volume is False
    assert portfolio.strategies[0].allow_missing_bar is False
    assert portfolio.strategies[0].allow_no_volume is False
    with pytest.raises(ValueError, match="allow_no_volume must be True, False, or None"):
        StrategyConfig(name="bad", allow_no_volume="False")  # type: ignore[arg-type]


def test_flat_zero_volume_same_event_uses_each_strategy_policy() -> None:
    _portfolio, state = _run(
        _matrices(flat=True),
        [
            _strategy("blocked", "AAA", allow_no_volume=False),
            _strategy("allowed", "BBB", allow_no_volume=True),
        ],
    )

    assert bool(state.active[0, 0]) is False
    assert bool(state.active[1, 1]) is True


def test_nonflat_zero_volume_is_executable_under_false_and_true() -> None:
    _portfolio, state = _run(
        _matrices(flat=False),
        [
            _strategy("native_false", "AAA", allow_no_volume=False),
            _strategy("native_true", "BBB", allow_no_volume=True),
        ],
    )

    assert bool(state.active[0, 0]) is True
    assert bool(state.active[1, 1]) is True


@pytest.mark.parametrize(
    ("global_skip", "expected_active"),
    [(False, True), (True, False)],
)
def test_none_preserves_global_python_zero_volume_policy(
    global_skip: bool, expected_active: bool
) -> None:
    _portfolio, state = _run(
        _matrices(flat=False, columns=1),
        [_strategy("inherited", "AAA", allow_no_volume=None)],
        rt_skip_zero_volume_fills=global_skip,
    )

    assert bool(state.active[0, 0]) is expected_active


def test_flat_zero_volume_exit_uses_each_strategy_policy() -> None:
    matrices = _matrices(flat=True, rows=3)
    matrices["V"][0] = 1_000.0
    matrices["exit"][1] = True
    _portfolio, state = _run(
        matrices,
        [
            _strategy("blocked", "AAA", allow_no_volume=False, exit_rule="exit"),
            _strategy("allowed", "BBB", allow_no_volume=True, exit_rule="exit"),
        ],
    )

    assert bool(state.active[0, 0]) is True
    assert bool(state.active[1, 1]) is False
    assert state.trades[1][0]["exit_date"] == 1


def test_nonflat_zero_volume_exit_is_executable_when_policy_is_false() -> None:
    matrices = _matrices(flat=False, rows=3, columns=1)
    matrices["V"][0, 0] = 1_000.0
    matrices["exit"][1, 0] = True
    _portfolio, state = _run(
        matrices,
        [_strategy("native_false", "AAA", allow_no_volume=False, exit_rule="exit")],
    )

    assert bool(state.active[0, 0]) is False
    assert state.trades[0][0]["exit_date"] == 1


def test_allow_no_volume_does_not_authorize_missing_entry_or_exit_quotes() -> None:
    entry_matrices = _matrices(flat=True, columns=1)
    for field in ("O", "H", "L", "C"):
        entry_matrices[field][0, 0] = np.nan
    _portfolio, entry_state = _run(
        entry_matrices,
        [_strategy("entry", "AAA", allow_no_volume=True)],
    )
    assert bool(entry_state.active[0, 0]) is False

    exit_matrices = _matrices(flat=True, rows=4, columns=1)
    exit_matrices["V"][0, 0] = 1_000.0
    exit_matrices["exit"][1, 0] = True
    exit_matrices["O"][2, 0] = np.nan
    _portfolio, exit_state = _run(
        exit_matrices,
        [
            _strategy(
                "exit",
                "AAA",
                allow_no_volume=True,
                exit_rule="exit",
                exit_time="next_open",
            )
        ],
    )
    assert exit_state.trades[0][0]["exit_date"] == 3
    assert exit_state.trades[0][0]["raw_exit_price"] == pytest.approx(100.0)


def test_rts_import_maps_literals_and_preserves_omitted_compatibility(tmp_path: Path) -> None:
    script = tmp_path / "policies.rts"
    script.write_text(
        "\n".join(
            [
                "Strategy: ExplicitFalse",
                "    EntrySetup: True",
                "    ExitRule: False",
                "    AllowMissingBar: False",
                "    AllowNoVolume: False",
                "Strategy: ExplicitTrue",
                "    EntrySetup: True",
                "    ExitRule: False",
                "    AllowMissingBar: True",
                "    AllowNoVolume: True",
                "Strategy: Omitted",
                "    EntrySetup: True",
                "    ExitRule: False",
            ]
        ),
        encoding="utf-8",
    )

    raw, notes = import_rts(script)
    assert not [note for note in notes if note.level == "error"]
    by_name = {strategy["name"]: strategy for strategy in raw["strategies"]}
    assert by_name["ExplicitFalse"]["allow_missing_bar"] is False
    assert by_name["ExplicitFalse"]["allow_no_volume"] is False
    assert by_name["ExplicitTrue"]["allow_missing_bar"] is True
    assert by_name["ExplicitTrue"]["allow_no_volume"] is True
    assert "allow_missing_bar" not in by_name["Omitted"]
    assert "allow_no_volume" not in by_name["Omitted"]
    assert _strategy_from_dict(by_name["ExplicitFalse"], parameters={}).allow_no_volume is False
    assert strategy_element_disposition("AllowMissingBar").disposition == "mapped"
    assert strategy_element_disposition("AllowNoVolume").disposition == "mapped"


def test_rts_import_rejects_nonliteral_policy_values(tmp_path: Path) -> None:
    script = tmp_path / "invalid.rts"
    script.write_text(
        "\n".join(
            [
                "Strategy: Bad",
                "    EntrySetup: True",
                "    ExitRule: False",
                "    AllowNoVolume: 1",
            ]
        ),
        encoding="utf-8",
    )

    _raw, notes = import_rts(script)
    errors = [note for note in notes if note.level == "error"]
    assert any("literal True or False" in note.message for note in errors)


class _PythonPolicyStrategy(PythonStrategy):
    name = "python_policy"
    qty_type = "money"
    quantity = 1_000.0
    max_positions = 1

    def compile_entries(self, cache):
        entries = np.zeros_like(cache.C, dtype=bool)
        entries[0] = True
        return entries

    def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return False


def test_policy_fields_fail_closed_on_live_paths_and_run_for_python_strategies() -> None:
    config = PortfolioConfig(
        name="bar_policy",
        strategies=[
            StrategyConfig(
                name="bar_policy",
                entry_setup="C > 0",
                exit_rule="False",
                allow_no_volume=True,
            )
        ],
    )
    validation = validate_portfolio_config(config, live_safe=True)
    assert any(
        "allow_missing_bar/allow_no_volume" in error
        for error in validation["errors"]
    )

    # A Python strategy's AllowNoVolume runs on the engine (the removed Python loop refused it):
    # a flat zero-volume bar fills only when the strategy allows it.
    index = pd.MultiIndex.from_product(
        [pd.date_range("2025-01-01", periods=3, freq="D"), ["AAA"]], names=["date", "symbol"]
    )
    frame = pd.DataFrame({"O": 30.0, "H": 30.0, "L": 30.0, "C": 30.0, "V": 0.0}, index=index)
    frame.attrs.update(
        account_model="usd_cash_equities", python_worker_boundary="diagnostic_in_process",
        instrument_metadata_by_symbol={"AAA": {"price_currency": "USD", "point_value": 1}},
    )
    trades = {}
    for allow in (False, True):
        strategy = _PythonPolicyStrategy()
        strategy.allow_no_volume = allow
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the stale-price note on a flat zero-volume tail
            result = run_backtest_protocol(strategy, frame, 100_000.0, options={"liquidate_on_end": True})
        trades[allow] = len(result["trades"])
    assert trades == {False: 0, True: 1}
