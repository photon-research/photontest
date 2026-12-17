"""P1: the cost ladder reruns one strategy at 0x / 1x / 2x costs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.metrics import MetricsCalculator
from photontest.research.cost_ladder import run_cost_ladder, scale_costs

INITIAL = 1_000_000.0


def _panel(bars: int = 60) -> pd.DataFrame:
    rows = []
    for s_i, sym in enumerate(("AAA", "BBB")):
        base = 50.0 + 10.0 * s_i
        for i in range(bars):
            c = base + np.sin(i / 3.0 + s_i) * 3.0 + i * 0.1
            rows.append((pd.Timestamp("2021-01-01") + pd.Timedelta(days=i), sym,
                         c - 0.2, c + 0.6, c - 0.6, c, 1_000_000.0))
    return (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
            .set_index(["date", "symbol"]).sort_index())


def _strategy() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="solo", side="long", entry_setup="C > C[1]", exit_rule="bars_held >= 3",
        max_positions=2, qty_type="percent", quantity=0.3,
    )


COSTS = {"liquidate_on_end": True, "fee_model": "commission", "commission_fixed": 5.0,
         "slippage_bps": 5.0}


def test_scale_costs_multiplies_only_cost_keys():
    options = {"commission_fixed": 5.0, "slippage_bps": 4, "entry_fee_rate": 1.0,
               "liquidate_on_end": True, "fee_model": "commission"}
    assert scale_costs(options, 2) == {
        "commission_fixed": 10.0, "slippage_bps": 8.0, "entry_fee_rate": 2.0,
        "liquidate_on_end": True, "fee_model": "commission",
    }
    assert scale_costs(options, 0)["commission_fixed"] == 0.0
    assert options["commission_fixed"] == 5.0  # input untouched
    with pytest.raises(ValueError):
        scale_costs(options, -1)


def test_ladder_rows_zero_cost_plain_run_and_double_cost():
    data = _panel()
    table = run_cost_ladder(_strategy(), data, INITIAL, COSTS)
    assert list(table.index) == [0.0, 1.0, 2.0]
    assert list(table.columns) == ["NetProfit", "CAGR", "Sharpe", "MaxDD", "Turnover",
                                   "TotalCosts", "CostDragPctYr"]

    assert table.loc[0.0, "TotalCosts"] == 0.0

    plain = run_backtest_advanced_fast([_strategy()], data, INITIAL, dict(COSTS))
    plain = plain[0] if isinstance(plain, list) else plain
    expected = MetricsCalculator(plain).calculate_all()
    for column, key in (("NetProfit", "NetProfit"), ("CAGR", "ROR"), ("Sharpe", "Sharpe"),
                        ("MaxDD", "MaxDD"), ("TotalCosts", "TotalCosts")):
        assert table.loc[1.0, column] == expected[key], column

    assert table.loc[1.0, "TotalCosts"] > 0.0
    assert table.loc[2.0, "TotalCosts"] == pytest.approx(2 * table.loc[1.0, "TotalCosts"], rel=0.05)
    assert table.loc[0.0, "NetProfit"] > table.loc[1.0, "NetProfit"] > table.loc[2.0, "NetProfit"]


def test_cli_cost_ladder_mode_writes_table(tmp_path: Path, capsys):
    from photontest.research.cli import main

    dates = pd.date_range("2024-01-01", periods=80, freq="D")
    close = [100.0 + i * 0.25 for i in range(len(dates))]
    pd.DataFrame({"date": dates, "open": [v - 0.1 for v in close], "high": [v + 0.2 for v in close],
                  "low": [v - 0.2 for v in close], "close": close, "volume": [1000] * len(dates)},
                 ).to_csv(tmp_path / "bars.csv", index=False)
    config = {
        "mode": "cost-ladder",
        "portfolio": {
            "schema_version": "photontest.portfolio.v1", "name": "ladder_cli",
            "data_source": "bars.csv", "start_date": "2024-01-01", "end_date": "2024-04-01",
            "strategies": [{"name": "trend", "side": "long", "entry_setup": "C > 0",
                            "exit_rule": "bars_held >= 5", "max_positions": 1,
                            "qty_type": "percent", "quantity": 0.5, "indicators": []}],
        },
        "engine_options": {"fee_model": "commission", "commission_fixed": 2.0},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "out"
    assert main(["--config", str(path), "--output", str(output), "--multipliers", "0,1,3"]) == 0
    result = json.loads(capsys.readouterr().out)
    table = pd.read_csv(result["results"], index_col=0)
    assert list(table.index) == [0.0, 1.0, 3.0]
    assert table.loc[0.0, "TotalCosts"] == 0.0
    assert table.loc[3.0, "TotalCosts"] == pytest.approx(3 * table.loc[1.0, "TotalCosts"])


@pytest.mark.parametrize("flag", [True, "true"])
def test_ladder_refuses_event_realism(flag):
    # Event-realism spread/participation/borrow costs are not engine cost options, and
    # participation_bps also gates zero-volume fills, so a 0x rung could not zero them.
    with pytest.raises(ValueError, match="cost_ladder does not support event_realism"):
        run_cost_ladder(_strategy(), _panel(), INITIAL, {**COSTS, "event_realism": flag})


@pytest.mark.parametrize("fields", [
    {"slippage": "0.001 * fill_price"},
    {"open_slip": "0.002 * fill_price", "close_slip": "0.002 * fill_price"},
    {"commission": "0.01 * Shares"},
    {"commission_fixed": 5.0},
    {"commission_rate": 3.0},
    {"entry_commission_rate": 2.0, "exit_commission_rate": 4.0},
], ids=lambda fields: "+".join(fields))
def test_ladder_scales_strategy_level_costs(fields):
    # PTA-01: costs set on the strategy (and per-strategy commission from portfolio configs)
    # override the engine options, so scaling only the options left every rung identical.
    data = _panel()
    options = {"liquidate_on_end": True, "fee_model": "commission"}
    strategy = AdvancedStrategy.from_base(_strategy(), **fields)
    table = run_cost_ladder(strategy, data, INITIAL, options)

    assert all(getattr(strategy, key) == value for key, value in fields.items())  # caller untouched
    plain = run_backtest_advanced_fast([AdvancedStrategy.from_base(_strategy(), **fields)], data,
                                       INITIAL, dict(options))
    plain = plain[0] if isinstance(plain, list) else plain
    expected = MetricsCalculator(plain).calculate_all()
    assert table.loc[1.0, "NetProfit"] == expected["NetProfit"]
    assert table.loc[1.0, "TotalCosts"] == expected["TotalCosts"] > 0.0
    assert table.loc[0.0, "TotalCosts"] == 0.0
    assert table.loc[2.0, "TotalCosts"] == pytest.approx(2 * table.loc[1.0, "TotalCosts"], rel=0.05)


def test_ladder_refuses_python_strategy_slippage_hook():
    from photontest.python_strategy import PythonStrategy

    class Slipping(PythonStrategy):
        name = "py"

        def evaluate_slippage(self, bar, symbol_idx, fill_price, bars_held, arrays):
            return 0.01

    with pytest.raises(ValueError, match="slippage hook"):
        run_cost_ladder(Slipping(), _panel(), INITIAL, COSTS)
