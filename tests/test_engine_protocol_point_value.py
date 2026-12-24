"""Contract-dollar accounting for Python order strategies on the engine."""
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.python_strategy import PythonStrategy
from photontest.shared_cache import SharedDataCache


EXAMPLE = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples" / "futures_research_example.py")
)


def _options(point_value=50.0):
    return {
        "market": "futures",
        "bars_per_session": 1,
        "account_model": "usd_futures_margin",
        "point_value": point_value,
        "instrument_metadata_by_symbol": {
            "ESM24": {"price_currency": "USD", "point_value": point_value},
        },
        "liquidate_on_end": True,
        # Two strategies trade the one contract in the multi-strategy cases.
        "allow_multi_strategy_same_symbol": True,
    }


@pytest.mark.parametrize("multi", [False, True])
def test_review_contract_pnl_and_first_mark(multi):
    strategy = EXAMPLE["FuturesPulse"]()
    raw = run_backtest_protocol(
        [strategy, EXAMPLE["FuturesPulse"]()] if multi else strategy,
        EXAMPLE["synthetic_contract_bars"](),
        initial_capital=1_000_000.0, options=_options(),
    )
    result = raw[0] if multi else raw
    initial = 500_000.0 if multi else 1_000_000.0
    expected_pnl = [value * 50 for value in [-5.92578125, 21.5224609375, -7.50634765625, 22.0390625]]
    assert len(result["trades"]) == 4
    assert [trade["shares"] for trade in result["trades"]] == [1.0] * 4
    assert [trade["pnl"] for trade in result["trades"]] == pytest.approx(expected_pnl)
    assert sum(trade["pnl"] for trade in result["trades"]) == pytest.approx(1506.4697265625)
    assert result["final_equity"] == pytest.approx(initial + 1506.4697265625)
    assert result["equity_curve"][6] == initial + 50.0
    if multi:
        assert raw[-1]["final_equity"] == pytest.approx(1_003_012.939453125)
        assert raw[-1]["equity_curve"][6] == 1_000_100.0


def test_stock_economics_are_unchanged():
    options = _options(1.0)
    options.update(market="equity", account_model="usd_cash_equities")
    options.pop("point_value")
    result = run_backtest_protocol(
        EXAMPLE["FuturesPulse"](), EXAMPLE["synthetic_contract_bars"](),
        initial_capital=1_000_000.0, options=options,
    )
    assert [trade["pnl"] for trade in result["trades"]] == [
        -5.92578125, 21.5224609375, -7.50634765625, 22.0390625,
    ]
    assert result["final_equity"] == 1_000_030.1293945312
    assert result["equity_curve"][6] == 1_000_001.0


class MoneyProbe(PythonStrategy):
    name = "money_probe"
    max_positions = 1
    qty_type = "shares"
    quantity = 1.0
    slip = 0.0
    entry_kind = "market"
    exit_kind = "end"

    def compile_entries(self, cache):
        signals = np.zeros_like(cache.C, dtype=bool)
        signals[0] = True
        return signals

    def on_exit(self, ctx):
        self.last_context = ctx
        return self.exit_kind == "market"

    def compile_entry_limits(self, cache):
        return np.full_like(cache.C, 100.0) if self.entry_kind == "limit" else None

    def compile_entry_stops(self, cache):
        return np.full_like(cache.C, 100.0) if self.entry_kind == "stop" else None

    # Levels start the bar after the entry (bars_held 0 prices the entry bar itself).
    def evaluate_exit_stop(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return 101.0 if self.exit_kind == "stop" and bars_held >= 1 else None

    def evaluate_exit_limit(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return 104.0 if self.exit_kind == "limit" and bars_held >= 1 else None

    def evaluate_slippage(self, bar, symbol_idx, fill_price, bars_held, arrays):
        return self.slip


def _probe_panel():
    frame = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=4, freq="B"),
        "symbol": "ESM24",
        "O": [100.0, 100.0, 102.0, 104.0],
        "H": [102.0, 103.0, 105.0, 107.0],
        "L": [98.0, 98.0, 100.0, 102.0],
        "C": [100.0, 101.0, 103.0, 105.0],
        "V": 100_000.0,
    }).set_index(["date", "symbol"])
    frame.attrs["python_worker_boundary"] = "diagnostic_in_process"
    return frame


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("side", ["long", "short"])
def test_open_marks_cash_callbacks_and_excursions(multi, side):
    strategy = MoneyProbe()
    strategy.side = side
    strategies = [strategy]
    if multi:
        other = MoneyProbe()
        other.side = side
        strategies.append(other)
    raw = run_backtest_protocol(
        strategies if multi else strategy, _probe_panel(), initial_capital=100_000.0,
        options={**_options(), "liquidate_on_end": False},
    )
    result = raw[0] if multi else raw
    initial = 50_000.0 if multi else 100_000.0
    sign = 1 if side == "long" else -1
    count = 2 if multi else 1
    assert result["final_equity"] == initial + sign * 250
    account = raw[-1] if multi else raw  # the PORTFOLIO row holds the account in a portfolio
    assert account["final_equity"] == 100_000 + count * sign * 250
    assert account["account_summary"]["free_cash"] == 100_000 - count * sign * 5000
    # The last exit decision is at the close of bar 2 (close 103); bar 3 is the data's last bar.
    context = strategy.last_context
    assert context.bar == 2
    assert context.unrealized_pnl == sign * 150
    assert context.positions[0].unrealized_pnl == sign * 150
    assert context.cash == 100_000 - count * sign * 5000
    assert context.equity == 100_000 + count * sign * 150


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("qty_type,quantity,contracts", [
    ("shares", 2.0, 2.0), ("money", 10_000.0, 2.0),
    ("percent", 0.1, 2.0), ("fraction", 0.1, 2.0),
])
def test_contract_and_notional_sizing(multi, qty_type, quantity, contracts):
    strategy = MoneyProbe()
    strategy.qty_type, strategy.quantity = qty_type, quantity
    raw = run_backtest_protocol(
        [strategy, MoneyProbe()] if multi else strategy,
        _probe_panel(), initial_capital=100_000.0, options=_options(),
    )
    result = raw[0] if multi else raw
    assert result["trades"][0]["shares"] == contracts
    assert result["trades"][0]["pnl"] == contracts * 250


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("entry_kind", ["market", "limit", "stop"])
def test_costs_use_driver_units_and_affordability(multi, entry_kind):
    strategy = MoneyProbe()
    strategy.quantity = 20
    strategy.slip = 0.25
    strategy.entry_kind = entry_kind
    options = {**_options(), "fee_model": "commission",
               "commission_rate": 100.0, "commission_fixed": 1.0, "track_excursions": True}
    # Cash funds exactly 10 contracts at the slipped fill price before fees. An all-cash
    # entry sizes so principal plus the entry fee fit the cash (no QtyRound, so the grid
    # is fractional): the largest q with q*100.25*50 + (q*100.25*50*0.01 + 1) <= cash.
    initial = 10 * 100.25 * 50
    raw = run_backtest_protocol(
        [strategy, MoneyProbe()] if multi else strategy,
        _probe_panel(), initial_capital=initial, options=options,
    )
    result = raw[0] if multi else raw
    trade = result["trades"][0]
    shares = (initial - 1) / (100.25 * 50 * 1.01)
    assert trade["shares"] == pytest.approx(shares)
    assert trade["entry_price"] == 100.25
    assert trade["exit_price"] == 104.75
    assert trade["gross_pnl"] == pytest.approx(shares * 4.5 * 50)
    assert trade["slippage"] == pytest.approx(-shares * 0.25 * 50 * 2)
    # 1% of the contract notional (price x 50) plus 1 per fill.
    commission = shares * 100.25 * 50 * 0.01 + 1 + shares * 104.75 * 50 * 0.01 + 1
    assert trade["entry_commission"] + trade["exit_commission"] == pytest.approx(commission)
    assert trade["pnl"] == pytest.approx(shares * 4.5 * 50 - commission)
    # Excursions are fractions of the entry value and include the entry bar's range.
    assert trade["mae_pnl"] == pytest.approx((98 - 100.25) / 100.25)
    assert trade["mfe_pnl"] == pytest.approx((107 - 100.25) / 100.25)
    # 8a: a strategy row pays its own fees too (it used to show the gross attribution curve).
    assert result["final_equity"] == pytest.approx(
        result["initial_capital"] + shares * 4.5 * 50 - commission
    )
    account = raw[-1] if multi else raw
    assert account["final_equity"] == pytest.approx(initial + shares * 4.5 * 50 - commission)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("exit_kind,exit_price", [("market", 102), ("stop", 101), ("limit", 104), ("end", 105)])
@pytest.mark.parametrize("side", ["long", "short"])
def test_exit_cash_and_pnl_use_contract_dollars(multi, exit_kind, exit_price, side):
    strategy = MoneyProbe()
    strategy.exit_kind, strategy.side = exit_kind, side
    raw = run_backtest_protocol(
        [strategy, MoneyProbe()] if multi else strategy,
        _probe_panel(), initial_capital=100_000, options=_options(),
    )
    result = raw[0] if multi else raw
    trade = result["trades"][0]
    # The levels work from the bar after the entry (open 102). A short's stop at 101 and its
    # buy limit at 104 are through at that open, so both fill at the open.
    if side == "short" and exit_kind in {"stop", "limit"}:
        exit_price = 102
    assert trade["exit_price"] == exit_price
    expected_pnl = (exit_price - 100) * 50 * (1 if side == "long" else -1)
    assert trade["pnl"] == expected_pnl
    assert result["final_equity"] == result["initial_capital"] + expected_pnl


@pytest.mark.parametrize("engine", ["protocol", "driver"])
@pytest.mark.parametrize("case", ["missing_scalar", "conflict", "mapping", "multiplier_alias"])
def test_a_declared_multiplier_is_applied_on_both_paths(engine, case):
    """Stage 4a: the per-symbol value declared in instrument_metadata_by_symbol is applied on every path
    (the run's scalar is the value of undeclared symbols); a per-symbol mapping as the scalar and an explicit
    scalar that conflicts with a declared value stay refused."""
    options = _options()
    if case == "missing_scalar":
        options.pop("point_value")
    elif case == "conflict":
        options["point_value"] = 5
    elif case == "mapping":
        options["point_value"] = {"ESM24": 50}
    else:
        options.pop("point_value")
        options["instrument_metadata_by_symbol"]["ESM24"]["multiplier"] = 50
        options["instrument_metadata_by_symbol"]["ESM24"].pop("point_value")

    def run(run_options):
        if engine == "protocol":
            return run_backtest_protocol(MoneyProbe(), _probe_panel(), options=run_options)
        return run_backtest(
            AdvancedStrategy(name="driver_probe", side="long", entry_setup="C > 0", exit_rule="bars_held >= 1"),
            _probe_panel(), options=run_options,
        )

    if case in {"mapping", "conflict"}:
        exception, message = (TypeError, "per-symbol mapping") if case == "mapping" else (ValueError, "conflicts with")
        with pytest.raises(exception, match=message):
            run(options)
        return
    result, declared = run(options), run(_options())
    result, declared = (item[0] if isinstance(item, list) else item for item in (result, declared))
    assert result["final_equity"] == declared["final_equity"] != result["initial_capital"]


def test_scalar_alias_and_cache_metadata_are_resolved():
    options = _options()
    options["PointValue"] = options.pop("point_value")
    frame = _probe_panel()
    frame.attrs["account_model"] = options.pop("account_model")
    frame.attrs["instrument_metadata_by_symbol"] = options.pop("instrument_metadata_by_symbol")
    cache = SharedDataCache.from_df(frame)
    cache.account_model = frame.attrs["account_model"]
    cache.instrument_metadata_by_symbol = frame.attrs["instrument_metadata_by_symbol"]
    cache.python_worker_boundary = "diagnostic_in_process"
    result = run_backtest_protocol(MoneyProbe(), cache, initial_capital=100_000, options=options)
    assert result["final_equity"] == 100_250


def test_heterogeneous_imported_point_values_apply_per_symbol():
    frame = EXAMPLE['synthetic_contract_bars']()
    second = frame.copy()
    second.index = pd.MultiIndex.from_arrays(
        [frame.index.get_level_values('date'), ['MESM24'] * len(frame)], names=['date', 'symbol'])
    frame = pd.concat([frame, second]).sort_index()
    options = _options()
    options.pop('point_value')
    options['realtest_data_bindings'] = {'economics': True}
    options['instrument_metadata_by_symbol']['MESM24'] = {'point_value': 5., 'price_currency': 'USD'}
    strategy = EXAMPLE['FuturesPulse']()
    strategy.max_positions = 2
    result = run_backtest_protocol(strategy, frame, initial_capital=1e6, options=options)
    multiplier = {trade["symbol"]: trade["point_value"] for trade in result["trades"]}
    assert multiplier == {"ESM24": 50.0, "MESM24": 5.0}
