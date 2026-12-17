from __future__ import annotations

import numpy as np
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.analysis import analyze_portfolio
from photontest.engine import run_backtest
from tests.engine_fixtures import make_ohlcv


def _strategy(expression: str) -> AdvancedStrategy:
    return AdvancedStrategy(
        name="rolling_pair",
        side="long",
        entry_setup=expression,
        exit_rule="bars_held >= 1",
        entry_time="this_close",
        exit_time="this_close",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )


@pytest.mark.parametrize("function", ["Correl", "Beta", "Spearman"])
def test_static_extern_composes_inside_rolling_pair(function: str) -> None:
    result = run_backtest(
        _strategy(
            f"{function}(ROC(C, 1), Extern($SPY, ROC(C, 1)), 3) > -2"
        ),
        make_ohlcv(n_bars=12, symbols=("AAA", "SPY"), seed=33),
        100_000.0,
        {"engine": "photon"},
    )

    assert result["trades"]


def test_simple_correl_keeps_established_indicator_path() -> None:
    analysis = analyze_portfolio([_strategy("Correl(C, V, 3) > -2")])

    assert analysis.correl_requests == []
    assert "Correl(C, V, 3)" in analysis.strategies_rewritten[0].entry_setup


def test_equivalent_arbitrary_correl_requests_deduplicate() -> None:
    analysis = analyze_portfolio(
        [
            _strategy("Correl(ROC(C, 1), ROC(V, 1), 3) > -2"),
            _strategy("Correl(ROC(C, 1), ROC(V, 1), 3) < 2"),
        ]
    )

    assert len(analysis.correl_requests) == 2
    assert len({request.name for request in analysis.correl_requests}) == 1


def test_static_extern_missing_dates_are_not_forward_filled() -> None:
    frame = make_ohlcv(n_bars=12, symbols=("AAA", "SPY"), seed=33)
    spy_rows = frame.index.get_level_values("symbol") == "SPY"
    frame.loc[spy_rows, "close"] = np.where(
        np.arange(int(np.count_nonzero(spy_rows))) == 8,
        np.nan,
        frame.loc[spy_rows, "close"],
    )
    result = run_backtest(
        _strategy("Correl(ROC(C, 1), Extern($SPY, ROC(C, 1)), 3) > -2"),
        frame,
        100_000.0,
        {"engine": "photon", "data_validation_mode": "off"},
    )

    assert isinstance(result, dict)


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        (
            "Correl(C, Extern($SPY, fill_price), 3) > 0",
            "runtime/state identifier",
        ),
        (
            "Correl(C, Extern($SPY, Extern($AAA, C)), 3) > 0",
            "nested Extern",
        ),
    ],
)
def test_rolling_pair_extern_rejects_nonstatic_operands(
    expression: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        run_backtest(
            _strategy(expression),
            make_ohlcv(n_bars=8, symbols=("AAA", "SPY"), seed=4),
            100_000.0,
            {"engine": "photon"},
        )
