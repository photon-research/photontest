"""Native f_partial_* quantities, projected onto the existing RTS exit path."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.engine.core.harness import run_parity
from photontest.engine.run import run_backtest
from photontest.rts_import import import_rts


def _build(path: Path, step: float, side: str, kind: str, substep=False):
    quantity, partial = {0: (10, 3.3), .1: (1, .33), 1: (10, 3.3),
                         10: (30, 11.5), 100: (300, 115)}[step]
    if substep:
        partial = .1
    level = 105 if (kind == "limit") == (side == "Long") else 95
    fields = ("ExitRule: BarNum >= 2\n    ExitTime: ThisClose" if kind == "rule" else
              f"ExitRule: False\n    Exit{kind.title()}: IF(BarNum >= 2,{level},0)\n"
              f"    Exit{kind.title()}Time: Intraday")
    qty_field = "ExitQty" if kind == "rule" else f"Exit{kind.title()}Qty"
    exit_quantity = str(partial) if substep else f"IF(ExitNum >= 2,Shares,{partial})"
    path.write_text(f"""Strategy: Partial
    Side: {side}
    EntrySetup: BarNum = 1
    EntryTime: ThisClose
    QtyType: Shares
    Quantity: {quantity}
    QtyRound: {step}
    PriceRound: 0
    Commission: 0
    {fields}
    {qty_field}: {exit_quantity}
""")
    raw, notes = import_rts(path)
    assert not [note for note in notes if note.level == "error"]
    config = PortfolioConfig.from_dict(raw)
    strategies = build_advanced_strategies_from_config(config)
    frame = pd.DataFrame({"O": 100., "H": 130., "L": 70., "C": 100., "V": 1000.},
                         index=pd.MultiIndex.from_product(
                             [pd.date_range("2024-09-02", periods=5), ["AAA"]],
                             names=["date", "symbol"]))
    options = {**config.engine_options, "liquidate_on_end": False,
               "time_index_guard": "off", "timeframe": "1d"}
    return strategies, frame, options, 100000.


@pytest.mark.parametrize("kind", ["rule", "limit", "stop"])
@pytest.mark.parametrize("side", ["Long", "Short"])
@pytest.mark.parametrize("step,expected", [(0, [3.3, 3.3, 3.4]),
    (.1, [.3, .3, .4]), (1, [3, 3, 4]), (10, [10, 10, 10]), (100, [100, 100, 100])])
def test_native_absolute_partial_exit_rounding(tmp_path, step, expected, side, kind):
    build = lambda: _build(tmp_path / "partial.rts", step, side, kind)
    strategies, frame, options, capital = build()
    result = run_backtest(strategies, frame, capital, options)
    assert [trade["shares"] for trade in result["trades"]] == pytest.approx(expected)
    assert sum(trade["shares"] for trade in result["trades"]) == pytest.approx(sum(expected))
    report = run_parity(build, check_bars=True, rewind_splits=1)
    assert report.ok and report.loop_error is None, report
    assert report.bars == 5


@pytest.mark.parametrize("step", [1, 10, 100])
def test_native_substep_exit_makes_no_fill(tmp_path, step):
    build = lambda: _build(tmp_path / "dust.rts", step, "Long", "rule", substep=True)
    strategies, frame, options, capital = build()
    assert run_backtest(strategies, frame, capital, options)["trades"] == []
    report = run_parity(build, check_bars=True, rewind_splits=1)
    assert report.ok and report.loop_error is None, report


@pytest.mark.parametrize("field", ["ExitQty", "ExitLimitQty", "ExitStopQty"])
def test_dynamic_partial_rounding_refuses_unsettled_capture_step(tmp_path, field):
    source = tmp_path / "dynamic.rts"
    source.write_text(f"Strategy: Probe\n    EntrySetup: True\n    QtyRound: C / 10\n    {field}: 3\n")
    _, notes = import_rts(source)
    assert any(note.level == "error" and "12/12/6" in note.message
               and "rounding rule remains unsettled" in note.message for note in notes)


@pytest.mark.parametrize("formula", ["Extern(@Other,Shares)", "Combined(Shares)"])
def test_scoped_shares_does_not_silently_become_the_current_position(tmp_path, formula):
    source = tmp_path / "scope.rts"
    source.write_text(f"Strategy: Probe\n    EntrySetup: True\n    ExitQty: {formula}\n"
                      "Strategy: Other\n    EntrySetup: True\n")
    _, notes = import_rts(source)
    assert any(note.level == "error" and "Scoped Shares" in note.message for note in notes)


@pytest.mark.parametrize('formula,expected', [
    ('0.1', [.1,.1,.8]), ('0.3', [.3,.3,.4]), ('0.5', [.5,.5]),
    ('0.1+0.2', [.3,.3,.4]),
    ('Extern(@Partial,Shares)/3', [.3,.2,.5]), ('Combined(Shares)/3', [.3,.2,.5]),
    ('0.29999999', [.2,.2,.6]),
])
def test_native_decimal_boundaries_and_current_scopes(tmp_path, formula, expected):
    def build():
        path = tmp_path / 'decimal.rts'
        path.write_text(f'''Strategy: Partial
    Side: Long
    EntrySetup: BarNum = 1
    EntryTime: ThisClose
    ExitRule: BarNum >= 2
    ExitTime: ThisClose
    Quantity: 1
    QtyType: Shares
    QtyRound: 0.1
    PriceRound: 0
    Commission: 0
    ExitQty: IF(ExitNum >= 2,Shares,{formula})
''')
        raw, notes = import_rts(path)
        assert not [note for note in notes if note.level == 'error']
        config = PortfolioConfig.from_dict(raw)
        strategies = build_advanced_strategies_from_config(config)
        _, frame, options, capital = _build(tmp_path / 'base.rts', .1, 'Long', 'rule')
        return strategies, frame, {**options, **config.engine_options}, capital
    strategies, frame, options, capital = build()
    result = run_backtest(strategies, frame, capital, options)
    assert [trade['shares'] for trade in result['trades']] == pytest.approx(expected)
    report = run_parity(build, check_bars=True, rewind_splits=1)
    assert report.ok and report.loop_error is None, report
