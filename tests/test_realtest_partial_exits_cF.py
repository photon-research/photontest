"""Native f_partial_* quantities, projected onto the existing RTS exit path."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
from photontest.app_services.domain.portfolio_config import PortfolioConfig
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
    exit_quantity = str(partial) if substep else f"IF(ExitNum >= 3,Shares,{partial})"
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


@pytest.mark.parametrize("quantity,request_,step,expected", [
    # native controls of 2026-12-22: halves and thirds of what is held, then fixed requests and other lots
    (1, "Shares / 2", None, [1]), (2, "Shares / 2", None, [1, 1]), (3, "Shares / 2", None, [2, 1]),
    (5, "Shares / 2", None, [3, 1, 1]), (7, "Shares / 2", None, [4, 2, 1]),
    (1, "Shares / 3", None, []), (5, "Shares / 3", 1, [2, 1, 1]), (7, "Shares / 3", 1, [2, 2, 1, 1]),
    (20, "0.4", None, []), (20, "0.5", None, [1] * 5), (20, "2.5", 1, [3] * 5), (20, "3.7", None, [4] * 5),
    (300, "14", 10, [10] * 5), (300, "15", 10, [20] * 5), (40, "1", 2, [2] * 5), (7, "3.7", 0, [3.7, 3.3]),
    # a half that binary arithmetic leaves just short: 50 * 0.29 is 14.499999999999998
    (50, "IF(Shares = 50, Shares * 0.29, 0)", None, [15]),
])
@pytest.mark.parametrize("leg", ["ExitLimit: 105", "ExitStop: 95", "ExitRule: BarsHeld >= 1"])
def test_native_partial_exits_round_to_the_nearest_lot(tmp_path, quantity, request_, step, expected, leg):
    path = tmp_path / "nearest.rts"
    field = leg.split(":")[0].replace("Rule", "")
    path.write_text(f"""Strategy: Partial
    Side: Long
    EntrySetup: BarNum = 1
    EntryTime: ThisClose
    {leg}
    {'ExitTime: ThisClose' if field == 'Exit' else 'ExitRule: 0'}
    {field}Qty: {request_}
    QtyType: Shares
    Quantity: {quantity}
""" + (f"    QtyRound: {step}\n" if step is not None else ""))
    raw, notes = import_rts(path)
    assert not [note for note in notes if note.level == "error"]
    config = PortfolioConfig.from_dict(raw)
    frame = pd.DataFrame({"O": 100., "H": 130., "L": 70., "C": 101., "V": 1000.},
                         index=pd.MultiIndex.from_product([pd.bdate_range("2024-09-02", periods=6), ["AAA"]],
                                                          names=["date", "symbol"]))
    options = {**config.engine_options, "liquidate_on_end": False, "time_index_guard": "off", "timeframe": "1d"}
    # the Rust core refuses a fixed request that is no whole lot, and a ThisClose rule with an ExitQty (both older)
    cores = [{"bar_core": "off"}] + [{"core": "rust_only"}] * ("Shares" in request_ and field != "Exit")
    for core in cores:
        result = run_backtest(build_advanced_strategies_from_config(config), frame, 1e6, {**options, **core})
        result = result[0] if isinstance(result, list) else result
        assert [trade["shares"] for trade in result["trades"]] == pytest.approx(expected), core


@pytest.mark.parametrize("name,quantity,body,expected", [
    # native controls of 2026-12-22: (day, shares, price); the bars go to 130 and 70 and close at 101
    ("limit", 20, "ExitLimit: 105\n    ExitLimitQty: ExitNum", [(1, 1, 105), (2, 2, 105), (3, 3, 105), (4, 4, 105)]),
    ("stop", 20, "ExitStop: 95\n    ExitStopQty: ExitNum", [(1, 1, 95), (2, 2, 95), (3, 3, 95), (4, 4, 95)]),
    ("rule", 20, "ExitRule: BarsHeld >= 2 * ExitNum\n    ExitTime: ThisClose\n    ExitQty: 5", [(2, 5, 101), (4, 5, 101)]),
    ("quantity", 20, "ExitRule: BarsHeld >= 1\n    ExitTime: NextOpen\n    ExitQty: ExitNum", [(1, 1, 100), (2, 2, 100), (3, 3, 100), (4, 4, 100)]),
    ("level", 20, "ExitLimit: 100 + 5 * ExitNum\n    ExitLimitQty: 5", [(1, 5, 105), (2, 5, 110), (3, 5, 115), (4, 5, 120)]),
    # a new position counts from 1 again (PhotonTest re-enters a bar later: block_same_bar_reentry)
    ("again", 3, "ExitLimit: 105\n    ExitLimitQty: ExitNum", [(1, 1, 105), (2, 2, 105), (4, 1, 105)]),
])
def test_native_exit_num_starts_at_one_in_every_exit_field(tmp_path, name, quantity, body, expected):
    path = tmp_path / "exitnum.rts"
    path.write_text(f"""Strategy: Probe
    Side: Long
    EntrySetup: {'1' if name == 'again' else 'BarNum = 1'}
    EntryTime: ThisClose
    {'' if 'ExitRule' in body else 'ExitRule: 0'}
    {body}
    QtyType: Shares
    Quantity: {quantity}
""")
    raw, notes = import_rts(path)
    assert not [note for note in notes if note.level == "error"]
    config = PortfolioConfig.from_dict(raw)
    frame = pd.DataFrame({"O": 100., "H": 130., "L": 70., "C": 101., "V": 1000.},
                         index=pd.MultiIndex.from_product([pd.bdate_range("2024-09-02", periods=5), ["AAA"]],
                                                          names=["date", "symbol"]))
    options = {**config.engine_options, "liquidate_on_end": False, "time_index_guard": "off", "timeframe": "1d"}
    for core in [{"bar_core": "off"}] + [{"core": "rust_only"}] * (name != "rule"):
        result = run_backtest(build_advanced_strategies_from_config(config), frame, 1e6, {**options, **core})
        result = result[0] if isinstance(result, list) else result
        assert [(t["exit_date"], t["shares"], t["exit_price"]) for t in result["trades"]] == expected, core


def test_exit_num_is_translated_once_in_a_library_item_and_kept_in_the_exit_value(tmp_path):
    """Imported formulas are normalized more than once; ExitTradeValue is read when the engine has counted the exit."""
    from photontest.rts_import import normalize_pt_expr

    once = normalize_pt_expr("Shares / ExitNum")
    assert once == normalize_pt_expr(once) == "Shares / (exit_num + 1)"
    path = tmp_path / "value.rts"
    path.write_text("Library:\n    Piece: exitnum\n\nStrategy: Probe\n    EntrySetup: 1\n    ExitQty: Piece\n"
                    "    ExitTradeValue: 10 * ExitNum\n")
    raw, notes = import_rts(path)
    assert not [note for note in notes if note.level == "error"]
    assert "(exit_num + 1)" in str(raw) and raw["strategies"][0]["exit_trade_value"] == "10 * ExitNum"


@pytest.mark.parametrize("step", [1, 10, 100])
def test_native_substep_exit_makes_no_fill(tmp_path, step):
    build = lambda: _build(tmp_path / "dust.rts", step, "Long", "rule", substep=True)
    strategies, frame, options, capital = build()
    assert run_backtest(strategies, frame, capital, options)["trades"] == []


@pytest.mark.parametrize("field", ["ExitQty", "ExitLimitQty", "ExitStopQty"])
def test_dynamic_partial_rounding_refuses_unsettled_capture_step(tmp_path, field):
    source = tmp_path / "dynamic.rts"
    source.write_text(f"Strategy: Probe\n    EntrySetup: True\n    QtyRound: C / 10\n    {field}: 3\n")
    _, notes = import_rts(source)
    assert any(note.level == "error" and "dynamic QtyRound" in note.message for note in notes)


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
    ('0.29999999', [.3,.3,.4]), ('0.24', [.2,.2,.6]), ('0.25', [.3,.3,.4]),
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
    ExitQty: IF(ExitNum >= 3,Shares,{formula})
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
