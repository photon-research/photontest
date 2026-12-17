"""543 P1-b3: strategy statistics read far back and the equity / allocation series, on both cores.

Row 18 (a): an equity statistic read k periods back (``S.TWEQ[90]``, ``S.DDPct[250]``) is no longer capped at 60: the
statistics ring keeps the largest k the run reads (strategy_numbers.LAGGED_STATISTIC_MAX_BARS).
Row 21: ``S.Equity[k]`` (the scope's equity settled at the close k bars back, the Results equity of that row) and
``S.Alloc[k]`` (the allocation that row's statistics divided by: S.NetPct = profit / S.Alloc) are statistic series,
kept in the same ring (driver.py rt_stat_history, stats.rs history).
The Rust core equals the Python loop bar for bar; the Numba bar core runs what it can and refuses the series.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.core.corpus import _frame
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.normalize import normalize_expression

pytest.importorskip("photon_rust_core")

SENTINEL = 0.002  # nz() of a value not defined yet
CAPITAL = 100000.0
LONG = {
    "TW1": "Extern(@A, S.TWEQ[1]) / 100000", "TW90": "Extern(@A, S.TWEQ[90]) / 100000", "OTW90": "S.TWEQ[90]", "DD250": "Extern(@A, S.DDPct[250])", "DD1": "Extern(@A, S.DDPct[1])", "ODD250": "S.DDPct[250]", "CNP120": "Combined(S.NetPct[120])",
    "GMX61": "Extern(@G, S.MaxDDPct[61])", "ATW200": "Extern(@A, S.TWEQ[200]) / 100000",
}
SERIES = {
    "EQ1": "S.Equity[1] / 100000", "EQ5": "S.Equity[5] / 100000", "AL1": "S.Alloc[1] / 100000",
    "AL3": "S.Alloc[3] / 100000", "CEQ1": "Combined(S.Equity[1]) / 100000", "CAL2": "Combined(S.Alloc[2]) / 100000",
    "GEQ1": "Extern(@G, S.Equity[1]) / 100000", "AEQ1": "Extern(@A, S.Equity[1]) / 100000",
    "AAL1": "Extern(@A, S.Alloc[1]) / 100000", "BAL1": "Extern(@B, S.Alloc[1]) / 100000",
}


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _frame_of(seed: int, bars: int):
    rng = np.random.default_rng(54300 + seed)
    return _frame(rng, pd.bdate_range("2023-01-02", periods=bars), 3, gaps=False, nan_fields=False)


def _book(forms: dict[str, str], entry_time: str, scale: float = 1000.0, start_basis: bool = False):
    """A and B (StatsGroup G) trade; one observer per form enters at `entry_time` each bar with a Quantity reading
    the form, and leaves a bar later. `start_basis`: A's allocation is half its start (S.Alloc differs from S.Equity;
    the drawdown statistics refuse that basis)."""
    common = dict(qty_type="shares", entry_time="next_open", max_positions=3)
    basis = dict(allocation_basis="start", allocation_scale=0.5) if start_basis else {}
    strategies = [
        AdvancedStrategy(name="A", side="long", entry_setup="bar_num % 5 == 1", exit_rule="BarsHeld >= 3",
                         quantity=40, **basis, **common),
        AdvancedStrategy(name="B", side="short", entry_setup="bar_num % 4 == 2", exit_rule="BarsHeld >= 2",
                         quantity=30, **common),
    ]
    for tag, form in forms.items():
        strategies.append(AdvancedStrategy(
            name=f"O{tag}", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1",
            quantity_expr=normalize_expression(f"1 + {scale:.0f} * nz({form}, {SENTINEL})", source="realtest"),
            qty_type="shares", entry_time=entry_time, max_positions=1))
    options = {"fee_bps": 0., "slippage_bps": 0., "shared_cash": True, "use_combined_equity": True,
               "allow_multi_strategy_same_symbol": True, "liquidate_on_end": True,
               "stats_groups": [{"name": "G", "strategies": ["A", "B"]}], "selector_mode": "realtest"}
    return strategies, options


def _run(strategies, frame, options, core, bar_core="off"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategies, frame, CAPITAL, {**options, "core": core, "bar_core": bar_core})


def _bar_core(strategies, frame, options, monkeypatch):
    """The Python run with bar_core="auto" and the path it took ("core" when the bar core ran the bars)."""
    import photontest.engine.run as run_module
    real, paths = run_module.run_simulation, []

    def wrapper(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", wrapper)
    result = _run(strategies, frame, options, "python", bar_core="auto")
    return result, paths


def _values(result, scale: float = 1000.0) -> dict[str, dict[int, float]]:
    """{observer tag: {entry bar: the value its Quantity read}}."""
    out: dict[str, dict[int, float]] = {}
    for row in _rows(result):
        name = str(row.get("strategy_name") or "")
        if name.startswith("O"):
            out[name[1:]] = {int(t["entry_date"]): (float(t["shares"]) - 1.0) / scale for t in row.get("trades") or []}
    return out


def _parity(forms, entry_time, frame, scale=1000.0, start_basis=False):
    strategies, options = _book(forms, entry_time, scale, start_basis)
    loop = _run(strategies, frame, options, "python")
    rust = _run(strategies, frame, options, "rust_only")
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    report = compare_results(loop, rust, kind="case", exact=True)
    assert report.passed, report.text()
    values = _values(rust, scale)
    assert values == _values(loop, scale)
    return strategies, options, loop, values


@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
def test_statistics_read_more_than_60_periods_back_equal_python(entry_time, monkeypatch):
    frame = _frame_of(1, 300)
    strategies, options, loop, values = _parity(LONG, entry_time, frame)
    for tag in LONG:
        # NaN (the sentinel) until k rows have completed, then settled values
        assert any(v != pytest.approx(SENTINEL) for v in values[tag].values()), tag
    # S.TWEQ[90] at bar t is S.TWEQ[1] at bar t - 89
    late = {b: v for b, v in values["TW90"].items() if b - 89 in values["TW1"] and b > 100}
    assert late and all(v == values["TW1"][b - 89] for b, v in late.items())
    # S.DDPct[250] at bar t is S.DDPct[1] at bar t - 249, past the warm-up and with a drawdown that moves
    late = {b: v for b, v in values["DD250"].items() if b - 249 in values["DD1"] and b > 251}
    assert len(late) > 20 and all(v == values["DD1"][b - 249] for b, v in late.items())
    assert len({round(v, 9) for v in late.values()}) > 3
    # the observer's own S.DDPct[250] reads settled, moving values too (not a constant past the warm-up)
    assert len({round(v, 9) for b, v in values["ODD250"].items() if b > 251}) > 3
    # the Python bar core really runs it and agrees with its loop (it keeps the same ring)
    compiled, paths = _bar_core(strategies, frame, options, monkeypatch)
    assert paths == ["core"], paths
    assert _values(compiled) == _values(loop)


def test_a_statistic_read_back_further_than_kept_is_refused():
    with pytest.raises(ValueError, match="RealTest statistic history"):
        normalize_expression("S.TWEQ[5001]", source="realtest")
    assert normalize_expression("S.TWEQ[2160]", source="realtest") == "RTTWEQ[2160]"
    # a lag of a lagged series would drop the outer lag: refused like the other statistics
    with pytest.raises(ValueError, match="RealTest statistic history"):
        normalize_expression("(S.Equity[1])[1]", source="realtest")


def test_an_imported_script_keeps_the_series_read():
    """The .rts importer maps live S.Equity to OwnEquity, but S.Equity[k] stays the history series."""
    from photontest.rts_import import _map_equity_refs
    assert _map_equity_refs("S.Equity[1] / 2 + S.Equity") == "S.Equity[1] / 2 + OwnEquity"
    assert _map_equity_refs("S.Equity[0] + S.Equity[Lookback]") == "OwnEquity[0] + OwnEquity[Lookback]"
    assert _map_equity_refs("S.Equity[1 + Lookback] + S.Equity[ 12 ]") == "OwnEquity[1 + Lookback] + S.Equity[ 12 ]"
    assert normalize_expression(_map_equity_refs("S.Equity [3]"), source="realtest") == "RTEquity[3]"


@pytest.mark.parametrize("entry_time", ["next_open", "this_close"])
def test_equity_and_allocation_series_equal_python(entry_time):
    frame = _frame_of(2, 60)
    strategies, options, loop, values = _parity(SERIES, entry_time, frame, scale=100.0, start_basis=True)
    for tag in SERIES:
        assert any(v != pytest.approx(SENTINEL) for v in values[tag].values()), tag
    rows = {row.get("strategy_name"): row for row in _rows(loop)}
    account = np.asarray(next(iter(rows.values()))["portfolio_equity_curve"], dtype=float)
    # hand checks: Combined S.Equity[1] at bar t is the account equity at the close of t - 1; Combined S.Alloc[2]
    # (the default combined compounding) is the account equity at the close before row t - 2
    checked = [bar for bar in values["CEQ1"] if bar >= 1]
    assert len(checked) > 10
    for bar in checked:
        assert values["CEQ1"][bar] == pytest.approx(account[bar - 1] / 100000.0, abs=1e-9)
    for bar, value in values["CAL2"].items():
        if bar >= 3:
            assert value == pytest.approx(account[bar - 3] / 100000.0, abs=1e-9)
    # Extern(@A, S.Equity[1]): A's statistics start (the account, default allocation sizing) plus its profit to t - 1;
    # Extern(@G, S.Equity[1]): the account's start plus A's and B's profit
    a = np.asarray(rows["A"]["equity_curve"], dtype=float)
    b = np.asarray(rows["B"]["equity_curve"], dtype=float)
    own = {bar: (CAPITAL + a[bar - 1] - a[0]) / CAPITAL for bar in values["AEQ1"] if bar >= 1}
    group = {bar: (CAPITAL + a[bar - 1] - a[0] + b[bar - 1] - b[0]) / CAPITAL for bar in values["GEQ1"] if bar >= 1}
    assert all(values["AEQ1"][bar] == pytest.approx(own[bar], abs=1e-9) for bar in own)
    assert all(values["GEQ1"][bar] == pytest.approx(group[bar], abs=1e-9) for bar in group)
    assert sum(abs(group[bar] - own.get(bar, group[bar])) > 1e-6 for bar in group) > 5
    # A sizes from half its start: its allocation is a constant 50000, not its equity
    assert {round(v, 6) for b, v in values["AAL1"].items() if b >= 2} == {0.5}
    assert any(round(v, 2) != 0.5 for v in values["AEQ1"].values())


def test_series_read_in_a_target_formula_equal_python():
    strategies, options = _book({}, "next_open", start_basis=True)
    strategies.append(AdvancedStrategy(
        name="T", side="long", position_mode="target", entry_setup="", exit_rule="",
        quantity_expr=normalize_expression("0.05 * nz(S.Equity[2], 100000) / nz(Combined(S.Alloc[1]), 100000)",
                                           source="realtest"),
        qty_type="weight", entry_time="next_open", exit_time="next_open"))
    frame = _frame_of(3, 40)
    loop = _run(strategies, frame, options, "python")
    rust = _run(strategies, frame, options, "rust_only")
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    report = compare_results(loop, rust, kind="case", exact=True)
    assert report.passed, report.text()


def test_the_bar_core_refuses_the_series_and_the_loop_runs(monkeypatch):
    strategies, options = _book({"EQ1": SERIES["EQ1"]}, "next_open", 100.0, start_basis=True)
    frame = _frame_of(4, 30)
    loop = _run(strategies, frame, options, "python")
    auto, paths = _bar_core(strategies, frame, options, monkeypatch)
    assert len(paths) == 1 and "statistic series offset" in str(paths[0]), paths
    assert _values(auto, 100.0) == _values(loop, 100.0)


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_equity_series_with_an_owner_cashlist_is_refused_on_both_cores(core):
    """The statistics' profit leaves an owner CashList deposit out (543 row 22) while RealTest's S.Equity includes it:
    S.Equity[k] beside a CashList is refused with one message on both cores; the other statistics keep running."""
    strategies, options = _book({"EQ1": SERIES["EQ1"]}, "next_open")
    strategies[0].owner_cash_in_out = [["2023-01-10", 5000.0]]
    with pytest.raises(ValueError, match=r"S\.Equity\[k\] with an owner CashList is not supported"):
        _run(strategies, _frame_of(6, 30), options, core)
    # control: S.TWEQ[1] with the same CashList runs on Rust and equals the loop
    strategies, options = _book({"TW1": LONG["TW1"]}, "next_open")
    strategies[0].owner_cash_in_out = [["2023-01-10", 5000.0]]
    frame = _frame_of(6, 30)
    loop = _run(strategies, frame, options, "python")
    rust = _run(strategies, frame, options, "rust_only")
    assert all(row.get("core_path") == "rust" for row in _rows(rust))
    assert _values(rust) == _values(loop)


@pytest.mark.parametrize("form", ["Shares[1]", "S.Positions[1]"])
def test_position_values_read_back_stay_refused(form):
    strategies, options = _book({"X": form}, "next_open")
    with pytest.raises(Exception):
        _run(strategies, _frame_of(5, 20), options, "python")


def test_stratdata_keeps_reading_its_own_equity_history():
    """StratData keeps its own end-of-period summary history: S.Equity[1] there stays its equity one period back."""
    from photontest.engine.stratdata import StratData
    from photontest.expr_ast import ast_to_string
    data = StratData({"SDMinimum": "Min(S.Equity[1], 5)", "SDLate": "S.Equity[Lookback] + S.Equity[0]"},
                     {"Lookback": 3})
    assert ast_to_string(data.formulas["sdminimum"]).lower() == "min(equity[1], 5)"
    assert ast_to_string(data.formulas["sdlate"]).lower() == "(equity[3] + equity[0])"
