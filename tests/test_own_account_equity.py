"""RealTest ``S.Equity`` and ``Combined(S.Equity)`` in formulas (plan step 7, f7a features 1 and 2):
Photon's ``OwnEquity`` and ``AccountEquity``, loop (bar_core='off') and core (bar_core='auto').

RealTest 2.0.99.22 reads both live when the formula runs: open positions at the formula bar's
close, realized P&L and cash as they stand (exits at the fill bar's open included). ``S.Equity``
is the strategy's own equity, AccountSize plus its own P&L net of commission without
StartPercent, its sleeve with it; ``Combined(S.Equity)`` is the account. Cases and job ids in
docs/plans/core_step_sessions/realtest_settlement_20261002_f7a/FINDINGS.md.
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

DATES = ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13"]
# a seed's path: 100 until the 1/8 close (150), the 1/9 open 200 and close 250
OWN = [(100, 100), (100, 100), (100, 150), (200, 250), (250, 250)]
# the account seed HOLD: 1/8 close 300, 1/9 open 400, close 500
HOLD = [(100, 100), (100, 100), (100, 300), (400, 500), (500, 500)]
RT_OPTIONS = {"allocator_mode": "realtest", "selector_mode": "realtest", "rt_group_caps": True,
              "fee_model": "commission", "rt_selection_mode": "turns", "allow_opposite_same_sym": True,
              "liquidate_on_end": True, "rt_source_lifecycle": True, "qty_round_step": 1.0,
              "working_orders_mode": "creation_time"}


def _frame(paths: dict[str, list[tuple[float, float]]]) -> pd.DataFrame:
    """Flat 100 bars unless ``paths[symbol]`` gives (open, close) per day; V carries a code per
    symbol, 1000001 for the first."""
    rows = []
    for code, (symbol, steps) in enumerate(paths.items(), start=1_000_001):
        for k, day in enumerate(DATES):
            o, c = steps[k] if k < len(steps) else steps[-1] if steps else (100.0, 100.0)
            rows.append({"date": pd.Timestamp(day), "symbol": symbol, "O": float(o),
                         "H": float(max(o, c)), "L": float(min(o, c)), "C": float(c),
                         "V": float(code)})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d")
    return frame


def _strategy(name, setup, **kwargs) -> AdvancedStrategy:
    base = dict(side="long", exit_rule="0", max_positions=10, entry_time="next_open",
                qty_type="shares", quantity=10.0)
    base.update(kwargs)
    return AdvancedStrategy(name=name, symbols=[], entry_setup=setup, **base)


def _run(strategies, frame, bar_core, monkeypatch, *, options=None):
    """Trades per (strategy, symbol) as (entry date, shares, exit date)."""
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    result = run_backtest(strategies, frame, 1_000_000.0, {**RT_OPTIONS, **(options or {})})
    assert paths == (["core"] if bar_core == "auto" else [None]), paths
    days = [str(day)[:10] for day in frame.index.get_level_values(0).unique()]
    out: dict[tuple[str, str], list[tuple]] = {}
    for item in (result if isinstance(result, list) else [result]):
        if item["strategy_name"] == "PORTFOLIO":
            continue
        for trade in item["trades"]:
            out.setdefault((item["strategy_name"], trade["symbol"]), []).append(
                (days[int(trade["entry_date"])], trade["shares"], days[int(trade["exit_date"])]))
    return out


def _seeded(name, code, seed, probe, qty, **kwargs):
    """``name`` holds 1000 of its seed (set up on 1/6) and sizes a probe set up on 1/8."""
    return _strategy(name, f"(V == {code[seed]} and BarDate == 20250106) or "
                     f"(V == {code[probe]} and BarDate == 20250108)",
                     quantity_expr=f"if(V == {code[seed]}, 1000, {qty})", **kwargs)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_own_equity_is_the_strategy_equity_at_the_decision_close(bar_core, monkeypatch) -> None:
    """Job e94d4e63 (SEQ_own_daily): each strategy's own seed makes 50,000 by the 1/8 close.
    S.Equity / 1000 sizes 1050 for ThisClose, NextOpen and NextClose probes decided on 1/8
    (not 1000 at the 1/7 close, 1100 at the 1/9 open or 1150 at the 1/9 close); an exit rule
    S.Equity > 1,040,000 is true at the 1/8 close and exits at the 1/9 open."""
    paths = {"OTC": OWN, "PTC": [], "ONO": OWN, "PNO": [], "ONC": OWN, "PNC": [],
             "OXR": OWN, "PXR": []}
    frame = _frame(paths)
    code = {symbol: 1_000_001 + k for k, symbol in enumerate(paths)}
    strategies = [
        _seeded(f"E{k}", code, f"O{k}", f"P{k}", "OwnEquity / 1000", entry_time=tm)
        for k, tm in (("TC", "this_close"), ("NO", "next_open"), ("NC", "next_close"))
    ] + [
        _strategy("EXR", f"(V == {code['OXR']} or V == {code['PXR']}) and BarDate == 20250106",
                  quantity_expr=f"if(V == {code['OXR']}, 1000, 10)",
                  exit_rule=f"V == {code['PXR']} and OwnEquity > 1040000", exit_time="next_open"),
    ]
    trades = _run(strategies, frame, bar_core, monkeypatch)
    assert trades[("ETC", "PTC")] == [("2025-01-08", 1050.0, "2025-01-13")]
    assert trades[("ENO", "PNO")] == [("2025-01-09", 1050.0, "2025-01-13")]
    assert trades[("ENC", "PNC")] == [("2025-01-09", 1050.0, "2025-01-13")]
    assert trades[("EXR", "PXR")] == [("2025-01-07", 10.0, "2025-01-09")]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_account_equity_is_the_account_at_the_decision_close(bar_core, monkeypatch) -> None:
    """Job c78fd4d3 (SEQ_comb_daily): Acct's HOLD makes the account 1,200,000 at the 1/8 close
    (1,300,000 at the 1/9 open, 1,400,000 at its close). Combined(S.Equity) / 1000 sizes 1200
    for ThisClose, NextOpen, NextClose and a NextOpen limit at C decided on 1/8."""
    paths = {"HOLD": HOLD, "QTC": [], "QNO": [], "QNC": [], "QNOL": []}
    frame = _frame(paths)
    code = {symbol: 1_000_001 + k for k, symbol in enumerate(paths)}
    strategies = [
        _strategy("Acct", f"V == {code['HOLD']} and BarDate == 20250106", quantity=1000.0),
        _strategy("CTC", f"V == {code['QTC']} and BarDate == 20250108", entry_time="this_close",
                  quantity_expr="AccountEquity / 1000"),
        _strategy("CNO", f"V == {code['QNO']} and BarDate == 20250108",
                  quantity_expr="AccountEquity / 1000"),
        _strategy("CNC", f"V == {code['QNC']} and BarDate == 20250108", entry_time="next_close",
                  quantity_expr="AccountEquity / 1000"),
        _strategy("CNOL", f"V == {code['QNOL']} and BarDate == 20250108", entry_limit="C",
                  quantity_expr="AccountEquity / 1000"),
    ]
    trades = _run(strategies, frame, bar_core, monkeypatch)
    assert {name: trades[(name, f"Q{name[1:]}")] for name in ("CTC", "CNO", "CNC", "CNOL")} == {
        "CTC": [("2025-01-08", 1200.0, "2025-01-13")], "CNO": [("2025-01-09", 1200.0, "2025-01-13")],
        "CNC": [("2025-01-09", 1200.0, "2025-01-13")], "CNOL": [("2025-01-09", 1200.0, "2025-01-13")],
    }


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_own_equity_beside_allocations_and_a_same_open_exit(bar_core, monkeypatch) -> None:
    """Job 5fe2ac74 (SEQ_more_daily): each seed makes 50,000 by the 1/8 close. K (Compounded:
    False, the start basis) and L (Allocation Combined(S.Equity) * 0.5) pay 10,000 per trade:
    S.Equity 1,040,000 (net), S.Alloc 1,000,000 (K) and 615,000 (L: half the 1,230,000 account).
    M (S.StartEquity): S.Equity 1050. QF: QtyFinal S.Equity / 1000 -> 1050. X's seed exits at
    the 1/9 open (200) where its probes enter: S.Equity 1,100,000 (the exit realized, not the
    1/8 mark), Combined(S.Equity) 1,280,000 ((1,280,000 - 1,000,000) / 100 = 2800)."""
    paths = {s: (OWN if s.startswith("O") else []) for s in (
        "OK", "PK", "RK", "OL", "PL", "RL", "OM", "PM", "RM", "OQF", "PQF", "OX", "PX", "CX")}
    frame = _frame(paths)
    code = {symbol: 1_000_001 + k for k, symbol in enumerate(paths)}

    def probe(name, **kwargs):
        o, p, r = (code[f"{x}{name}"] for x in "OPR")
        return _strategy(name, f"(V == {o} and BarDate == 20250106) or "
                         f"((V == {p} or V == {r}) and BarDate == 20250108)",
                         quantity_expr=f"if(V == {o}, 1000, if(V == {p}, OwnEquity / 1000, Equity / 1000))",
                         **kwargs)

    strategies = [
        probe("K", allocation_basis="start", commission_fixed=10_000.0),
        probe("L", allocation_basis="combined", allocation_scale=0.5, commission_fixed=10_000.0),
        probe("M", allocation_basis="start"),
        _strategy("QF", f"(V == {code['OQF']} and BarDate == 20250106) or "
                  f"(V == {code['PQF']} and BarDate == 20250108)", quantity=1000.0,
                  qty_final=f"if(V == {code['OQF']}, 1000, OwnEquity / 1000)"),
        _strategy("X", f"(V == {code['OX']} and BarDate == 20250106) or "
                  f"((V == {code['PX']} or V == {code['CX']}) and BarDate == 20250108)",
                  quantity_expr=(f"if(V == {code['OX']}, 1000, if(V == {code['PX']}, "
                                 "OwnEquity / 1000, (AccountEquity - 1000000) / 100))"),
                  exit_rule=f"V == {code['OX']} and BarDate == 20250108", exit_time="next_open"),
    ]
    # as imported without MinFreeCash: the probes may spend beyond the cash, as in RealTest
    trades = _run(strategies, frame, bar_core, monkeypatch, options={"allow_negative_free_cash": True})
    shares = {key: [t[1] for t in value] for key, value in trades.items()}
    assert {s: shares[(s[1:], s)] for s in ("PK", "RK", "PL", "RL", "PM", "RM")} == {
        "PK": [1040.0], "RK": [1000.0], "PL": [1040.0], "RL": [615.0], "PM": [1050.0], "RM": [1000.0],
    }
    assert shares[("QF", "PQF")] == [1050.0]
    assert trades[("X", "OX")] == [("2025-01-07", 1000.0, "2025-01-09")]
    assert shares[("X", "PX")] == [1100.0]
    assert shares[("X", "CX")] == [2800.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_own_equity_is_the_sleeve_with_start_percent(bar_core, monkeypatch) -> None:
    """Job c2a4b571 (SEQ_sleeves): StartPercent 30 each, 10,000 commission per trade; each
    sleeve is 340,000 net at the 1/8 close (290,000 at the 1/7 close). S.Equity / 1000: 340 for
    NextOpen (A), beside Allocation S.Equity * 0.5 (B, whose S.Alloc is 170) and for ThisClose
    (C, whose S.Alloc is the previous close's 290)."""
    paths = {s: (OWN if s.startswith("O") else []) for s in (
        "OA", "PA", "RA", "OB", "PB", "RB", "OC", "PC", "RC")}
    frame = _frame(paths)
    code = {symbol: 1_000_001 + k for k, symbol in enumerate(paths)}

    def sleeve(name, **kwargs):
        o, p, r = (code[f"{x}{name}"] for x in "OPR")
        return _strategy(name, f"(V == {o} and BarDate == 20250106) or "
                         f"((V == {p} or V == {r}) and BarDate == 20250108)",
                         quantity_expr=f"if(V == {o}, 1000, if(V == {p}, OwnEquity / 1000, Equity / 1000))",
                         allocation=0.3, commission_fixed=10_000.0, **kwargs)

    strategies = [sleeve("A"), sleeve("B", allocation_basis="own", allocation_scale=0.5),
                  sleeve("C", entry_time="this_close")]
    trades = _run(strategies, frame, bar_core, monkeypatch,
                  options={"shared_cash": False, "use_combined_equity": False})
    shares = {key: [t[1] for t in value] for key, value in trades.items()}
    assert {s: shares[(s[1:], s)] for s in ("PA", "RA", "PB", "RB", "PC", "RC")} == {
        "PA": [340.0], "RA": [340.0], "PB": [340.0], "RB": [170.0], "PC": [340.0], "RC": [290.0],
    }


def _random_frame(n_days: int = 60, symbols=("A", "B", "C"), seed: int = 7) -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-02", periods=n_days)
    rows = []
    for symbol in symbols:
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n_days)))
        opens = close * np.exp(rng.normal(0.0, 0.01, n_days))
        for k, day in enumerate(days):
            o, c = float(opens[k]), float(close[k])
            rows.append({"date": day, "symbol": symbol, "O": o, "H": max(o, c) * 1.01,
                         "L": min(o, c) * 0.99, "C": c, "V": 1_000_000.0})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d")
    return frame


@pytest.mark.parametrize("variant", ["scores", "qty_final"])
def test_own_and_account_equity_loop_equals_core_in_every_formula_field(variant, monkeypatch) -> None:
    """OwnEquity and AccountEquity in Quantity, the exit rule, both exit levels and
    StrategyScore (under a Combined position cap), or in QtyFinal (the core runs QtyFinal
    without StatsGroup caps), long and short, with commission: the core equals the loop."""
    from photontest.engine.state_digest import state_digest
    import photontest.engine.run as run_module

    frame = _random_frame()
    scores = variant == "scores"
    strategies = [
        AdvancedStrategy(name="L1", symbols=["A", "B", "C"], side="long", entry_setup="C > O",
                         entry_time="next_open", qty_type="shares", max_positions=2,
                         quantity_expr="OwnEquity / C / 20",
                         exit_stop="FillPrice * if(OwnEquity > 1000000, 0.97, 0.94)",
                         exit_limit="FillPrice * if(AccountEquity > 1000000, 1.05, 1.08)",
                         exit_rule="BarsHeld >= 6", commission_fixed=7.0,
                         strategy_score="OwnEquity - AccountEquity / 2" if scores else None),
        AdvancedStrategy(name="S2", symbols=["A", "B", "C"], side="short", entry_setup="C < O",
                         entry_time="this_close", qty_type="shares", max_positions=2,
                         quantity_expr="AccountEquity / C / 50",
                         exit_rule="OwnEquity < 999000 or BarsHeld >= 3", commission_fixed=5.0,
                         strategy_score="AccountEquity - OwnEquity" if scores else None),
        AdvancedStrategy(name="N3", symbols=["A", "B", "C"], side="long", entry_setup="C > C[1]",
                         entry_time="next_close", qty_type="shares", quantity=100.0,
                         max_positions=2, qty_final=None if scores else "OwnEquity / C / 40",
                         exit_rule="AccountEquity > 1003000 or BarsHeld >= 4",
                         strategy_score="OwnEquity" if scores else None),
    ]
    options = dict(RT_OPTIONS)
    if scores:
        options["stats_groups"] = {"Combined": {"strategies": ["ALL"], "max_positions": 3.0}}
    real = run_module.run_simulation
    states = {}
    for bar_core in ("off", "auto"):
        def forced(portfolio, _bar_core=bar_core, **kwargs):
            kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": _bar_core}
            states[_bar_core] = real(portfolio, **kwargs)
            return states[_bar_core]

        monkeypatch.setattr(run_module, "run_simulation", forced)
        run_backtest(strategies, frame, 1_000_000.0, options)
    loop, core = states["off"], states["auto"]
    assert core.core_path == "core"
    assert sum(len(t) for t in loop.trades) > 20
    loop.core_path = core.core_path
    assert state_digest(loop) == state_digest(core)


def test_own_and_account_equity_on_the_ast_route(monkeypatch) -> None:
    """A Quantity with PositionSum (the AST route, loop only) reads the same values: the
    NextOpen probes size 1050 (own) and 1200 (the account) as on the flat route."""
    paths = {"HOLD": HOLD, "OX": OWN, "PX": [], "QX": []}
    frame = _frame(paths)
    code = {symbol: 1_000_001 + k for k, symbol in enumerate(paths)}
    strategies = [
        _strategy("Acct", f"V == {code['HOLD']} and BarDate == 20250106", quantity=1000.0),
        _strategy("X", f"(V == {code['OX']} and BarDate == 20250106) or "
                  f"((V == {code['PX']} or V == {code['QX']}) and BarDate == 20250108)",
                  quantity_expr=(f"if(V == {code['OX']}, 1000, if(V == {code['PX']}, OwnEquity / 1000, "
                                 "AccountEquity / 1000)) + 0 * PositionSum(1)")),
    ]
    result = run_backtest(strategies, frame, 1_000_000.0, {**RT_OPTIONS, "bar_core": "off"})
    shares = {(item["strategy_name"], trade["symbol"]): trade["shares"]
              for item in (result if isinstance(result, list) else [result])
              if item["strategy_name"] != "PORTFOLIO" for trade in item["trades"]}
    # the account at the 1/8 close: 1,000,000 + 200,000 (HOLD) + 50,000 (OX)
    assert shares[("X", "PX")] == 1050.0
    assert shares[("X", "QX")] == 1250.0


def _import_text(tmp_path, *lines, settings=()):
    from photontest.rts_import import import_rts

    body = []
    if settings:
        body += ["Settings:", *[f"    {line}" for line in settings], ""]
    body += ["Strategy: A", "    Side: Long", "    EntrySetup: C > O", *[f"    {line}" for line in lines]]
    path = tmp_path / "case.rts"
    path.write_text("\n".join(body) + "\n", encoding="utf-8")
    config, notes = import_rts(path)
    return config["strategies"][0], [n for n in notes if n.level == "error"]


def test_rts_import_maps_s_equity_and_combined_s_equity_in_formulas(tmp_path) -> None:
    strategy, errors = _import_text(
        tmp_path,
        "Quantity: Combined(S.Equity) / C / 100 + S.Equity / C / 200",
        "QtyFinal: Min(Shares, S.Equity / C / 10)",
        "ExitRule: S.Equity < 900000 or combined( s.equity ) < 800000",
        "ExitStop: FillPrice * IIF(S.Equity > S.Alloc, 0.9, 0.95)",
    )
    assert not errors
    assert strategy["quantity_expr"] == "AccountEquity / C / 100 + OwnEquity / C / 200"
    assert strategy["qty_final"] == "rt_min(shares, ((ownequity / C) / 10))"
    assert strategy["exit_rule"] == "OwnEquity < 900000 or AccountEquity < 800000"
    assert "OwnEquity > S.Alloc" in strategy["exit_stop"]


def test_rts_import_keeps_s_equity_inside_extern_scopes(tmp_path) -> None:
    from photontest.rts_import import _map_equity_refs

    assert _map_equity_refs("Extern(@G, S.Equity) / S.Equity + Extern(@H, Combined(S.Equity))") == (
        "Extern(@G, S.Equity) / OwnEquity + Extern(@H, Combined(S.Equity))")


@pytest.mark.parametrize(("extra", "basis"), [
    ("Compounded: False", "start"),
    ("Allocation: Combined(S.Equity) * 0.5", "combined"),
    ("Allocation: S.StartEquity", "start"),
])
def test_rts_s_equity_imports_beside_another_allocation(tmp_path, extra, basis) -> None:
    """Job 5fe2ac74: S.Equity stays the own equity under Compounded: False and Allocation
    formulas (K 1040, L 1040, M 1050), so these no longer refuse to import."""
    strategy, errors = _import_text(tmp_path, extra, "Quantity: S.Equity / 1000")
    assert not errors
    assert strategy["allocation_basis"] == basis
    assert strategy["quantity_expr"] == "OwnEquity / 1000"


@pytest.mark.parametrize("quantity", ["S.Equity / 1000", "Combined(S.Equity) / 1000"])
def test_rts_s_equity_on_intraday_bars_is_refused(tmp_path, quantity) -> None:
    """Jobs 9d0974bc, 78e35fff, ec5c98f0, 70171a1a: on hourly bars RealTest reads S.Equity and
    Combined(S.Equity) from later bars than the order's (a look-ahead): refused."""
    _, errors = _import_text(tmp_path, f"Quantity: {quantity}", settings=("BarSize: Hourly",))
    assert [e.path for e in errors] == ["A.quantity_expr"]
    assert "look-ahead" in errors[0].message
