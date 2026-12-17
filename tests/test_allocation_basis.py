"""Per-strategy allocation basis: RealTest ``Allocation`` formulas (plan step 6, first item).

RealTest 2.0.99.22 evaluates a strategy's Allocation at the start of each date, so S.Alloc is
the basis at the close before the fill bar, times the formula's constant factor:
``Combined(S.Equity)`` the account, ``S.Equity`` the strategy's own equity (AccountSize plus
its own P&L net of commission without StartPercent, its sleeve with StartPercent),
``S.StartEquity`` its fixed start (AccountSize, or the sleeve start). Jobs 58f025ed (shared),
7ee2a9f5 (sleeves) and 6d80e010 (a percent literal is a syntax error) in
docs/plans/core_step_sessions/realtest_settlement_20261002/ALLOC_basis; job e85502d4 in
S5-4_allocation_import of docs/plans/core_step_sessions/realtest_settlement_20261001/cases.tar.gz.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.rts_import import import_rts

DATES = ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13"]
OPTIONS = {"working_orders_mode": "creation_time", "allocator_mode": "realtest",
           "selector_mode": "realtest", "rt_selection_mode": "turns", "rt_source_lifecycle": True,
           "liquidate_on_end": True, "qty_round_step": 1.0, "allow_opposite_same_sym": True,
           "fee_model": "commission"}
# (open, close) per day after 1/6 (100 everywhere on 1/6); probes cost 50 on every day
PATHS = {"LOS": [(100, 50)], "R": [(100, 130)], "U": [(100, 105), (105, 120)],
         "U2": [(100, 105), (105, 120)], "SL": [(100, 60)]}
SETUP = "(BarDate == 20250106 and C > 75) or (BarDate == 20250108 and C < 75)"


def _frame(symbols) -> pd.DataFrame:
    rows = []
    for symbol in symbols:
        last = 50.0 if symbol.startswith("P") else 100.0
        steps = PATHS.get(symbol, [])
        for k, day in enumerate(DATES):
            o, c = (last, last) if k == 0 or k > len(steps) else steps[k - 1]
            last = c
            rows.append({"date": pd.Timestamp(day), "symbol": symbol, "O": float(o),
                         "H": float(max(o, c)), "L": float(min(o, c)), "C": float(c),
                         "V": 1_000_000.0})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d")
    return frame


def _strategy(name, symbols, *, held=1000, **kwargs):
    """The RealTest case's strategy: ``held`` shares of each symbol closing above 75 on 1/6,
    and a probe (price 50) decided on 1/8 at ``Equity / 500`` shares (S.Alloc / 500)."""
    base = dict(side="long", exit_rule="0", max_positions=10, max_per_turn=1,
                entry_time="next_open", qty_type="shares")
    base.update(kwargs)
    return AdvancedStrategy(name=name, symbols=list(symbols), entry_setup=SETUP,
                            quantity_expr=f"if(C > 75, {held}, Equity / 500)", **base)


def _run(strategies, frame, bar_core, monkeypatch, *, options=None):
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    result = run_backtest(strategies, frame, options={**OPTIONS, **(options or {})},
                          initial_capital=1_000_000.0)
    assert paths == (["core"] if bar_core == "auto" else [None])
    items = result if isinstance(result, list) else [result]
    out: dict[tuple[str, str], list[float]] = {}
    for item in items:
        for trade in item["trades"]:
            out.setdefault((item["strategy_name"], trade["symbol"]), []).append(trade["shares"])
    return out


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("margin", [False, True], ids=["cash", "margin"])
def test_shared_account_own_and_start_allocations(bar_core, margin, monkeypatch) -> None:
    """Job 58f025ed (no StartPercent): Loser loses 100,000 open on 1/7; OwnW makes 30,000 on
    R (exits at the 1/8 open) and 20,000 open on U and pays 30,000 commission; OwnT (ThisClose)
    is up 5,000 on U2 at the 1/7 close and paid 10,000; StartW loses 40,000 on SL.
    RealTest S.Alloc / 500: OwnW S.Equity 1,020,000 (own, net of commission, at the 1/8
    close) -> 2040; OwnT S.Equity at the 1/7 close 995,000 -> 1990; StartW S.StartEquity
    after its loss 1,000,000 -> 2000 (and 2000 more SL on the re-entry at 60); StartH
    S.StartEquity * 0.5 -> 1000; OwnH S.Equity * 0.5 -> 1000; DefP the account 880,000 -> 1760."""
    frame = _frame(["LOS", "R", "U", "U2", "SL", "PNO", "PTC", "PSE", "PSH", "POH", "PDF"])
    strategies = [
        _strategy("Loser", ["LOS"], held=2000),
        _strategy("OwnW", ["R", "U", "PNO"], allocation_basis="own", exit_rule="C > 125",
                  exit_time="next_open", commission_fixed=10_000.0),
        _strategy("OwnT", ["U2", "PTC"], allocation_basis="own", entry_time="this_close",
                  commission_fixed=10_000.0),
        _strategy("StartW", ["SL", "PSE"], allocation_basis="start",
                  exit_rule="C < 70 and C > 55", exit_time="next_open"),
        _strategy("StartH", ["PSH"], allocation_basis="start", allocation_scale=0.5),
        _strategy("OwnH", ["POH"], allocation_basis="own", allocation_scale=0.5),
        _strategy("DefP", ["PDF"]),
    ]
    # Native job 58f025ed has the default Margin account. The Python cash-account
    # control leaves $40,500 for the final SL fill: floor(40,500 / 60) = 675.
    shares = _run(strategies, frame, bar_core, monkeypatch,
                  options={"allow_negative_free_cash": margin})
    probes = {"OwnW": "PNO", "OwnT": "PTC", "StartW": "PSE", "StartH": "PSH", "OwnH": "POH",
              "DefP": "PDF"}
    assert {name: shares[(name, symbol)] for name, symbol in probes.items()} == {
        "OwnW": [2040.0], "OwnT": [1990.0], "StartW": [2000.0], "StartH": [1000.0],
        "OwnH": [1000.0], "DefP": [1760.0],
    }
    assert shares[("StartW", "SL")] == [1000.0, 2000.0 if margin else 675.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_start_percent_sleeve_allocations(bar_core, monkeypatch) -> None:
    """Job 7ee2a9f5 (StartPercent 20/20/20/15/15, 10% idle): at the 1/8 close Loser's sleeve
    is 100,000, A2's 160,000 after a 40,000 loss, the account 860,000. RealTest S.Alloc /
    500: A1 Combined(S.Equity) 860,000 -> 1720; A2 S.StartEquity 200,000 -> 400 (and 400 SL
    on the re-entry); A3 S.Equity * 0.5 75,000 -> 150; A0 default 150,000 -> 300."""
    frame = _frame(["LOS", "SL", "PA1", "PA2", "PA3", "PA0"])
    strategies = [
        _strategy("Loser", ["LOS"], held=2000, allocation=0.2),
        _strategy("A1", ["PA1"], allocation=0.2, allocation_basis="combined"),
        _strategy("A2", ["SL", "PA2"], allocation=0.2, allocation_basis="start",
                  exit_rule="C < 70 and C > 55", exit_time="next_open"),
        _strategy("A3", ["PA3"], allocation=0.15, allocation_basis="own", allocation_scale=0.5),
        _strategy("A0", ["PA0"], allocation=0.15),
    ]
    shares = _run(strategies, frame, bar_core, monkeypatch,
                  options={"shared_cash": False, "use_combined_equity": False})
    assert {name: shares[(name, f"P{name}")] for name in ("A1", "A2", "A3", "A0")} == {
        "A1": [1720.0], "A2": [400.0], "A3": [150.0], "A0": [300.0],
    }
    assert shares[("A2", "SL")] == [1000.0, 400.0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_scaled_allocations_size_percent_entries(bar_core, monkeypatch) -> None:
    """Job e85502d4 (S5-1 shared data: the account is 1,000,000 at the end of 1/7 and
    1,080,000 at the end of 1/8): Percent 1 NextOpen with Combined(S.Equity) * 0.5 -> 54,
    ThisClose with Combined(S.Equity) / 4 -> 25, NextClose with S.StartEquity -> 100;
    S.Alloc / 10000 NextOpen with S.Equity (own, no trades) -> 100, NextClose with
    S.Equity * 2 -> 200."""
    rows = []
    hold = {"2025-01-08": (100.0, 200.0, 100.0, 200.0), "2025-01-09": (300.0, 400.0, 300.0, 400.0),
            "2025-01-10": (400.0,) * 4, "2025-01-13": (400.0,) * 4}
    stp = {"2025-01-08": (100.0, 100.0, 50.0, 100.0)}
    symbols = ["HOLD", "STP", "NOP", "TCP", "NCP", "NOA", "NCA"]
    for day in DATES:
        for symbol in symbols:
            o, h, l, c = {"HOLD": hold, "STP": stp}.get(symbol, {}).get(day, (100.0,) * 4)
            rows.append({"date": pd.Timestamp(day), "symbol": symbol, "O": o, "H": h, "L": l,
                         "C": c, "V": 1_000_000.0})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d")
    common = dict(side="long", exit_rule="0", max_positions=1)
    probe = dict(entry_setup="BarDate == 20250108", **common)
    strategies = [
        AdvancedStrategy(name="seed", symbols=["HOLD"], entry_setup="BarDate == 20250106",
                         entry_time="next_open", qty_type="shares", quantity=1000, **common),
        AdvancedStrategy(name="seed_stop", symbols=["STP"], entry_setup="BarDate == 20250106",
                         entry_time="next_open", qty_type="shares", quantity=1000,
                         exit_stop="fill_price - 20", **common),
        AdvancedStrategy(name="NOP", symbols=["NOP"], entry_time="next_open", qty_type="percent",
                         quantity=0.01, allocation_basis="combined", allocation_scale=0.5, **probe),
        AdvancedStrategy(name="TCP", symbols=["TCP"], entry_time="this_close", qty_type="percent",
                         quantity=0.01, allocation_basis="combined", allocation_scale=0.25, **probe),
        AdvancedStrategy(name="NCP", symbols=["NCP"], entry_time="next_close", qty_type="percent",
                         quantity=0.01, allocation_basis="start", **probe),
        AdvancedStrategy(name="NOA", symbols=["NOA"], entry_time="next_open", qty_type="shares",
                         quantity_expr="Equity / 10000", allocation_basis="own", **probe),
        AdvancedStrategy(name="NCA", symbols=["NCA"], entry_time="next_close", qty_type="shares",
                         quantity_expr="Equity / 10000", allocation_basis="own",
                         allocation_scale=2.0, **probe),
    ]
    shares = _run(strategies, frame, bar_core, monkeypatch)
    assert {name: shares[(name, name)] for name in ("NOP", "TCP", "NCP", "NOA", "NCA")} == {
        "NOP": [54.0], "TCP": [25.0], "NCP": [100.0], "NOA": [100.0], "NCA": [200.0],
    }


def test_allocation_basis_field_validation() -> None:
    with pytest.raises(ValueError, match="allocation_basis"):
        AdvancedStrategy(name="x", side="long", entry_setup="1", exit_rule="0", allocation_basis="cash")
    for scale in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="allocation_scale"):
            AdvancedStrategy(name="x", side="long", entry_setup="1", exit_rule="0", allocation_basis="own", allocation_scale=scale)
    assert AdvancedStrategy(name="x", side="long", entry_setup="1", exit_rule="0", allocation_basis=" Own ").allocation_basis == "own"


def _rts(tmp_path: Path, strategies, *, start_percent: bool = False) -> Path:
    path = tmp_path / "alloc.rts"
    body = []
    for name, allocation, extra in strategies:
        lines = [f"Strategy: {name}", "    Side: Long", "    EntrySetup: C > 0"]
        if not extra:
            lines += ["    QtyType: Percent", "    Quantity: 10"]
        if start_percent:
            lines.append("    StartPercent: 20")
        if allocation is not None:
            lines.append(f"    Allocation: {allocation}")
        lines.extend(f"    {line}" for line in extra)
        body.append("\n".join(lines))
    path.write_text("Settings:\n    AccountSize: 100000\n\n" + "\n\n".join(body) + "\n")
    return path


@pytest.mark.parametrize(("start_percent", "formula", "expected"), [
    (False, "Combined(S.Equity)", (None, 1.0)),
    (False, "combined(s.equity) * 0.5", ("combined", 0.5)),
    (False, "Combined(S.Equity) / 4", ("combined", 0.25)),
    (False, "0.5 * Combined(S.Equity)", ("combined", 0.5)),
    (False, "S.Equity", ("own", 1.0)),
    (False, "S.Equity * 2", ("own", 2.0)),
    (False, "S.StartEquity", ("start", 1.0)),
    (False, "S.StartEquity * 0.5", ("start", 0.5)),
    (True, "S.Equity", (None, 1.0)),
    (True, "S.Equity * 0.5", ("own", 0.5)),
    (True, "Combined(S.Equity)", ("combined", 1.0)),
    (True, "S.StartEquity", ("start", 1.0)),
])
def test_rts_allocation_forms_import_as_a_basis(tmp_path, start_percent, formula, expected) -> None:
    config, notes = import_rts(_rts(tmp_path, [("A", formula, [])], start_percent=start_percent))
    assert [n for n in notes if n.level == "error" and n.path.endswith("Allocation")] == []
    strategy = config["strategies"][0]
    assert (strategy.get("allocation_basis"), strategy.get("allocation_scale", 1.0)) == expected


@pytest.mark.parametrize("formula", [
    "25%", "S.Equity + 1000", "Combined(S.Equity) * S.Equity", "Max(S.Equity, 1000)",
    "Combined(S.Equity) * 0", "S.Equity / 0", "Combined(S.Equity) * -1", "Combined(S.StartEquity)",
])
def test_rts_other_allocation_formulas_stay_import_errors(tmp_path, formula) -> None:
    config, notes = import_rts(_rts(tmp_path, [("A", formula, [])]))
    errors = [n for n in notes if n.level == "error" and n.path == "A.Allocation"]
    assert len(errors) == 1
    assert "Combined(S.Equity), S.Equity or S.StartEquity" in errors[0].message
    assert "allocation_basis" not in config["strategies"][0]


def test_rts_s_equity_formulas_import_as_own_equity_beside_any_allocation(tmp_path) -> None:
    """RealTest's S.Equity in a formula is the strategy's own equity whatever its Allocation
    (job 5fe2ac74): it imports as OwnEquity, so a scaled Allocation no longer refuses it."""
    quantity = ["QtyType: Shares", "Quantity: S.Equity / 1000"]
    config, notes = import_rts(_rts(tmp_path, [("A", "Combined(S.Equity) * 0.5", quantity),
                                               ("B", "S.Equity", quantity)]))
    assert not [n for n in notes if n.level == "error" and n.path.endswith("Allocation")]
    assert [st["quantity_expr"] for st in config["strategies"]] == ["OwnEquity / 1000"] * 2


@pytest.mark.parametrize(("change", "options", "reason"), [
    ({"is_tracker": True}, {}, "a tracker"),
    ({"qty_price": "order_price"}, {}, "QtyPrice: OrderPrice"),
    ({}, {"alloc_base_mode": "cash"}, "alloc_base_mode='cash'"),
    ({}, {"capital_factor": 2.0}, "capital sizing"),
    ({}, {"alloc_minus_orders": True}, "alloc_minus_orders"),
])
def test_allocation_basis_refuses_unsupported_combinations(change, options, reason) -> None:
    frame = _frame(["PDF", "PNO"])
    strategies = [_strategy("DefP", ["PDF"]),
                  _strategy("OwnP", ["PNO"], allocation_basis="own", **change)]
    with pytest.raises(ValueError, match=f"allocation_basis is not supported with {reason}"):
        run_backtest(strategies, frame, options={**OPTIONS, **options, "bar_core": "off"},
                     initial_capital=1_000_000.0)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_percent_group_cap_divides_by_the_allocation_formula(bar_core, monkeypatch) -> None:
    """CASH-8 alloc1 (job 7a53770b): one shared account of 100,000, C with
    ``Allocation: Combined(S.Equity) * 0.1``, Combined MaxExposure 50; B holds $12,000, so
    C's $2,000 order makes 14,000 over C's S.Alloc of 10,000 and C is skipped (over the
    account it would be 14% and enter)."""
    labels = pd.bdate_range("2025-01-06", "2025-01-10")
    frame = pd.DataFrame(100.0, columns=list("OHLC"), index=pd.MultiIndex.from_product(
        [labels, ["XB", "XC"]], names=["date", "symbol"]))
    frame["V"] = 1_000_000.0
    common = dict(side="long", entry_time="next_open", exit_rule="False", max_positions=1,
                  qty_type="money")
    strategies = [
        AdvancedStrategy(name="B", symbols=["XB"], entry_setup="BarDate == 20250106",
                         quantity=12_000.0, **common),
        AdvancedStrategy(name="C", symbols=["XC"], entry_setup="BarDate == 20250107",
                         quantity=2_000.0, allocation_basis="combined", allocation_scale=0.1,
                         **common),
    ]
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    results = run_backtest(strategies, frame, 100_000.0, {
        "allocator_mode": "realtest", "selector_mode": "realtest", "rt_group_caps": True,
        "liquidate_on_end": True, "qty_round_step": 1.0,
        "stats_groups": {"Combined": {"strategies": ["ALL"], "max_gross_exposure": 0.5}}})
    assert paths == (["core"] if bar_core == "auto" else [None])
    entered = {item["strategy_name"]: trade["shares"] for item in results
               if item.get("strategy_name") in {"B", "C"} for trade in item["trades"]}
    assert entered == {"B": 120.0}
