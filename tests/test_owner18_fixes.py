"""Owner decisions of 2026-10-02 (LOOP_DEFECTS.md, the 18 owner items): the FIX items, loop
(bar_core='off') and core (bar_core='auto') alike. RealTest cases and job ids are in
docs/plans/core_step_sessions/realtest_settlement_owner18/FINDINGS.md."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

DATES = ["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10", "2025-01-13"]


def _frame(paths: dict[str, list[tuple[float, float]]], dates=DATES) -> pd.DataFrame:
    """Flat 100 bars unless ``paths[symbol]`` gives (open, close) per day. The volume column
    carries a code per symbol, 1000001 for the first (the daily path has no Symbol variable)."""
    rows = []
    for code, (symbol, steps) in enumerate(paths.items(), start=1_000_001):
        for k, day in enumerate(dates):
            o, c = steps[k] if k < len(steps) else steps[-1] if steps else (100.0, 100.0)
            rows.append({"date": pd.Timestamp(day), "symbol": symbol, "O": float(o),
                         "H": float(max(o, c)), "L": float(min(o, c)), "C": float(c),
                         "V": float(code)})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d")
    return frame


def _strategy(name, symbols, setup, **kwargs) -> AdvancedStrategy:
    base = dict(side="long", exit_rule="0", max_positions=10, entry_time="next_open",
                qty_type="shares", quantity=10.0)
    base.update(kwargs)
    return AdvancedStrategy(name=name, symbols=list(symbols), entry_setup=setup, **base)


def _run(strategies, frame, bar_core, monkeypatch, *, options=None, capital=100_000.0):
    """Trades per (strategy, symbol) as (entry date, shares, entry price, exit date, exit price)."""
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    opts = {"selector_mode": "realtest", "liquidate_on_end": True, "qty_round_step": 1.0}
    opts.update(options or {})
    result = run_backtest(strategies, frame, capital, opts)
    assert paths == (["core"] if bar_core == "auto" else [None]), paths
    days = [str(day)[:10] for day in frame.index.get_level_values(0).unique()]
    out: dict[tuple[str, str], list[tuple]] = {}
    for item in (result if isinstance(result, list) else [result]):
        if item["strategy_name"] == "PORTFOLIO":
            continue
        for trade in item["trades"]:
            out.setdefault((item["strategy_name"], trade["symbol"]), []).append(
                (days[int(trade["entry_date"])], trade["shares"], trade["entry_price"],
                 days[int(trade["exit_date"])], trade["exit_price"]))
    return out, result


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector", ["realtest", "sequential"])
def test_sb3_quantity_reads_the_strategy_own_position_count(selector, bar_core, monkeypatch) -> None:
    """SB-3, RealTest job d65f485b: A holds XA from the 1/7 open; B buys XB at the 1/9 open with
    Quantity IIF(S.Positions >= 1, 1, 7): its own count is 0, so 7 (the account count gave 1).
    C exits XC at the 1/9 open and buys XD at the same open: 7 (exits at the open count)."""
    frame = _frame({s: [] for s in ("XA", "XB", "XC", "XD")})
    qty = "IIF(PosCount >= 1, 1, 7) + 0 * Equity"
    strategies = [
        _strategy("A", ["XA"], "BarDate == 20250106"),
        _strategy("B", ["XB"], "BarDate == 20250108", quantity_expr=qty),
        _strategy("C", ["XC", "XD"], "(V == 1000003 and BarDate == 20250106) or "
                  "(V == 1000004 and BarDate == 20250108)", quantity_expr=qty,
                  exit_rule="BarDate == 20250108", exit_time="next_open"),
    ]
    trades, _ = _run(strategies, frame, bar_core, monkeypatch, options={"selector_mode": selector})
    assert trades[("B", "XB")][0][:2] == ("2025-01-09", 7.0)
    assert trades[("C", "XD")][0][:2] == ("2025-01-09", 7.0)


RT_OPTIONS = {"allocator_mode": "realtest", "selector_mode": "realtest", "rt_group_caps": True,
              "fee_model": "commission", "rt_selection_mode": "turns", "allow_opposite_same_sym": True,
              "liquidate_on_end": True, "rt_source_lifecycle": True, "qty_round_step": 1.0}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("entry_time, sign, winner", [
    ("this_close", "", "A"), ("this_close", "-", "B"), ("next_open", "", "B"),
])
def test_sss6_strategy_score_reads_the_decision_bar_snapshot(entry_time, sign, winner, bar_core,
                                                             monkeypatch) -> None:
    """SSS-6, RealTest jobs f9ab3e8d / ed5c462c (ThisClose) and 826c145f (NextOpen): A and B
    hold 100 XA / XB; XA closes 90 on 1/8 and 120 on 1/9. Both set up a second entry for the one
    free Combined slot; StrategyScore is (-)StrategyEquity at the decision bar's close: the 1/9
    close for ThisClose (A +2000 leads), the 1/8 close for NextOpen (A -1000 trails)."""
    first, second = ("20250107", "20250109") if entry_time == "this_close" else ("20250106", "20250108")
    xa = [(100, 100), (100, 100), (90, 90), (120, 120)]
    frame = _frame({"XA": xa, "XB": [], "YA": [], "YB": []})
    strategies = [
        _strategy(name, [], f"(V == {x} and BarDate == {first}) or (V == {y} and BarDate == {second})",
                  entry_time=entry_time, quantity=100.0, max_per_turn=1,
                  strategy_score=f"{sign}StrategyEquity")
        for name, x, y in (("A", 1000001, 1000003), ("B", 1000002, 1000004))
    ]
    options = {**RT_OPTIONS, "stats_groups": {"Combined": {"strategies": ["ALL"], "max_positions": 3.0}}}
    trades, _ = _run(strategies, frame, bar_core, monkeypatch, options=options)
    second_entries = sorted(name for (name, symbol) in trades if symbol in ("YA", "YB"))
    assert second_entries == [winner]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_sss6_extern_scope_equity_reads_the_formula_bar_snapshot(bar_core, monkeypatch) -> None:
    """SSS-6: Extern(@A, Equity) is A's strategy snapshot at the formula bar (the ThisClose
    decision bar 1/9: XA at 120, A +2000 above B), not A's equity at the previous close (1/8:
    XA at 90, A 1000 below B)."""
    xa = [(100, 100), (100, 100), (90, 90), (120, 120)]
    frame = _frame({"XA": xa, "XB": [], "YA": [], "YB": []})
    strategies = [
        _strategy("A", [], "V == 1000001 and BarDate == 20250107", entry_time="this_close",
                  quantity=100.0),
        _strategy("B", [], "(V == 1000002 and BarDate == 20250107) or (V == 1000004 and "
                  "BarDate == 20250109 and Extern(@A, Equity) > Extern(@B, Equity))",
                  entry_time="this_close", quantity=100.0),
    ]
    trades, _ = _run(strategies, frame, bar_core, monkeypatch, options=RT_OPTIONS)
    assert [day for day, *_ in trades.get(("B", "YB"), [])] == ["2025-01-09"]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("case", ["queued", "fired"])
def test_pyr6_no_pyramid_add_while_the_exit_is_queued_or_fired(case, bar_core, monkeypatch) -> None:
    """PYR-6: the base fills at the 1/7 open; the 1/7 setup triggers an add at the 1/8 close, and
    the next-open exit rule fires on the same 1/7 decision. "queued": the 1/8 open is missing, so
    the exit waits for the 1/9 open; "fired": ExitQty 0.5 sold half at the 1/8 open. The add used
    to fill anyway (queued: the exit then sold 200 shares)."""
    import numpy as np

    frame = _frame({"XA": []})
    options = {}
    exit_qty = None
    if case == "queued":
        frame.loc[(pd.Timestamp("2025-01-08"), "XA"), "O"] = np.nan
        options["data_validation_mode"] = "warn"
    else:
        exit_qty = "0.5"
    strategy = _strategy("P", ["XA"], "BarDate <= 20250107", quantity=100.0, max_positions=1,
                         allow_pyramid=True, max_pyramid=1, exit_rule="BarDate == 20250107",
                         exit_time="next_open", exit_qty=exit_qty)
    trades, _ = _run([strategy], frame, bar_core, monkeypatch, options=options)
    expected = ([("2025-01-07", 100.0, 100.0, "2025-01-09", 100.0)] if case == "queued" else
                [("2025-01-07", 50.0, 100.0, "2025-01-08", 100.0),
                 ("2025-01-07", 50.0, 100.0, "2025-01-13", 100.0)])
    assert trades[("P", "XA")] == expected


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_cash9_a_sleeve_may_buy_beyond_its_own_cash(bar_core, monkeypatch) -> None:
    """CASH-9 part 2, RealTest job 640c6730 (StartPercent 10 / 80 / 10, separate accounts): C
    buys 150 XC at 100 in its 10,000 sleeve (the sleeve clip cut it to 100); after XC falls to
    30 (sleeve equity -500) C still buys 10 YC, and A (short, sleeve equity -2,000) 10 YA."""
    frame = _frame({"XA": [(100, 100), (100, 220), (220, 220)], "YA": [],
                    "XC": [(100, 100), (100, 30), (30, 30)], "YC": []})
    strategies = [
        _strategy("A", [], "(V == 1000001 and BarDate == 20250106) or (V == 1000002 and BarDate == 20250108)",
                  side="short", allocation=0.1, quantity_expr="IIF(V == 1000001, 100, 10)"),
        _strategy("B", [], "0", allocation=0.8),
        _strategy("C", [], "(V == 1000003 and BarDate == 20250106) or (V == 1000004 and BarDate == 20250108)",
                  allocation=0.1, quantity_expr="IIF(V == 1000003, 150, 10)"),
    ]
    options = {**RT_OPTIONS, "shared_cash": False, "use_combined_equity": False}
    trades, _ = _run(strategies, frame, bar_core, monkeypatch, options=options)
    assert [t[:2] for t in trades[("C", "XC")]] == [("2025-01-07", 150.0)]
    assert [t[:2] for t in trades[("C", "YC")]] == [("2025-01-09", 10.0)]
    assert [t[:2] for t in trades[("A", "YA")]] == [("2025-01-09", 10.0)]


def _run_matrices(strategies, mats, options, bar_core, symbols=("A",), capital=100_000.0):
    import warnings

    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation

    opts = {**options, "bar_core": bar_core}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        portfolio = compile_portfolio(list(strategies), mats, options=opts, initial_capital=capital,
                                      symbols=list(symbols))
        state = run_simulation(portfolio, selector_mode=opts.get("selector_mode", "realtest"),
                               options=opts)
    assert state.core_path == ("core" if bar_core == "auto" else None), state.core_path
    return state


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_cat6_an_exit_leaves_the_exposure_group_book_at_its_own_mark(bar_core) -> None:
    """CAT-6: HoldA's 100 shares (bought at 100) stop out at 60 on bar 2, which closes at 130.
    The group book (long cap 14,000) valued them at the 130 close and subtracted only the 6,000
    exit notional, so ReA's ThisClose entry of 13,000 saw 20,000 and was refused."""
    import numpy as np

    d = 5
    price = np.full((d, 1), 100.0)
    close = price.copy()
    close[2, 0] = 130.0
    low = price.copy()
    low[2, 0] = 55.0
    mats = {"O": price.copy(), "H": np.maximum(price, close), "L": low, "C": close,
            "V": np.full_like(price, 1e6), "is_in_universe": np.ones_like(price, dtype=np.bool_),
            "sig_a": np.array([[True]] + [[False]] * (d - 1)),
            "sig_r": np.array([[False], [False], [True], [False], [False]])}
    hold = AdvancedStrategy(name="HoldA", side="long", entry_setup="sig_a", entry_time="this_close",
                            exit_rule="False", exit_stop="60", exit_stop_time="intraday",
                            qty_type="shares", quantity=100.0)
    reentry = AdvancedStrategy(name="ReA", side="long", entry_setup="sig_r", entry_time="this_close",
                               exit_rule="False", qty_type="shares", quantity=100.0)
    options = {"use_prev_bar_for_entries": False, "working_orders_mode": "creation_time",
               "allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": False,
               "qty_round_step": 0.0, "allow_multi_strategy_same_symbol": True,
               "exposure_groups": [{"strategies": [0, 1], "max_long": 14_000.0}]}
    state = _run_matrices([hold, reentry], mats, options, bar_core)
    assert [(t["entry_date"], t["exit_date"], t["exit_price"]) for t in state.trades[0]] == [(0, 2, 60.0)]
    assert bool(state.active[1, 0])


def test_beta3_an_unvalued_held_symbol_is_unknown_beta() -> None:
    """BETA-3: a held symbol without a valuation price (NaN weight) used to drop out of the book;
    it is unknown exposure of unknown size (NaN), and a NaN unknown weight makes the capacity
    rule conservative like any unknown exposure."""
    import math

    from photontest.engine.beta_policy import beta_capacity_scale, beta_exposure

    net, gross, unknown = beta_exposure([float("nan"), 0.5, float("nan")], [1.0, 1.0, 1.0],
                                        held=[True, True, False])
    assert (net, gross) == (0.5, 0.5) and math.isnan(unknown)
    assert beta_exposure([float("nan"), 0.5], [1.0, 1.0], held=[False, True]) == (0.5, 0.5, 0.0)
    bounds = dict(current_net=0.5, current_gross=0.5, net_delta=0.2, gross_delta=0.2,
                  min_net=None, max_net=1.0, max_gross=1.0)
    assert beta_capacity_scale(unknown_notional=0.0, **bounds) == 1.0
    assert beta_capacity_scale(unknown_notional=float("nan"), **bounds) == 0.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_beta3_the_beta_series_counts_an_unvalued_held_symbol_as_unknown(bar_core, monkeypatch) -> None:
    """BETA-3 (spec probe D1): AAA and SPY are held from bar 1; AAA's close is missing on bar 12.
    The bar-12 row used to show AAA nowhere (net 0.79, unknown 0). Since the malformed-bar rule
    (19add48ef, as Rust C35) a held position on a malformed bar keeps its last executable close as
    its mark, so AAA's size is known on bar 12 and only its beta is unknown (no fresh return): the
    row reports that size as unknown beta notional. A held symbol with no mark at all still gives
    NaN (test_beta3_an_unvalued_held_symbol_is_unknown_beta)."""
    import numpy as np

    from tests.engine_fixtures import make_ohlcv

    frame = make_ohlcv(n_bars=20, symbols=("AAA", "SPY"), seed=5)
    frame = frame.rename(columns={"open": "O", "high": "H", "low": "L", "close": "C", "volume": "V"})
    row = frame.index.get_loc((frame.index.get_level_values(0).unique()[12], "AAA"))
    frame.iloc[row, frame.columns.get_loc("C")] = np.nan
    strategy = AdvancedStrategy(name="b", side="long", entry_setup="C > 0", exit_rule="False",
                                max_positions=2, qty_type="percent", quantity=0.3)
    policy = {"benchmark": "SPY", "lookback": 4, "min_periods": 2, "max_gross_beta_exposure": 50.0,
              "overrides": {"AAA": 1.0}}
    _, result = _run([strategy], frame, bar_core, monkeypatch,
                     options={"data_validation_mode": "warn", "beta_policy": policy,
                              "liquidate_on_end": False, "qty_round_step": 0.0})
    series = result["beta_exposure_series"]
    closes = frame.xs("AAA", level=1)["C"]
    # Bar 13 has a close but no fresh return either, so AAA's beta is still unknown there: the
    # same held shares, marked at bar 11's close on bar 12 and at bar 13's own close on bar 13.
    shares = series[13]["unknown_beta_notional"] / closes.iloc[13]
    assert shares > 0.0
    assert series[12]["unknown_beta_notional"] == pytest.approx(shares * closes.iloc[11], rel=1e-6)
    assert series[11]["unknown_beta_notional"] == 0.0


def _coarse_frames(daily_rows):
    """A 30-minute FINE panel (session 08:00-10:00, four end-labelled bars a day, 1/6-1/9) and
    the Daily bars of the Daily-only symbol COARSE: (open, high, low, close) per day."""
    days = (6, 7, 8, 9)
    labels = pd.DatetimeIndex([f"2025-01-{day:02d} {h:02d}:{m:02d}Z" for day in days
                               for h, m in ((8, 30), (9, 0), (9, 30), (10, 0))])
    fine = pd.DataFrame({"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1000.0},
                        index=pd.MultiIndex.from_product([labels, ["FINE"]], names=["date", "symbol"]))
    fine.attrs.update(timeframe="30m", bar_label="end", session="short")
    o, h, low, c = zip(*daily_rows)
    daily = pd.DataFrame({"O": o, "H": h, "L": low, "C": c, "V": 10_000.0},
                         index=pd.MultiIndex.from_product(
                             [pd.DatetimeIndex([f"2025-01-{day:02d}" for day in days]), ["COARSE"]],
                             names=["date", "symbol"]))
    daily.attrs.update(timeframe="1d", bar_label="end", session="short")
    return fine, daily


def _coarse_run(strategy_updates, daily_rows, bar_core, monkeypatch, **options):
    import photontest.engine.run as run_module

    fine, daily = _coarse_frames(daily_rows)
    fields = dict(name="coarse", side="long", symbols=["COARSE"], session="short",
                  decision_timeframe="1d", entry_setup="BarDate == 20250106", entry_time="next_open",
                  exit_rule="False", exit_time="next_open", qty_type="shares", quantity=100,
                  max_positions=1)
    fields.update(strategy_updates)
    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    opts = {"timeframe": "30m", "sessions": {"short": "08:00 - 10:00"}, "tf_data": {"1d": daily},
            "liquidate_on_end": True}
    opts.update(options)
    result = run_backtest(AdvancedStrategy(**fields), fine, 100_000.0, opts)
    assert paths == (["core"] if bar_core == "auto" else [None]), paths
    return [(t["entry_price"], str(t["exit_timestamp"]), t["exit_price"], t["exit_kind"])
            for t in result["trades"]]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_coarse4_close_watermarks_take_only_daily_closes(bar_core, monkeypatch) -> None:
    """COARSE-4: a Daily-only position bought at the 1/7 open (110) closes 105 and 108; the
    1/8 open (120) is no close. The close watermark used to take the published open, so
    close_high_since_entry > 115 sold at the 1/9 open."""
    rows = [(99, 101, 98, 100), (110, 111, 104, 105), (120, 121, 107, 108), (100, 101, 99, 100)]
    trades = _coarse_run({"exit_rule": "close_high_since_entry > 115"}, rows, bar_core, monkeypatch)
    assert trades == [(110.0, "2025-01-09 10:00:00+00:00", 100.0, "eod")]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_coarse7_a_carried_settlement_uses_the_last_daily_close(bar_core, monkeypatch) -> None:
    """COARSE-7: the run ends inside the 1/9 session (its Daily close is dropped from the
    bindings, so the last row is no close row of COARSE). With the RT source lifecycle the
    end-of-data liquidation used the published mark, the 1/9 open (95); it settles at the last
    Daily close, 108 (1/8)."""
    import dataclasses

    import numpy as np

    import photontest.engine.run as run_module

    real_prepare = run_module._prepare_coarse_execution_bindings

    def without_last_close(*args, **kwargs):
        cache, bindings, mask, clock = real_prepare(*args, **kwargs)
        rows = np.flatnonzero(np.asarray(bindings.close_eligible)[:, 0])
        last = int(rows[-1])
        close_eligible = np.array(bindings.close_eligible, copy=True)
        close_prices = np.array(bindings.close_prices, copy=True)
        period_complete = np.array(bindings.period_complete, copy=True)
        close_eligible[last, 0] = False
        close_prices[last, 0] = np.nan
        period_complete[last, 0] = False
        bindings = dataclasses.replace(bindings, close_eligible=close_eligible,
                                       close_prices=close_prices, period_complete=period_complete)
        return cache, bindings, mask, clock

    monkeypatch.setattr(run_module, "_prepare_coarse_execution_bindings", without_last_close)
    rows = [(99, 101, 98, 100), (110, 111, 104, 105), (120, 121, 107, 108), (95, 101, 94, 100)]
    trades = _coarse_run({}, rows, bar_core, monkeypatch, rt_source_lifecycle=True)
    assert [(entry, price, kind) for entry, _, price, kind in trades] == [(110.0, 108.0, "eod")]


# ---- Step-6 leftovers (TASK.md step 6) ----------------------------------------------------------


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_s_alloc_and_compounded_false_match_realtest(bar_core, monkeypatch) -> None:
    """RealTest job 0040f3e2 (realtest_settlement_20261002_fix9, SEQ_compounded; shared, AccountSize
    1,000,000): at the 1/8 close the account is 880,000; C (Compounded: False, the start basis)
    lost 40,000. Probes at 50 sized S.Alloc / 500: C 2000 (S.StartEquity), D 1760 (the account).
    ``S.Alloc`` is Photon's ``Equity``."""
    paths = {"LOS": [(100, 100), (100, 50), (50, 50)], "XA": [(100, 100), (100, 130), (130, 130)],
             "SL": [(100, 100), (100, 60), (60, 60)], "PA": [(50, 50)], "PC": [(50, 50)],
             "PD": [(50, 50)]}
    frame = _frame(paths)
    code = {symbol: 1_000_001 + k for k, symbol in enumerate(paths)}
    strategies = [
        _strategy("L", [], f"V == {code['LOS']} and BarDate == 20250106", quantity=2000.0),
        _strategy("A", [], f"V == {code['XA']} and BarDate == 20250106", quantity=1000.0,
                  commission_fixed=10_000.0),
        _strategy("C", [], f"(V == {code['SL']} and BarDate == 20250106) or "
                  f"(V == {code['PC']} and BarDate == 20250108)",
                  quantity_expr=f"IIF(V == {code['SL']}, 1000, S.Alloc / 500)", allocation_basis="start"),
        _strategy("D", [], f"V == {code['PD']} and BarDate == 20250108", quantity_expr="S.Alloc / 500"),
    ]
    trades, _ = _run(strategies, frame, bar_core, monkeypatch,
                     options={**RT_OPTIONS, "working_orders_mode": "creation_time"}, capital=1_000_000.0)
    assert [t[:2] for t in trades[("C", "PC")]] == [("2025-01-09", 2000.0)]
    assert [t[:2] for t in trades[("D", "PD")]] == [("2025-01-09", 1760.0)]


def _import_text(tmp_path, body: str):
    from photontest.rts_import import import_rts

    path = tmp_path / "case.rts"
    path.write_text(body, encoding="utf-8")
    return import_rts(path)


def test_rts_compounded_false_imports_as_the_start_basis(tmp_path) -> None:
    config, notes = _import_text(tmp_path, "\n".join([
        "Strategy: A", "    Side: Long", "    EntrySetup: True", "    ExitRule: False",
        "    Compounded: False", "    Quantity: S.Alloc / 500",
    ]))
    assert not [n for n in notes if n.level == "error"]
    assert config["strategies"][0]["allocation_basis"] == "start"


def test_rts_compounded_false_preserves_explicit_allocation(tmp_path) -> None:
    """LANG45 combined_explicit_false settles allocation separately from reporting."""
    config, notes = _import_text(tmp_path, "\n".join([
        "Strategy: A", "    Side: Long", "    EntrySetup: True", "    ExitRule: False",
        "    Compounded: False", "    Allocation: Combined(S.Equity)",
    ]))
    assert not [n for n in notes if n.level == "error"], notes
    strategy = config["strategies"][0]
    assert strategy["realtest_compounded"] is False
    assert strategy["realtest_drawdown_compounded"] is True
    assert strategy.get("allocation_basis") != "start"
