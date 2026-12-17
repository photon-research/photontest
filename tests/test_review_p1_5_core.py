"""Review batch P1-5 (2026-11-03): the compiled-core cache stamp, pyramid adds after the same
bar's intrabar exits, the sign of resting short entries in the beta book, on-tick order
prices, the generated structs and the parity harness's early-stop report."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.driver_fill_math import round_order_price

ROOT = Path(__file__).resolve().parents[1]


# KER-00 -----------------------------------------------------------------------------------

def _core_sources() -> list[Path]:
    import photontest.engine.core as core

    here = Path(core.__file__).resolve().parent
    return [(here / name).resolve() for name in core._CORE_SOURCES]


@pytest.mark.parametrize("name", [
    "target_execution.py", "driver_fill_math.py", "codes.py", "types.py", "realtest_trade_aliases.py",
    "step_rounding.py", "expr_eval.py"])
def test_core_stamp_covers_compiled_helpers(name, monkeypatch, tmp_path) -> None:
    # An edit to a module compiled into the kernel (helpers or frozen constants) alone must
    # drop the kernel's cached machine code.
    from numba import config
    from numba.core.caching import _CacheLocator

    import photontest.engine.core as core
    from photontest.engine.core import kernel

    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    numba_dir = tmp_path / _CacheLocator.get_suitable_cache_subpath(kernel.__file__)
    core._drop_stale_kernel_cache()
    stale = numba_dir / "kernel.run_bars-old.py312.nbi"
    stale.write_text("compiled before the edit")
    edited = next(p for p in _core_sources() if p.name == name)
    original_stat = Path.stat

    def edited_stat(path, *args, **kwargs):
        value = original_stat(path, *args, **kwargs)
        if path == edited:
            return SimpleNamespace(st_mtime_ns=value.st_mtime_ns + 1, st_size=value.st_size)
        return value

    monkeypatch.setattr(Path, "stat", edited_stat)
    core._drop_stale_kernel_cache()
    assert not stale.exists()


# Imported by the stamped modules but only read by Python code (program building, clocks).
_PYTHON_ONLY = {"photontest/expr_ast.py", "photontest/dsl_field_contract.py",
                "photontest/engine/strategy_clock.py"}


def test_core_stamp_covers_every_module_the_kernel_imports() -> None:
    sources = {p.relative_to(ROOT).as_posix() for p in _core_sources()}
    missing = set()
    for rel in sorted(sources):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        package = rel.rsplit("/", 1)[0].replace("/", ".")
        for node in tree.body:  # module-level imports only; function-level ones run in Python
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    module = ".".join(package.split(".")[: len(package.split(".")) - node.level + 1]
                                      + ([module] if module else []))
                targets = [module] if node.module else [f"{module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            else:
                continue
            for target in targets:
                if not target.startswith("photontest"):
                    continue
                path = target.replace(".", "/") + ".py"
                if (ROOT / path).is_file() and path not in sources and path not in _PYTHON_ONLY:
                    missing.add(f"{rel} imports {path}")
    assert not missing, sorted(missing)


# DRV2-00 ----------------------------------------------------------------------------------

def _pyramid_run(bar_core: str, *, exit_limit=None, exit_stop=None, high=None, low=None, pyramid=1):
    class _S:
        pass

    s = _S()
    s.name = "p"
    s.side = "long"
    s.max_positions = 1
    s.qty_type = "shares"
    s.quantity = 100.0
    s.entry_setup = "entry"
    s.setup_score = "1"
    s.entry_limit = None
    s.entry_stop = None
    s.exit_rule = "0"
    s.exit_limit = exit_limit
    s.exit_stop = exit_stop
    s.allow_pyramid = pyramid > 0
    s.max_pyramid = pyramid
    d = 5
    C = np.full((d, 1), 100.0)
    H = C + 0.01
    L = C - 0.01
    if high is not None:
        H[2, 0] = high  # bar 2 touches the exit intraday and closes back at 100
    if low is not None:
        L[2, 0] = low
    entry = np.zeros((d, 1), dtype=bool)
    entry[0, 0] = True
    entry[2, 0] = True  # the setup fires again on bar 2: an add at bar 2's close
    mats = {"O": C.copy(), "H": H, "L": L, "C": C, "V": np.full((d, 1), 1e7),
            "is_in_universe": np.ones((d, 1), dtype=bool), "entry": entry}
    p = compile_portfolio([s], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e6)
    st = run_simulation(p, selector_mode="realtest", options={"liquidate_on_end": True, "bar_core": bar_core})
    assert st.core_path == ("core" if bar_core == "auto" else None)
    return st


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_pyramid_add_skipped_when_limit_touched_same_bar(bar_core) -> None:
    # The +5% limit (105) trades intraday on bar 2, before the add at bar 2's close (100):
    # only the first 100 shares exit, for +500, not 200 shares for +1000.
    st = _pyramid_run(bar_core, exit_limit="FillPrice*1.05", high=106.0)
    trades = list(st.trades[0])
    assert [(t["exit_date"], t["shares"], t["exit_price"], t["pnl"]) for t in trades] == [(2, 100.0, 105.0, 500.0)]
    assert float(st.equity_curves[-1, 0]) == 1_000_500.0
    assert int(st.pyramid_level[0, 0]) == 0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_pyramid_add_skipped_when_stop_touched_same_bar(bar_core) -> None:
    st = _pyramid_run(bar_core, exit_stop="FillPrice*0.95", low=94.0)
    trades = list(st.trades[0])
    assert [(t["exit_date"], t["shares"], t["exit_price"], t["pnl"]) for t in trades] == [(2, 100.0, 95.0, -500.0)]
    assert float(st.equity_curves[-1, 0]) == 999_500.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_pyramid_add_still_fills_when_no_exit_touched(bar_core) -> None:
    st = _pyramid_run(bar_core, exit_limit="FillPrice*1.05")
    trades = list(st.trades[0])
    assert [(t["exit_date"], t["shares"]) for t in trades] == [(4, 200.0)]


# DRV2-01 ----------------------------------------------------------------------------------

def _force(monkeypatch, bar_core: str) -> list:
    real = run_module.run_simulation
    states: list = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        states.append(state)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    return states


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_resting_short_counts_negative_beta(bar_core, monkeypatch) -> None:
    # A short sell limit at twice the price rests unfilled on AAA (beta 1, about -0.4 of the
    # account). It must count as short beta: a later long of about +0.3 beta on BBB then fits a
    # 0.5 net cap. Counted as +0.4 it blocked the long.
    days = pd.bdate_range("2025-01-06", periods=10)
    rows = [{"date": day, "symbol": sym, "O": 100.0, "H": 101.5, "L": 99.5, "C": 100.0 + 0.1 * k,
             "V": 1_000_000.0} for k, day in enumerate(days) for sym in ("AAA", "BBB", "SPY")]
    frame = pd.DataFrame(rows).set_index(["date", "symbol"])
    short = AdvancedStrategy(name="rest", symbols=["AAA"], side="short", entry_setup="True",
                             entry_limit="C * 2", exit_rule="False", max_positions=1,
                             qty_type="shares", quantity=400.0)
    long = AdvancedStrategy(name="long", symbols=["BBB"], side="long", entry_setup="BarNum >= 5",
                            exit_rule="False", max_positions=1, qty_type="shares", quantity=300.0)
    states = _force(monkeypatch, bar_core)
    run_module.run_backtest(
        [short, long], frame, 100_000.0,
        {"selector_mode": "realtest", "entry_order_days": 20,
         "beta_policy": {"benchmark": "SPY", "lookback": 4, "min_periods": 2,
                         "overrides": {"AAA": 1.0, "BBB": 1.0}, "max_net_beta_exposure": 0.5}})
    (st,) = states
    assert st.core_path == ("core" if bar_core == "auto" else None)
    assert not bool(st.active[0].any()) and bool(st.pend_entry[0].any())  # the short still rests
    assert float(st.shares[1].sum()) == 300.0


# DRV2-02 ----------------------------------------------------------------------------------

def test_on_tick_price_not_moved() -> None:
    # 1.00 .. 999.99, and a cent grid at 130,000 and 500,000 where the quotient's float step
    # is above 1e-9 ticks
    cents = np.concatenate([np.arange(100, 100_000), np.arange(13_000_000, 13_020_000),
                            np.arange(50_000_000, 50_010_000)]) / 100.0
    moved = 0
    for price in cents:
        for side in (1, -1):
            for kind in ("limit", "stop"):
                out = round_order_price(float(price), side, kind, price_round_step_ge1=0.01,
                                        price_round_step_lt1=0.0001)
                moved += abs(out - price) > 1e-9
    assert moved == 0
    assert round_order_price(1.13, 1, "limit", price_round_step_ge1=0.01, price_round_step_lt1=0.0) == pytest.approx(1.13)
    assert round_order_price(1.11, 1, "stop", price_round_step_ge1=0.01, price_round_step_lt1=0.0) == pytest.approx(1.11)
    assert round_order_price(10.2, 1, "limit", price_round_step_ge1=0.05, price_round_step_lt1=0.0) == pytest.approx(10.2)
    # off-tick prices still round in the conservative direction
    assert round_order_price(1.137, 1, "limit", price_round_step_ge1=0.01, price_round_step_lt1=0.0) == pytest.approx(1.13)
    assert round_order_price(1.131, 1, "stop", price_round_step_ge1=0.01, price_round_step_lt1=0.0) == pytest.approx(1.14)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_on_tick_entry_limit_fills_at_its_level(bar_core, monkeypatch) -> None:
    # A buy limit at 1.13 on a bar whose low is exactly 1.13 fills at 1.13; floored to 1.12 it
    # never filled.
    days = pd.bdate_range("2025-01-06", periods=6)
    bars = [(1.2, 1.2, 1.2, 1.2)] * 2 + [(1.2, 1.2, 1.13, 1.15)] + [(1.2, 1.2, 1.2, 1.2)] * 3
    frame = pd.DataFrame([{"date": day, "symbol": "AAA", "O": o, "H": h, "L": lo, "C": c, "V": 1e6}
                          for day, (o, h, lo, c) in zip(days, bars)]).set_index(["date", "symbol"])
    strategy = AdvancedStrategy(name="L", symbols=["AAA"], side="long", entry_setup="True",
                                entry_limit="1.13", exit_rule="False", qty_type="shares",
                                quantity=10, max_positions=1)
    states = _force(monkeypatch, bar_core)
    result = run_module.run_backtest(strategy, frame, 100_000.0,
                                     {"price_round_step_ge1": 0.01, "liquidate_on_end": True})
    assert [st.core_path for st in states] == (["core"] if bar_core == "auto" else [None])
    assert [tr["entry_price"] for tr in result["trades"]] == [pytest.approx(1.13)]


# KER-03 / KER-07 --------------------------------------------------------------------------

def test_structs_generated_in_sync() -> None:
    from photontest.engine.core import structs

    assert structs._generate() in inspect.getsource(structs)


def test_harness_reports_early_stop(monkeypatch) -> None:
    from photontest.engine.core import harness

    class _Runner:
        def __init__(self, P):
            pass

        def run(self, St, t0, t1):
            return St, (harness.L.ST_OK if (t0, t1) == (0, 10) else harness.L.ST_OK + 1)

    monkeypatch.setattr(harness, "Runner", _Runner)
    monkeypatch.setattr(harness, "prog_copy", lambda St: St)
    monkeypatch.setattr(harness, "project_kernel", lambda *a: {})
    P = SimpleNamespace(START=0, D=10, G=0)
    assert harness.rewind_check(P, object(), [(4, 6)]) == "split 4->6: run to 4 did not finish"
