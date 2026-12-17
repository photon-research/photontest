"""E9: ``IsStopLimitFill`` in Commission and Slippage formulas (a PhotonTest addition, not RealTest).

1 for a fill of a stop, limit or stop-limit order (entry or exit), 0 for a market fill (NextOpen, ThisClose,
market). The Python loop and the Numba bar core give the same value at every fill; the Rust core refuses a
formula that reads it (Python fallback). A data column ``cf`` that changes every bar shows which row each
fill's formula reads.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

import photontest.engine.core.bridge as bridge
from photontest.engine.core import program as prog
from photontest.engine.rust.dispatch import RustFallbackRefused
from photontest.realtest_execution import run_rts

SYMBOLS = ("AAA", "BBB", "CCC")
DATES = pd.bdate_range("2024-01-01", periods=80)

BOOK = """Settings:
    DataFile: {data}
    AccountSize: 1000000000
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Template: Base
    Side: Long
    Quantity: 100
    QtyType: Shares
    Commission: {commission}
    Slippage: {slippage}

Strategy: s_market_entry
    Using: Base
    EntrySetup: DayOfWeek = 1 or DayOfWeek = 3
    EntryTime: NextOpen
    ExitStop: C * 0.985
    ExitLimit: C * 1.015
    ExitRule: BarsHeld >= 3
    ExitTime: NextOpen

Strategy: s_price_entry
    Using: Base
    EntrySetup: DayOfWeek = 2 or DayOfWeek = 4
    EntryStop: C * 1.004
    ExitRule: BarsHeld >= 2
    ExitTime: NextOpen

Strategy: s_limit_entry
    Using: Base
    EntrySetup: DayOfWeek = 5 or DayOfWeek = 2
    EntryLimit: C * 0.996
    ExitStop: C * 0.98
    ExitRule: BarsHeld >= 2
    ExitTime: ThisClose
"""
# the fee encodes the fill kind, the side and the row the formula read (cf = 1000 * symbol + bar + 1)
CODED = "IsStopLimitFill * 1000000 + IsExit * 100000 + cf"


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    frames = []
    for k, symbol in enumerate(SYMBOLS):
        close = 40.0 * np.exp(np.cumsum(rng.normal(0, 0.02, len(DATES))))
        opens = close * np.exp(rng.normal(0, 0.01, len(DATES)))
        frames.append(pd.DataFrame({
            "date": DATES, "symbol": symbol, "O": opens, "C": close,
            "H": np.maximum(opens, close) * (1 + rng.uniform(0.001, 0.02, len(DATES))),
            "L": np.minimum(opens, close) * (1 - rng.uniform(0.001, 0.02, len(DATES))),
            "V": rng.uniform(1e6, 2e6, len(DATES)),
            "cf": 1000.0 * k + np.arange(len(DATES)) + 1.0}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _script(tmp_path, commission=CODED, slippage="0"):
    data = tmp_path / "panel.parquet"
    if not data.exists():
        _panel().to_parquet(data)
    script = tmp_path / f"book_{hashlib.md5((commission + slippage).encode()).hexdigest()[:8]}.rts"
    script.write_text(BOOK.format(data=data, commission=commission, slippage=slippage))
    return script


@pytest.fixture
def core_runs(monkeypatch):
    """(path, census) of every Numba core call, the census taken before the core runs."""
    seen: list[tuple[str, list[str]]] = []
    real = bridge.run_core

    def recorded(loc, begin, stop):
        reasons = prog.census(loc)
        out = real(loc, begin, stop)
        seen.append((out[1], reasons))
        return out

    monkeypatch.setattr(bridge, "run_core", recorded)
    return seen


def _run(script, core, **options):
    engine = {"loop": {"core": "python", "bar_core": "off"}, "numba": {"core": "python", "bar_core": "auto"}}[core]
    return run_rts(script, engine_options={**engine, "realtest_cost_semantics": False, **options})


def _fills(result) -> pd.DataFrame:
    rows = []
    for res in result.results:
        name = res.get("strategy_name")
        if name == "PORTFOLIO":
            continue
        for t in res["trades"]:
            for side in ("entry", "exit"):
                rows.append({"strategy": name, "symbol": t["symbol"], "side": side, "bar": int(t[f"{side}_date"]),
                             "kind": t[f"{side}_kind"], "price": float(t[f"{side}_price"]),
                             "fee": float(t[f"{side}_commission"])})
    return pd.DataFrame(rows).sort_values(["strategy", "symbol", "bar", "side"]).reset_index(drop=True)


def _decode(fills: pd.DataFrame) -> pd.DataFrame:
    fee = fills.fee.round().astype(np.int64)
    return fills.assign(stop_limit=fee // 1_000_000, is_exit=(fee % 1_000_000) // 100_000,
                        row=(fee % 1000) - 1)


def test_numba_equals_loop_exactly(tmp_path, core_runs):
    script = _script(tmp_path, slippage="IsStopLimitFill * 0.05 + IsExit * 0.01")
    loop = _fills(_run(script, "loop"))
    numba = _fills(_run(script, "numba"))
    assert core_runs and all(path == "core" and not reasons for path, reasons in core_runs), core_runs
    pd.testing.assert_frame_equal(loop, numba, check_exact=True)
    assert {"market", "stop", "limit"} <= set(loop.kind)


@pytest.mark.parametrize("core", ["loop", "numba"])
def test_value_and_row_per_fill_kind(tmp_path, core):
    """Commission reads each fill's order kind and the market data available at its fill."""
    fills = _decode(_fills(_run(_script(tmp_path), core)))
    stop_limit = fills.kind.isin(["stop", "limit"])
    assert stop_limit.any() and (~stop_limit).any()
    assert (fills.stop_limit == stop_limit.astype(int)).all()
    assert (fills.is_exit == (fills.side == "exit").astype(int)).all()
    exits = fills[fills.side == "exit"]
    next_open = exits[(exits.kind == "market") & (exits.strategy != "s_limit_entry")]
    this_close = exits[(exits.kind == "market") & (exits.strategy == "s_limit_entry")]
    intrabar = exits[exits.kind.isin(["stop", "limit"])]
    assert len(next_open) and len(this_close) and len(intrabar)
    assert (next_open.row == next_open.bar - 1).all()
    # A resting stop or limit may fill before its bar closes, so commission reads the preceding bar.
    assert (intrabar.row == intrabar.bar - 1).all()
    assert (this_close.row == this_close.bar).all()
    forced_close = exits[exits.kind == "eod"]
    assert len(forced_close)
    assert (forced_close.row == forced_close.bar).all()


@pytest.mark.parametrize("core", ["loop", "numba"])
def test_slippage_reads_fill_kind(tmp_path, core):
    """A Slippage formula reading IsStopLimitFill moves only the stop and limit fills."""
    base = _fills(_run(_script(tmp_path, commission="0"), core))
    slipped = _fills(_run(_script(tmp_path, commission="0", slippage="IsStopLimitFill * 0.05"), core))
    assert (base[["strategy", "symbol", "side", "bar", "kind"]] == slipped[["strategy", "symbol", "side", "bar", "kind"]]).all().all()
    moved = slipped.price - base.price
    stop_limit = base.kind.isin(["stop", "limit"])
    np.testing.assert_allclose(moved[stop_limit & (base.side == "entry")], 0.05, rtol=0, atol=1e-9)
    np.testing.assert_allclose(moved[stop_limit & (base.side == "exit")], -0.05, rtol=0, atol=1e-9)
    assert (moved[~stop_limit] == 0.0).all()


@pytest.mark.parametrize("field", ["commission", "slippage"])
def test_rust_refuses(tmp_path, field):
    script = _script(tmp_path, **{field: "IsStopLimitFill * 0.01"})
    with pytest.raises(RustFallbackRefused, match="IsStopLimitFill"):
        run_rts(script, engine_options={"core": "rust_only", "realtest_cost_semantics": False})


def test_other_fields_refuse_the_name(tmp_path):
    script = _script(tmp_path)
    text = script.read_text().replace("ExitRule: BarsHeld >= 3", "ExitRule: BarsHeld >= 3 or IsStopLimitFill > 0")
    script.write_text(text)
    with pytest.raises(Exception, match="(?i)isstoplimitfill|is_stop_limit_fill"):
        _run(script, "loop")


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_refused_with_min_free_cash_cap(bar_core):
    """A StatsGroup MinFreeCash cap prices orders before they fill, without a fill kind."""
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest

    df = _panel().rename(columns={"O": "open", "H": "high", "L": "low", "C": "close", "V": "volume"})
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="1", exit_rule="bars_held >= 2",
                                qty_type="shares", quantity=10, commission="IsStopLimitFill + 1")
    options = {"core": "python", "bar_core": bar_core, "fee_model": "commission", "selector_mode": "realtest",
               "allow_negative_free_cash": True,
               "stats_groups": {"g": {"strategies": ["S"], "min_free_cash": 0.0}}}
    with pytest.raises(ValueError, match="IsStopLimitFill is not supported with a StatsGroup MinFreeCash"):
        run_backtest([strategy], df, 100000.0, options)
