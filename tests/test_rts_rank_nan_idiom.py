"""`#Rank IF(Cond, x, NaN)` leaves symbols outside Cond unranked (B27 S4, an idiom, no new syntax).

The S0 probe made permanent on a small synthetic panel. Symbols outside the pool get NaN, so they are never
ranked or traded; the other ranks still run 1..n. The Python loop, Numba and Rust cores give the same trades,
including on days where fewer than k symbols qualify. `test_rank_nan_vs_minus_one` shows where the common `-1`
fake score differs: only when fewer than k symbols qualify can excluded symbols reach the top k.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import photontest.engine.core.bridge as bridge
from photontest.engine.core import program as prog
from photontest.realtest_execution import run_rts
from photontest.rts_check import check_rts

DATES = pd.bdate_range("2024-01-02", periods=160)
SYMBOLS = [f"S{i:02d}" for i in range(12)]
THIN = slice(60, 100)  # only S00..S02 can be eligible: a pool smaller than k = 5
K = 5

CORES = {
    "python": {"core": "python", "bar_core": "off"},
    "numba": {"core": "python", "bar_core": "auto"},
    "rust": {"core": "rust"},
}

SETTINGS = """Settings:
    DataFile: panel.parquet
    AccountSize: 1000000
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily
"""

IDIOM = SETTINGS + """
Data:
    Ret1: ROC(C, 1)
    PoolRank: #Rank IF(INSP > 0, MA(C * V, 20), NaN)
    Pick: #Rank IF(INSP > 0 and PoolRank <= 5, Ret1, NaN)

Strategy: P
    Side: Long
    QtyType: Percent
    Quantity: 1
    MaxPositions: 40
    EntrySetup: Pick = 1
    ExitRule: BarsHeld >= 1
"""


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    frames = []
    for k, symbol in enumerate(SYMBOLS):
        close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, len(DATES))))
        open_ = close * (1 + rng.normal(0, 0.005, len(DATES)))
        frames.append(pd.DataFrame({
            "date": DATES, "symbol": symbol, "open": open_, "high": np.maximum(open_, close) * 1.01,
            "low": np.minimum(open_, close) * 0.99, "close": close,
            "volume": rng.uniform(1e5, 1e6, len(DATES)) * (1 + k / 10),
            "INSP": (rng.uniform(size=len(DATES)) < 0.6).astype(float)}))
    panel = pd.concat(frames, ignore_index=True)
    thin = panel.date.isin(DATES[THIN])
    small = panel.symbol.isin(SYMBOLS[:3])
    panel.loc[thin & ~small, "INSP"] = 0.0
    panel.loc[thin & small, "INSP"] = 1.0
    # S11 lists late: no bars before day 80.
    return panel[~((panel.symbol == "S11") & (panel.date < DATES[80]))].reset_index(drop=True)


@pytest.fixture(scope="module")
def workdir(tmp_path_factory) -> tuple[Path, pd.DataFrame]:
    d = tmp_path_factory.mktemp("rank_nan")
    panel = _panel()
    panel.to_parquet(d / "panel.parquet", index=False)
    return d, panel


def _problems(script: Path) -> list:
    """-check clean: no errors or warnings (info notes such as 'setting applied' are fine)."""
    return [d for d in check_rts(script) if d.severity in ("error", "warning")]


def _wide(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    return panel.pivot(index="date", columns="symbol", values=col)


def _rank(values: pd.DataFrame) -> pd.DataFrame:
    """RealTest-mode #Rank: 1 is the highest, ties by symbol order, NaN stays unranked."""
    return values.rank(axis=1, ascending=False, method="first")


def _signals(res) -> set[tuple[pd.Timestamp, str]]:
    """(signal date, symbol) of every trade; entries fill at the next open."""
    bar_dates = pd.DatetimeIndex(pd.to_datetime(res.results[0]["bar_dates"])).normalize()
    pos = {d: i for i, d in enumerate(DATES)}
    return {(DATES[pos[bar_dates[int(t["entry_date"])]] - 1], t["symbol"]) for t in _trades(res)}


def _trades(res) -> list[dict]:
    return [t for r in res.results if r.get("strategy_name") != "PORTFOLIO" for t in r.get("trades") or []]


def _run(script: Path, core: str, monkeypatch):
    seen: list[tuple[str, list[str]]] = []
    real = bridge.run_core

    def recorded(loc, begin, stop):
        reasons = prog.census(loc)
        out = real(loc, begin, stop)
        seen.append((out[1], reasons))
        return out

    monkeypatch.setattr(bridge, "run_core", recorded)
    res = run_rts(script, engine_options=CORES[core])
    if core == "numba":
        assert seen and all(path == "core" and not reasons for path, reasons in seen), seen
    if core == "rust":
        assert res.core_path == "rust", res.core_fallback
    return res


@pytest.fixture(scope="module")
def python_trades(workdir):
    d, _ = workdir
    script = d / "idiom.rts"
    script.write_text(IDIOM)
    return [tuple(sorted((k, repr(v)) for k, v in t.items())) for t in _trades(
        run_rts(script, engine_options=CORES["python"]))]


@pytest.mark.parametrize("core", list(CORES))
def test_rank_nan_idiom(core, workdir, python_trades, monkeypatch):
    d, panel = workdir
    script = d / "idiom.rts"
    script.write_text(IDIOM)
    assert _problems(script) == []

    res = _run(script, core, monkeypatch)
    trades = _trades(res)
    assert [tuple(sorted((k, repr(v)) for k, v in t.items())) for t in trades] == python_trades

    insp = _wide(panel, "INSP")
    pool = _rank((_wide(panel, "close") * _wide(panel, "volume")).rolling(20, min_periods=20).mean().where(insp > 0))
    ret1 = _wide(panel, "close").pct_change(fill_method=None) * 100
    pick = _rank(ret1.where((insp > 0) & (pool <= K)))
    expected = {(day, s) for (day, s), v in pick.stack().items() if v == 1}
    excluded = {(day, s) for (day, s), v in insp.stack().items() if not v > 0}

    signals = _signals(res)
    assert signals and signals <= expected
    assert not signals & excluded
    thin = {day for day, _ in signals if DATES[THIN.start] <= day < DATES[THIN.stop]}
    assert thin, "the fewer-than-k pool must still fill"
    # Pool ranks on thin days are exactly 1..3 (the three eligible symbols), the rest unranked.
    thin_pool = pool.loc[DATES[THIN][20:]]
    assert (thin_pool.notna().sum(axis=1) == 3).all()
    assert (thin_pool.max(axis=1) == 3).all()


def test_rank_nan_vs_minus_one(workdir):
    """The `-1` fake score ranks excluded symbols after the others: same trades while at least k qualify,
    excluded symbols can be traded only on days with fewer than k. k = 8 here, so on the thin days (3 eligible,
    9 excluded) the tied excluded symbols land inside the top k whether ties share their average rank or go by
    symbol order."""
    k = 8
    d, panel = workdir
    body = f"""
Strategy: P
    Side: Long
    QtyType: Percent
    Quantity: 1
    MaxPositions: 40
    EntrySetup: Rk <= {k}
    ExitRule: BarsHeld >= 1
"""
    runs = {}
    for name, fill in (("nan", "NaN"), ("minus_one", "-1")):
        script = d / f"vs_{name}.rts"
        script.write_text(SETTINGS + f"\nData:\n    Rk: #Rank IF(INSP > 0, C, {fill})\n" + body)
        assert _problems(script) == []
        runs[name] = _signals(run_rts(script, engine_options=CORES["python"]))

    insp = _wide(panel, "INSP")
    eligible = (insp > 0).sum(axis=1)
    excluded = {(day, s) for (day, s), v in insp.stack().items() if not v > 0}
    thin_days = set(eligible.index[eligible < k])
    assert thin_days, "the fixture needs days with fewer than k eligible symbols"

    assert not runs["nan"] & excluded
    extra = runs["minus_one"] - runs["nan"]
    assert extra and extra <= excluded
    assert {day for day, _ in extra} <= thin_days
    assert {day for day, _ in extra} & set(DATES[THIN])
    # Wherever at least k symbols qualify, the two forms trade the same.
    same = lambda sig: {x for x in sig if x[0] not in thin_days}
    assert same(runs["nan"]) == same(runs["minus_one"])
    assert runs["nan"] - runs["minus_one"] == set()
