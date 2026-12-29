"""W18 script memory on the Rust core: ValueWhen, BarsSince(cond), HighestSince/LowestSince, the windowed
BarsSince/WhenTrue/SumSince in static formulas, and AtEntry (spec RUST_CORE_SEMANTICS.md 5.1).

Every function reads its inputs on the symbol's own bars up to the formula bar only. The look-ahead tests change every
bar after a cut and check that no value (or trade) up to the cut moves. The Python engine refuses each new form with
"<name> needs the Rust core".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

N = np.nan
ROWS = 120


def _panel(seed=4, rows=ROWS, cut=None, cut_seed=99):
    """Hourly bars of three symbols: A complete, B with holes, C listed late. After row `cut` every bar is redrawn."""
    rng = np.random.default_rng(seed)
    later = np.random.default_rng(cut_seed)
    dates = pd.date_range("2025-01-06", periods=rows, freq="h")
    frames = []
    for symbol, start, holes in (("A", 0, ()), ("B", 0, (17, 18, 40, 41, 42, 77)), ("C", 23, ())):
        steps = rng.normal(0, 0.015, rows)
        if cut is not None:
            steps[cut + 1:] = later.normal(0, 0.03, rows - cut - 1)
        c = 100 * np.exp(np.cumsum(steps))
        o = np.r_[c[0], c[:-1]]
        h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, rows)))
        low = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, rows)))
        f = pd.DataFrame({"date": dates, "symbol": symbol, "O": o, "H": h, "L": low, "C": c, "V": 1e6})
        keep = [r for r in range(rows) if r >= start and r not in holes]
        frames.append(f.iloc[keep])
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


LIB = {"up": "C > O", "big": "H - L > 0.012 * C", "start": "up and not up[1]"}
OPTS = {"timeframe": "1h", "time_index_guard": "off", "data_validation_mode": "off", "library": LIB,
        "allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True,
        "working_orders_mode": "creation_time"}


def _columns(texts, frame):
    """The Rust core's column of each formula (a Library item), (rows x symbols) on the union calendar."""
    from photontest.engine.rust import spec as rust_spec
    from photontest.engine.rust.lower import lower

    library = dict(LIB)
    names = [f"probe_{i}" for i in range(len(texts))]
    library.update(zip(names, texts))
    strategies = [AdvancedStrategy(name=f"s{i}", side="long", entry_setup=f"IsNaN({n})", exit_rule="0")
                  for i, n in enumerate(names)]
    program = lower(strategies, library, base_timeframe="1h", options={**OPTS, "library": library},
                    producer_plan=False)
    assert not program.refusals, dict(program.refusals)
    dates = frame.index.get_level_values("date").unique().sort_values()
    symbols = sorted(frame.index.get_level_values("symbol").unique())
    dense = {f: frame[f].unstack("symbol").reindex(index=dates, columns=symbols) for f in "OHLCV"}
    fields = [np.ascontiguousarray(dense[f].to_numpy(np.float64).T).ravel() for f in "OHLCV"]
    rows = len(dates)
    offsets = np.arange(len(symbols) + 1, dtype=np.int64) * rows
    t = np.tile(dates.as_unit("ns").asi8 // 1_000_000, len(symbols))
    nodes = [program.nodes[table["entry_setup"]].args[0] for table in program.strategies]
    rust_spec._CORE_CALLED = True
    out = core.evaluate(program.to_json(), nodes, offsets, t, *fields, 3_600_000, symbol_names=symbols,
                        extra_columns={})
    return [np.asarray(col).reshape(len(symbols), rows).T for col in out], dense


# numpy references over each symbol's own bars (a row without a bar has no value)

def _own(dense, j):
    return np.flatnonzero(np.isfinite(dense["C"].to_numpy()[:, j]))


def _ref(kind, dense, cond, x=None, n=1):
    rows, cols = cond.shape
    out = np.full((rows, cols), N)
    for j in range(cols):
        trues, best, last = [], N, None
        for k, r in enumerate(_own(dense, j)):
            c = cond[r, j]
            if np.isfinite(c) and c != 0:
                trues.append((k, r))
                best, last = N, k
            if kind == "valuewhen":
                out[r, j] = x[trues[-n][1], j] if len(trues) >= n else N
            elif kind == "barssince":
                out[r, j] = k - trues[-1][0] if trues else N
            elif kind in {"highestsince", "lowestsince"}:
                v = x[r, j]
                if last is not None and np.isfinite(v):
                    best = v if np.isnan(best) else (max(best, v) if kind == "highestsince" else min(best, v))
                out[r, j] = best if last is not None else N
    return out


def _same(a, b):
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[np.isfinite(a)], b[np.isfinite(b)], rtol=0, atol=1e-12)


def _mats(dense):
    c, o, h, low = (dense[f].to_numpy() for f in "COHL")
    up = np.where(np.isfinite(c), (c > o).astype(float), N)
    prev = np.full_like(up, N)
    for j in range(up.shape[1]):
        own = np.flatnonzero(np.isfinite(c[:, j]))
        prev[own[1:], j] = up[own[:-1], j]
    start = np.where(np.isfinite(up) & np.isfinite(prev), ((up == 1) & (prev == 0)).astype(float), N)
    return c, h, low, up, start


def test_values_match_the_reference_on_own_bars():
    cols, dense = _columns(["ValueWhen(start, C)", "ValueWhen(up, L, 3)", "BarsSince(start)", "SinceTrue(up)",
                            "HighestSince(start, H)", "LowestSince(start, L)"], _panel())
    c, h, low, up, start = _mats(dense)
    assert _same(cols[0], _ref("valuewhen", dense, start, c))
    assert _same(cols[1], _ref("valuewhen", dense, up, low, 3))
    assert _same(cols[2], _ref("barssince", dense, start))
    assert _same(cols[3], _ref("barssince", dense, up))
    assert _same(cols[4], _ref("highestsince", dense, start, h))
    assert _same(cols[5], _ref("lowestsince", dense, start, low))
    # before the first true bar: missing; the holes of B have no value
    assert np.isnan(cols[2][0]).all()
    assert np.isnan(cols[0][17:19, 1]).all()


def test_windowed_helpers_are_static_columns_with_their_exit_kernel():
    """BarsSince(cond, n), WhenTrue(cond, x, n), SumSince(cond, x, n) outside a position formula: the same kernel
    as eval_scalar's (window.rs `at`): -1 / missing when the window holds no true bar; any static source."""
    cols, dense = _columns(["BarsSince(up, 4)", "WhenTrue(up, C, 5)", "SumSince(up, C - O, 6)",
                            "BarsSince(C > O and H - L > 0, 4)"], _panel())
    c, _, _, up, _ = _mats(dense)
    o = dense["O"].to_numpy()
    for j in range(c.shape[1]):
        own = _own(dense, j)
        for k, r in enumerate(own):
            window = own[max(0, k - 3):k + 1]
            hits = [w for w in window if up[w, j] == 1]
            assert cols[0][r, j] == (k - list(own).index(hits[-1]) if hits else -1)
            assert cols[3][r, j] == cols[0][r, j]
            window5 = own[max(0, k - 4):k + 1]
            hits5 = [w for w in window5 if up[w, j] == 1]
            assert (cols[1][r, j] == c[hits5[-1], j]) if hits5 else np.isnan(cols[1][r, j])
            window6 = own[max(0, k - 5):k + 1]
            hits6 = [w for w in window6 if up[w, j] == 1]
            if hits6:
                seg = [w for w in window6 if w >= hits6[-1]]
                assert np.isclose(cols[2][r, j], sum(c[w, j] - o[w, j] for w in seg), rtol=0, atol=1e-9)
            else:
                assert np.isnan(cols[2][r, j])


LOOKAHEAD_FORMULAS = ["ValueWhen(start, C)", "ValueWhen(up, L, 2)", "BarsSince(start)", "BarsSince(up, 6)",
                      "WhenTrue(up, C, 6)", "SumSince(up, C, 6)", "HighestSince(start, H)", "LowestSince(start, L)"]


@pytest.mark.parametrize("cut", [30, 64, 95])
def test_no_column_reads_after_the_formula_bar(cut):
    before, _ = _columns(LOOKAHEAD_FORMULAS, _panel())
    after, dense = _columns(LOOKAHEAD_FORMULAS, _panel(cut=cut))
    assert not np.allclose(dense["C"].to_numpy()[cut + 1:, 0], _panel()["C"].unstack().to_numpy()[cut + 1:, 0])
    for text, a, b in zip(LOOKAHEAD_FORMULAS, before, after):
        assert _same(a[:cut + 1], b[:cut + 1]), text


# engine runs (rust_only)

def _run(strategies, frame, **options):
    out = run_backtest(strategies, frame.copy(), 100_000.0, {**OPTS, "core": "rust_only", **options})
    out = out[-1] if isinstance(out, list) else out
    assert out["core_path"] == "rust"
    return out["trades"]


def _strategy(name="x", **kw):
    kw.setdefault("qty_type", "shares")
    kw.setdefault("quantity", 10.0)
    kw.setdefault("exit_rule", "BarsHeld >= 5")
    return AdvancedStrategy(name=name, side=kw.pop("side", "long"), symbols=["A", "B", "C"],
                            entry_setup=kw.pop("setup", "up"), **kw)


ENTRY_FORMS = [
    dict(setup="BarsSince(start) % 4 == 0 and BarsSince(start) < 24 and up"),
    dict(setup="up and NoNaN(BarsSinceExit, 99) >= 3"),
    dict(setup="(start or up) and NoNaN(BarsSinceEntry, 99) > BarsSince(start)"),
    dict(setup="start", entry_limit="ValueWhen(start, C - 0.5 * (H - L))"),
    dict(setup="BarsSince(up, 8) == 2", quantity_expr="10 + BarsSince(start)"),
    dict(setup="C < WhenTrue(up, C, 6) and SumSince(up, C - O, 6) > 0"),
    dict(setup="up", setup_skip="C < LowestSince(start, L) * 1.01"),
    dict(setup="up", entry_stop="HighestSince(start, H)"),
    dict(setup="start", exit_rule="C > AtEntry(ValueWhen(start, C)) * 1.01 or BarsHeld >= 12"),
    dict(setup="start", exit_stop="AtEntry(LowestSince(start, L)) * 0.99", exit_rule="BarsHeld >= 12"),
]


def _key(trade):
    return (trade["symbol"], trade["entry_date"], trade["exit_date"], round(trade["entry_price"], 9),
            round(trade["exit_price"], 9))


@pytest.mark.parametrize("form", range(len(ENTRY_FORMS)))
def test_entry_and_exit_forms_run_and_never_look_ahead(form):
    build = lambda: [_strategy(**ENTRY_FORMS[form])]  # noqa: E731
    base = _run(build(), _panel())
    assert base, "the form never traded"
    cut = 70  # trade dates are rows of the union calendar
    moved = _run(build(), _panel(cut=cut))
    done = lambda trades: sorted(_key(t) for t in trades if t["exit_date"] <= cut)  # noqa: E731
    assert done(base) and done(base) == done(moved)
    assert sorted(map(_key, base)) != sorted(map(_key, moved)), "the change after the cut moved nothing"


def test_atentry_reads_the_decision_bar_per_position():
    """NextOpen entries decided at bar t: AtEntry(C) is the close of t; each symbol's position keeps its own."""
    frame = _panel()
    trades = _run([_strategy(setup="start", entry_time="next_open", exit_time="next_open",
                             exit_rule="C > AtEntry(C) * 1.004 or BarsHeld >= 30")], frame)
    close = frame["C"].unstack("symbol")
    checked = 0
    for t in trades:
        col = close[t["symbol"]].reset_index(drop=True).dropna()  # own bars, labelled by calendar row
        rows = list(col.index)
        fill = rows.index(t["entry_date"])
        decided = col.iloc[fill - 1]
        if t["exit_date"] not in rows or t["exit_kind"] == "eod":
            continue
        exit_at = rows.index(t["exit_date"])
        # the exit is decided at the first close from the fill on above the decision close (or the time stop)
        above = np.flatnonzero(col.iloc[fill:].to_numpy() > decided * 1.004)
        if above.size and above[0] < 29:
            assert exit_at == fill + above[0] + 1, t
            checked += 1
    assert checked > 5


@pytest.mark.parametrize("bad, reason", [
    (dict(setup="AtEntry(C) > 0"), "AtEntry"),
    (dict(setup="up", allow_pyramid=True, max_pyramid=2, exit_rule="C > AtEntry(C)"), "AtEntry"),
    (dict(setup="ValueWhen(up, C, BarNum % 3 + 1) > 0"), "ValueWhen"),
    (dict(setup="ValueWhen(up, C, 0) > 0"), "ValueWhen"),
    (dict(setup="up", exit_rule="C > AtEntry(BarsHeld)"), "AtEntry"),
])
def test_unsupported_forms_are_refused_by_name(bad, reason):
    from photontest.engine.rust.dispatch import RustFallbackRefused

    with pytest.raises((RustFallbackRefused, ValueError)) as info:
        _run([_strategy(**bad)], _panel())
    assert reason in str(info.value)


@pytest.mark.parametrize("bar_core", ["off", None])
@pytest.mark.parametrize("form, name", [
    (dict(setup="ValueWhen(start, C) > 0"), "ValueWhen"),
    (dict(setup="BarsSince(start) == 1"), "BarsSince"),
    (dict(setup="up", exit_rule="BarsSince(start) == 3 and BarsHeld > 1"), "BarsSince"),
    (dict(setup="HighestSince(start, H) > C"), "HighestSince"),
    (dict(setup="LowestSince(start, L) < C"), "LowestSince"),
    (dict(setup="up", exit_rule="C > AtEntry(C) and BarsHeld > 0"), "AtEntry"),
    (dict(setup="BarsSince(up, 8) == 2"), "BarsSince"),
    (dict(setup="C > WhenTrue(up, C, 6)"), "WhenTrue"),
])
def test_python_engine_refuses_with_one_clear_reason(form, name, bar_core):
    options = {**OPTS, "core": "python"}
    if bar_core:
        options["bar_core"] = bar_core
    with pytest.raises(Exception) as info:
        run_backtest([_strategy(**form)], _panel(), 100_000.0, options)
    assert f"{name} needs the Rust core" in str(info.value), str(info.value)


def test_windowed_helpers_in_position_formulas_still_run_on_python():
    """Today's behaviour: BarsSince(cond, n) in a formula that reads the position runs on both cores."""
    build = lambda: [_strategy(setup="up", exit_rule="BarsSince(up, 10) == 3 and BarsHeld > 1")]  # noqa: E731
    rust = _run(build(), _panel())
    python = run_backtest(build(), _panel(), 100_000.0, {**OPTS, "core": "python"})
    python = python[-1] if isinstance(python, list) else python
    assert sorted(map(_key, rust)) == sorted(map(_key, python["trades"]))


# ---------------------------------------------------------------- RTS: base-clock Data items

RTS = """Import:
    DataSource: CSV
    CSVFile: {csv}
    CSVFields: Date, Time, Symbol, Open, High, Low, Close, Volume
    BarSize: Hourly
    BarTimes: Start
    SaveAs: memory.rtd

Settings:
    DataFile: memory.rtd
    BarSize: Hourly
    AccountSize: 100000

{items}

Strategy: T0
    Side: Long
    Session: utc
    Quantity: 10
    QtyType: Percent
    MaxPositions: 3
    EntrySetup: Age < 3 and Shares = 0
    EntryLimit: Lvl
    ExitRule: C > AtEntry(C) or BarsHeld >= 6
    ExitTime: NextOpen

Sessions:
    utc: 0:00 - 24:00
"""
DATA_ITEMS = """Data:
    BarSize: Hourly
    Up: C > O
    Start: Up and not NoNaN(Up[1], 0)
    Wilder: IIF(IsNaN(Wilder[1]), H - L, Wilder[1] + (H - L - Wilder[1]) / 5)
{memory}"""
MEMORY = """    Age: BarsSince(Start)
    Lvl: ValueWhen(Start, C - Wilder) + 0 * HighestSince(Start, H) + 0 * LowestSince(Start, L)
"""


def _rts(tmp_path, items, name, exit_rule=None):
    from photontest.realtest_execution import run_rts

    frame = _panel(rows=400).reset_index()
    csv = tmp_path / "bars.csv"
    if not csv.exists():
        pd.DataFrame({"Date": frame.date.dt.strftime("%Y-%m-%d"), "Time": frame.date.dt.strftime("%H:%M"),
                      "Symbol": frame.symbol, "Open": frame.O, "High": frame.H, "Low": frame.L, "Close": frame.C,
                      "Volume": frame.V}).to_csv(csv, index=False)
    path = tmp_path / f"{name}.rts"
    text = RTS if exit_rule is None else RTS.replace("C > AtEntry(C) or BarsHeld >= 6", exit_rule)
    path.write_text(text.format(csv=csv, items=items))
    return run_rts(path, engine_options={"core": "rust_only"}, output_dir=tmp_path / name)


def _rts_trades(result):
    return sorted((t["symbol"], t["entry_date"], t["exit_date"], round(t["entry_price"], 9), round(t["exit_price"], 9))
                  for row in result.results for t in row.get("trades") or [])


def test_script_memory_in_a_base_clock_data_item_equals_the_library_item(tmp_path):
    """A base-clock Data item (and a Library item that reads one, which the producer plan lowers as a request) is
    the same per-symbol column as a Library item."""
    in_data = _rts(tmp_path, DATA_ITEMS.format(memory=MEMORY), "data")
    in_library = _rts(tmp_path, DATA_ITEMS.format(memory="") + "\nLibrary:\n" + MEMORY, "library")
    assert in_data.core_path == in_library.core_path == "rust"
    trades = _rts_trades(in_data)
    assert len(trades) > 10 and trades == _rts_trades(in_library)


@pytest.mark.parametrize("items, reason, exit_rule", [
    ("Data:\n    BarSize: Daily\n    Up: C > O\n    DLvl: ValueWhen(Up, C)\n\nLibrary:\n    Age: 0\n    Lvl: Extern(~Daily, DLvl)\n",
     "ValueWhen on a strategy or Data clock other than the test clock", None),
    # the authored form: AtEntry only written in an exit field (a Data or Library item can be cached or inlined
    # across fields and strategies by the producer plan)
    (DATA_ITEMS.format(memory="    Age: 0\n    Lvl: C\n    Frozen: AtEntry(C)\n"),
     "AtEntry inside a Library or Data item", "C > Frozen"),
    (DATA_ITEMS.format(memory="    Age: 0\n    Lvl: C\n") + "\nLibrary:\n    Frozen: AtEntry(C)\n",
     "AtEntry inside a Library or Data item", "C > Frozen"),
])
def test_script_memory_on_another_clock_or_atentry_in_data_is_refused(tmp_path, items, reason, exit_rule):
    with pytest.raises(Exception) as info:
        _rts(tmp_path, items, "bad", exit_rule)
    assert reason in str(info.value), str(info.value)


# ---------------------------------------------------------------- review fixes (2026-11-27)

def _late_padded(hole=None):
    """Symbol L listed late with an explicit missing first row ([NaN, 100, 100, ...]); `hole`: one more missing bar."""
    frame = _panel(rows=60).reset_index()
    rows = frame[frame.symbol == "A"].copy()
    rows["symbol"] = "L"
    rows.loc[rows.index[0], ["O", "H", "L", "C"]] = np.nan
    if hole is not None:
        rows.loc[rows.index[hole], ["O", "H", "L", "C"]] = np.nan
    out = pd.concat([frame, rows]).set_index(["date", "symbol"]).sort_index()
    out.attrs.update(timeframe="1h", bar_label="end")
    return out


def test_a_padded_row_is_never_a_bar_so_a_later_hole_changes_nothing():
    """Review P1: BarsSince(IsNaN(C)) on a late lister counted the explicit missing first row on the fast path, and a
    later missing bar (which builds the own-bar index) removed that earlier signal. W18 functions count own bars
    on every path."""
    texts = ["BarsSince(IsNaN(C))", "ValueWhen(IsNaN(C) or up, C)", "HighestSince(IsNaN(C) or up, H)",
             "BarsSince(IsNaN(C)[1])", "ValueWhen(IsNaN(C)[2] or up, C)"]  # fix check: a lag inside the call too
    plain, dense = _columns(texts, _late_padded())
    holed, _ = _columns(texts, _late_padded(hole=5))
    j = list(dense["C"].columns).index("L")
    assert np.isnan(plain[0][:, j]).all()  # a missing close is no bar, so IsNaN(C) is never true on one
    assert np.isnan(plain[3][:, j]).all()  # the lag counts own bars: the padded row is no earlier bar
    for a, b in zip(plain, holed):
        assert _same(a[:5, j], b[:5, j])
    build = lambda: [AdvancedStrategy(name="p", side="long", symbols=["L"], entry_setup="BarsSince(IsNaN(C)) = 1",  # noqa: E731
                                      exit_rule="BarsHeld >= 2", qty_type="shares", quantity=1.0)]
    early = lambda trades: sorted(_key(t) for t in trades if t["entry_date"] < 5)  # noqa: E731
    assert early(_run(build(), _late_padded())) == early(_run(build(), _late_padded(hole=5)))


def test_bars_since_exit_and_entry_count_own_bars_from_the_fill_bar():
    """BarsSinceExit: own bars since the strategy's last exit fill on the symbol (0 on the fill bar); missing before
    the first. A NextOpen entry decided at bar d fills at d+1, so `>= 3` leaves at least 3 own bars between the exit
    fill and the next entry decision. BarsSinceEntry > BarsSince(start): one fill per start."""
    frame = _panel()
    own = {s: list(frame["C"].unstack("symbol")[s].reset_index(drop=True).dropna().index) for s in "ABC"}
    flat = "NoNaN(BarsSinceExit, 99) <= NoNaN(BarsSinceEntry, 99)"  # flat at the formula bar: no entry after the exit
    gap = _run([_strategy(setup=f"up and NoNaN(BarsSinceExit, 99) >= 3 and {flat}", entry_time="next_open",
                          exit_time="next_open", exit_rule="BarsHeld >= 2")], frame)
    tight = 0
    for symbol in "ABC":
        trades = sorted((t for t in gap if t["symbol"] == symbol), key=lambda t: t["entry_date"])
        rows = own[symbol]
        for before, after in zip(trades, trades[1:]):
            bars = rows.index(after["entry_date"]) - 1 - rows.index(before["exit_date"])  # decision bar - exit fill bar
            # the setup reads fills as of its formula bar (the bar before the fill): a decision while held sees the
            # exit before, and the flat term refuses it
            assert bars >= 3, (before, after)
            tight += bars == 3
    assert tight > 0, "the cooldown never bound"
    once = _run([_strategy(setup="(start or up) and NoNaN(BarsSinceEntry, 99) > BarsSince(start)",
                           entry_time="next_open", exit_time="next_open", exit_rule="BarsHeld >= 1")], frame)
    _, dense = _columns(["BarsSince(start)"], frame)
    seg = _columns(["BarsSince(start)"], frame)[0][0]
    for symbol in "ABC":
        j = list(dense["C"].columns).index(symbol)
        starts = [r - int(seg[r, j]) for r in (t["entry_date"] - 1 for t in once if t["symbol"] == symbol)
                  if np.isfinite(seg[r, j])]
        assert len(starts) == len(set(starts)), symbol  # at most one fill per start segment


def test_atentry_reads_the_decision_bar_across_a_missing_bar():
    """Pos.src and the formula bar are the symbol's local base rows, also when the symbol misses a bar
    between the entry decision and the exit (symbol B has holes at rows 17-18, 40-42, 77)."""
    frame = _panel()
    trades = _run([AdvancedStrategy(name="g", side="long", symbols=["B"], entry_setup="up", entry_time="next_open",
                                    exit_time="next_open", exit_rule="C > AtEntry(C) * 1.002 or BarsHeld >= 12",
                                    qty_type="shares", quantity=1.0, max_positions=1)], frame)
    col = frame["C"].unstack("symbol")["B"].reset_index(drop=True)
    rows = list(col.dropna().index)
    spanned = 0
    for t in trades:
        if t["exit_kind"] == "eod":
            continue
        fill, out = rows.index(t["entry_date"]), rows.index(t["exit_date"])
        decided = col[rows[fill - 1]]
        closes = col[rows[fill:out]].to_numpy()  # own closes from the fill bar to the exit decision bar
        first = np.flatnonzero(closes > decided * 1.002)
        expected = fill + (first[0] if first.size and first[0] < 11 else 11)
        assert out == expected + 1, t
        spanned += t["exit_date"] - t["entry_date"] > out - fill  # a calendar row without a bar inside the trade
    assert spanned > 0, "no trade spans a missing bar"


@pytest.mark.parametrize("build, reason", [
    (lambda: dict(position_mode="target", quantity_expr="0.5", setup="", exit_rule="C < AtEntry(C)"), "exit_rule"),
    (lambda: dict(setup="up", allow_pyramid=True, max_pyramid=2, exit_rule="BarsHeld > 3",
                  setup_skip="NoNaN(BarsSinceEntry, 9) < 2"), "BarsSinceEntry with pyramiding"),
    (lambda: dict(setup="Extern(@x, ValueWhen(up, C)) > 0"), "ValueWhen inside Extern"),
])
def test_review_forms_are_refused_by_name(build, reason):
    from photontest.engine.rust.dispatch import RustFallbackRefused

    with pytest.raises((RustFallbackRefused, ValueError)) as info:
        _run([_strategy(**build())], _panel())
    assert reason in str(info.value), str(info.value)


def test_atentry_in_orders_mode_is_refused_by_name():
    from photontest.engine.orders_mode import next_bar_orders
    from photontest.engine.rust.dispatch import RustFallbackRefused

    with pytest.raises((RustFallbackRefused, ValueError)) as info:
        with next_bar_orders():
            _run([_strategy(setup="up", exit_rule="C < AtEntry(C)")], _panel())
    assert "AtEntry in Orders mode" in str(info.value), str(info.value)


def test_a_quoted_call_name_keeps_the_float32_width():
    """Review: quoted text "ValueWhen(" no longer switches a formula's float32 arithmetic off (the check reads the
    lowered nodes, not the text)."""
    from photontest.engine.rust.lower import lower

    def ops(setup):
        program = lower([AdvancedStrategy(name="q", side="long", entry_setup=setup, exit_rule="0")], dict(LIB),
                        base_timeframe="1h", options={**OPTS, "library": dict(LIB)}, producer_plan=False)
        assert not program.refusals, dict(program.refusals)
        return [node.op for node in program.nodes]
    assert "round32" in ops('(C + O > C) and ("ValueWhen(" == "ValueWhen(")')
    assert "round32" in ops("(C + O > C)")


def test_a_windowed_setup_runs_beside_a_data_item(tmp_path):
    """Review: a producer request that wraps a strategy's own formula is not an authored Data item."""
    items = DATA_ITEMS.format(memory="    Age: 0\n    Lvl: C\n")
    script = RTS.replace("EntrySetup: Age < 3 and Shares = 0", "EntrySetup: BarsSince(C > O, 4) = 0 and Shares = 0")
    from photontest.realtest_execution import run_rts

    frame = _panel(rows=400).reset_index()
    csv = tmp_path / "bars.csv"
    pd.DataFrame({"Date": frame.date.dt.strftime("%Y-%m-%d"), "Time": frame.date.dt.strftime("%H:%M"),
                  "Symbol": frame.symbol, "Open": frame.O, "High": frame.H, "Low": frame.L, "Close": frame.C,
                  "Volume": frame.V}).to_csv(csv, index=False)
    path = tmp_path / "w.rts"
    path.write_text(script.format(csv=csv, items=items))
    result = run_rts(path, engine_options={"core": "rust_only"}, output_dir=tmp_path / "w")
    assert result.core_path == "rust" and _rts_trades(result)


def test_fill_memory_reads_as_of_the_formula_bar():
    """Fix check P1: a fill after the formula bar is not seen. A NextClose exit on the entry bar reads the decision
    bar before the entry fill, so `BarsSinceEntry = 0` closes one own bar later, never on the entry bar; a setup at
    the open does not see that open's exit (fix check P2 #3, by design: as of the formula bar)."""
    frame = _panel()
    own = {s: list(frame["C"].unstack("symbol")[s].reset_index(drop=True).dropna().index) for s in "ABC"}
    trades = _run([_strategy(setup="start", entry_time="next_open", exit_time="next_close",
                             exit_rule="NoNaN(BarsSinceEntry, 99) = 0 or BarsHeld >= 6")], frame)
    closed = [t for t in trades if t["exit_kind"] != "eod"]
    assert closed
    for t in closed:
        rows = own[t["symbol"]]
        assert rows.index(t["exit_date"]) == rows.index(t["entry_date"]) + 1, t
    held = _run([_strategy(setup="up and NoNaN(BarsSinceExit, 99) >= 3", entry_time="next_open",
                           exit_time="next_open", exit_rule="BarsHeld >= 2")], frame)
    same_open = 0
    for symbol in "ABC":
        ts = sorted((t for t in held if t["symbol"] == symbol), key=lambda t: t["entry_date"])
        same_open += sum(b["entry_date"] == a["exit_date"] for a, b in zip(ts, ts[1:]))
    assert same_open > 0, "a decision while held reads the exit before; only the flat term refuses it"


def test_a_volume_spill_remainder_is_the_latest_entry_fill():
    """Fix check P2 #4: a remainder filling into its position resets BarsSinceEntry to 0 on its fill bar."""
    frame = _panel()
    own = {s: list(frame["C"].unstack("symbol")[s].reset_index(drop=True).dropna().index) for s in "ABC"}
    trades = _run([_strategy(setup="start", entry_time="next_open", exit_time="next_open", quantity=10.0,
                             exit_rule="(BarsHeld >= 2 and NoNaN(BarsSinceEntry, 99) = 0) or BarsHeld >= 6")], frame,
                  volume_overflow="spill", max_volume_participation=6e-6)
    closed = [t for t in trades if t["exit_kind"] != "eod" and t["shares"] == 10.0]  # 6 shares, then the 4 left
    assert len(closed) > 5
    for t in closed:
        rows = own[t["symbol"]]
        # first fill at e, remainder at e+1 (age 0 there), the exit decided on it fills at the next open
        assert rows.index(t["exit_date"]) == rows.index(t["entry_date"]) + 2, t


@pytest.mark.parametrize("name", ["BarsSinceExit", "BarsSinceEntry"])
def test_a_users_column_or_library_item_of_that_name_keeps_its_meaning(name):
    """Fix check P2 #5 (additive rule): a data column or Library item named like the fill counters wins."""
    frame = _panel()
    frame[name] = 20.0
    with_column = _run([_strategy(setup=f"up and {name} > 10")], frame)
    plain = _run([_strategy(setup="up")], _panel())
    assert sorted(map(_key, with_column)) == sorted(map(_key, plain))
    library = {**LIB, name: "20"}
    pyramid = _run([_strategy(setup=f"up and {name} > 10", allow_pyramid=True, max_pyramid=2)], _panel(), library=library)
    assert pyramid  # no fill-memory refusal for the user's Library item


def test_target_mode_refuses_the_fill_counters_by_name():
    from photontest.engine.rust.dispatch import RustFallbackRefused

    with pytest.raises((RustFallbackRefused, ValueError)) as info:
        _run([_strategy(position_mode="target", setup="NoNaN(BarsSinceExit, 99) > 3")], _panel())
    assert "BarsSinceExit in entry_setup (target mode)" in str(info.value), str(info.value)
