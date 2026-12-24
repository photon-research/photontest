"""Trade outcome labels (``TradeWon``, ``TradeRet``): the first pass, its labels and fits.

A trade target names a primary strategy. Before the Learn fits, the run backtests that primary alone (the first
pass, ``learn.prepass.primary_trades``) with the run's data and options, on the core the outer run is on, from the
first loaded bar to the test end, and puts each of its trades on the Learn grid by timestamp.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import photontest as pt
import photontest.learn.prepass as prepass
from photontest.engine.run import run_backtest
from photontest.learn import targets
from tests import learn_fixtures

RT = {"allocator_mode": "realtest"}


def _panel(days=160, symbols=5):
    return learn_fixtures.planted_edge(seed=3, days=days, symbols=symbols)


def _base(name="Base", **extra):
    # MA(C, 20) gives the primary its own warmup, so its result's bar dates start after the Learn panel's.
    return pt.AdvancedStrategy(name=name, side="long", exit_rule="bars_held >= 3", qty_type="percent", quantity=0.2,
                               **{"entry_setup": "C < O and C > MA(C, 20) * 0.9", "max_positions": 3, **extra})


def _other(name="Q", **extra):
    return pt.AdvancedStrategy(name=name, side="long", entry_setup="C > O", exit_rule="bars_held >= 2",
                               qty_type="percent", quantity=0.1, max_positions=2, **extra)


def _won(primary="Base", alias="Won"):
    return pt.Learn(f"TradeWon({primary})", ["C / O - 1"], alias=alias, model="logistic", retrain=20, window=60)


def _run(strategies, frame, options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_backtest(strategies, frame, 100_000.0, {**RT, **options})


def _first_passes(monkeypatch):
    """Each run's first passes (primary_trades results), and run_learn replaced by a stub (no labels yet): every
    Learn column is missing."""
    seen: list[dict] = []
    original = prepass.primary_trades

    def primary_trades(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append(out)
        return out

    def run_learn(specs, features, O, C, member, dates, symbols, *args, **kwargs):
        for first in (kwargs.get("trades") or {}).values():
            first["grid"] = (pd.DatetimeIndex(dates), list(symbols))
        return ({str(spec["alias"]): np.full(np.shape(C), np.nan) for spec in specs}, {"items": []}, [])

    monkeypatch.setattr(prepass, "primary_trades", primary_trades)
    monkeypatch.setattr(prepass, "run_learn", run_learn)
    return seen


def _one(result):
    return result[0] if isinstance(result, list) else result


def _episodes_on(result, dates):
    """(symbol, entry stamp, exit stamp, pnl) of each entry of a plain run, by its own bar dates."""
    from photontest.rts_variants import _entry_episodes

    own = pd.DatetimeIndex(result["bar_dates"])
    return [(t["symbol"], own[t["entry_date"]], own[t["exit_date"]], round(t["pnl"], 6))
            for t in _entry_episodes(result["trades"])]


def _episodes_of(first, panel):
    return [(panel.symbols[e["col"]], panel.dates[e["entry_row"]], panel.dates[e["exit_row"]], round(e["pnl"], 6))
            for e in first["episodes"]]


# ---------------------------------------------------------------- parsing


def test_trade_targets_parse_with_their_primary():
    won, ret = targets.parse_target("TradeWon(Base)"), targets.parse_target("traderet( MyBook )")
    assert (won.kind, won.binary, won.primary, won.variable, won.canonical) == (
        "trade_won", True, "Base", True, "TradeWon(Base)")
    assert (ret.kind, ret.binary, ret.primary, ret.canonical) == ("trade_ret", False, "MyBook", "TradeRet(MyBook)")
    for text in ("TradeWon(Base) > 0", "TradeWon(1)", "TradeRet(A, B)", "TradeWon(Base) and FwdRet(5) > 0"):
        with pytest.raises(ValueError, match="TradeWon|TradeRet"):
            targets.parse_target(text)


# ---------------------------------------------------------------- the first pass


@pytest.mark.parametrize("core", ["python", "rust"])
def test_the_first_pass_equals_a_plain_backtest_of_the_primary_alone(monkeypatch, core):
    panel = _panel()
    frame = panel.frame()
    seen = _first_passes(monkeypatch)
    result = _run([_base(), _other()], frame, {"learn": [_won()], "core": core})
    assert len(seen) == 1 and seen[0]["core"] == core and seen[0]["fallback"] is None
    stop = targets.test_end_stop(panel.dates, {})
    plain = _run([_base()], frame, {"core": core, "analysis_start": panel.dates[0].isoformat(),
                                    "analysis_end": panel.dates[stop - 1].isoformat(), "liquidate_on_end": True})
    expected = _episodes_on(_one(plain), panel.dates)
    assert len(expected) >= 10
    assert _episodes_of(seen[0], panel) == expected
    # The Strategy primary also trades in the main run, as written.
    rows = result if isinstance(result, list) else [result]
    assert any(t.get("strategy") == "Base" for row in rows for t in row["trades"])


def test_the_first_pass_runs_on_the_core_the_outer_run_is_on(monkeypatch):
    from photontest.engine.rust import dispatch

    frame = _panel().frame()
    seen = _first_passes(monkeypatch)
    # The outer run falls back before its fit (a refusal the glue checks first): its options still ask for Rust,
    # but the run is on Python, and so is the first pass.
    result = _run([_base(), _other()], frame, {"learn": [_won()], "core": "rust",
                                               "entry_order_price_requires_full_lookback": True})
    assert _one(result)["core_path"] == "python" and seen[-1]["core"] == "python" and seen[-1]["fallback"] is None

    # A primary that the Rust core cannot run alone sends the whole run, both passes, to Python (Codex M4 review:
    # the first pass fell back on its own while the outer run stayed on Rust); rust_only refuses.
    original = dispatch._refusal

    def refusal(strategies, options):
        names = [getattr(s, "name", "") for s in (strategies if isinstance(strategies, list) else [strategies])]
        return "forced for the test" if names == ["Base"] else original(strategies, options)

    monkeypatch.setattr(dispatch, "_refusal", refusal)
    result = _run([_base(), _other()], frame, {"learn": [_won()], "core": "rust"})
    assert _one(result)["core_path"] == "python"
    assert _one(result)["core_fallback"]["reason"] == "the first pass of the Learn primary 'Base': forced for the test"
    assert seen[-1]["core"] == "python" and seen[-1]["fallback"] is None
    with pytest.raises(dispatch.RustFallbackRefused, match="forced for the test"):
        _run([_base(), _other()], frame, {"learn": [_won()], "core": "rust_only"})


@pytest.mark.parametrize("rust, strict", [("rust", "rust_only"), ("Rust", "Rust_Only"), ("RUST", "RUST_ONLY")])
def test_a_primary_rust_cannot_run_moves_both_passes_to_python(rust, strict):
    """Codex's probe: EntryScore = OwnEquity is a valid Python primary that Rust refuses for runtime scoring. Its
    labels came from Python while the result said Rust. Codex final review: with ``core='Rust'`` the dispatcher
    accepted the spelling but the first pass did not, so it alone fell back to Python under a Rust result; every
    spelling the dispatcher accepts now runs both passes on one core."""
    from photontest.engine.rust.dispatch import RustFallbackRefused

    days = pd.bdate_range("2021-01-04", periods=90)
    closes = 100 + np.arange(len(days)) * 0.1
    frame = pd.DataFrame({"O": closes, "H": closes + 0.1, "L": closes - 0.1, "C": closes, "V": 100000.0},
                         index=pd.MultiIndex.from_product([days, ["A"]], names=["date", "symbol"]))
    base = pt.AdvancedStrategy(name="Base", side="long", quantity=1, qty_type="shares", entry_setup="BarNum % 4 = 2",
                               exit_rule="BarsHeld >= 1", entry_time="next_open", entry_score="OwnEquity")
    other = pt.AdvancedStrategy(name="Other", side="long", quantity=1, qty_type="shares", entry_setup="False",
                                exit_rule="False")
    learn = pt.Learn("TradeWon(Base)", ["C/O - 1"], alias="Won", model="logistic", window=40, retrain=10)
    options = {"learn": [learn], "learn_primaries": {"Base": base}, "bar_core": "off"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _one(run_backtest([other], frame, 100_000.0, {**options, "core": rust}))
    primary = result["learn"]["items"][0]["primary"]
    assert result["core_path"] == "python" and primary["labels"] > 0 and primary["fallback"] is None
    assert "the first pass of the Learn primary 'Base'" in result["core_fallback"]["reason"]
    with pytest.raises(RustFallbackRefused, match="runtime EntryScore"):
        run_backtest([other], frame, 100_000.0, {**options, "core": strict})


@pytest.mark.parametrize("core", ["python", "rust"])
def test_a_template_primary_does_not_trade_and_leaves_the_outer_run_unchanged(monkeypatch, core):
    frame = _panel().frame()
    seen = _first_passes(monkeypatch)
    alone = _run([_other()], frame, {"core": core})
    learned = _run([_other()], frame, {"core": core, "learn": [_won()], "learn_primaries": {"Base": _base()}})
    assert len(seen) == 1 and seen[0]["core"] == core and len(seen[0]["episodes"]) >= 10
    assert learned["trades"] == alone["trades"]   # the Template Base never trades in the main run
    for key in ("warnings", "warning_details"):
        assert learned.get(key) == alone.get(key), key


def test_trades_are_put_on_the_learn_grid_by_timestamp(monkeypatch):
    """A first pass whose own bar dates start earlier than the Learn panel still puts each trade on the right row;
    a trade on a bar the panel does not have is an error naming it."""
    import photontest.engine.run as run_module

    panel = _panel(40, 3)
    own = pd.DatetimeIndex([*pd.bdate_range(end=panel.dates[0], periods=6)[:-1], *panel.dates])
    trade = {"symbol": "S01", "side": "long", "pnl": 5.0, "entry_price": 10.0, "shares": 2.0, "exit_kind": "market",
             "partial": False}
    fake = {"bar_dates": list(own), "trades": [{**trade, "entry_date": 12, "exit_date": 15}]}
    monkeypatch.setattr(run_module, "run_backtest", lambda *args, **kwargs: fake)
    first = prepass.primary_trades("Base", [_base()], None, 1e5, {}, panel.dates, panel.symbols, 30)
    assert [(e["col"], e["entry_row"], e["exit_row"], e["notional"]) for e in first["episodes"]] == [(1, 7, 10, 20.0)]
    fake["bar_dates"] = list(own[:16].append(pd.DatetimeIndex([panel.dates[10] + pd.Timedelta(hours=1)])))
    fake["trades"] = [{**trade, "entry_date": 12, "exit_date": 16}]
    with pytest.raises(ValueError, match="traded S01 on .* not on the Learn panel"):
        prepass.primary_trades("Base", [_base()], None, 1e5, {}, panel.dates, panel.symbols, 30)


def test_a_strategy_dict_primary_and_a_missing_primary(monkeypatch):
    frame = _panel().frame()
    seen = _first_passes(monkeypatch)
    payload = {"name": "Base", "side": "long", "entry_setup": "C < O and C > MA(C, 20) * 0.9",
               "exit_rule": "bars_held >= 3", "qty_type": "percent", "quantity": 0.2, "max_positions": 3}
    _run([_other()], frame, {"core": "python", "learn": [_won()], "learn_primaries": {"base": payload}})
    _run([_other()], frame, {"core": "python", "learn": [_won()], "learn_primaries": {"Base": _base()}})
    assert seen[0]["episodes"] == seen[1]["episodes"]
    with pytest.raises(ValueError, match="'Missing' is not a Strategy or Template"):
        _run([_other()], frame, {"core": "python", "learn": [_won("Missing")]})


def test_audit_checks_columns_used_only_by_the_trade_primary(monkeypatch):
    from photontest.causal_check import CausalCheckError
    from photontest.columns import TRUSTED_COLUMN_MODULES_ENV

    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "tests.columns_fixtures")
    primary = _base(entry_setup="Tomorrow > C")
    column = pt.Column("tests.columns_fixtures:peek_next_close", alias="Tomorrow")
    first = {"strategies": {"Base": primary}, "options": {"feature_providers": [column]}}
    with pytest.raises(CausalCheckError, match="Tomorrow"):
        _run([_other()], _panel().frame(), {"learn": [_won()], "learn_audit": {}, "learn_first_pass": first})


def test_the_first_pass_options_drop_learn_reads_and_outputs():
    options = {"learn": [{"alias": "Won"}], "learn_audit": {}, "phase_timing_path": "/tmp/x", "_learn_core": "rust",
               "_warning_sink": print, "start_date": "2020-01-01", "core": "rust", "commission_rate": 0.001,
               "library": {"A": "Won * 2", "B": "A + 1", "CloseAverage": "MA(C, 5)"},
               "data_definitions": {"D": {"expression": "B > 0"}, "E": {"expression": "CloseAverage > 1"}}}
    dates = pd.bdate_range("2020-01-01", periods=10)
    out = prepass.first_pass_options(options, dates, 8, "rust_only")
    assert out == {"core": "rust_only", "commission_rate": 0.001, "library": {"CloseAverage": "MA(C, 5)"},
                   "data_definitions": {"E": {"expression": "CloseAverage > 1"}},
                   "analysis_start": dates[0].isoformat(), "analysis_end": dates[7].isoformat(),
                   "liquidate_on_end": True, "attribute_funding_per_trade": True}


# ---------------------------------------------------------------- the RTS path: a Template primary


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "columns" / "learn_meta.rts"
META = EXAMPLE.read_text()


@pytest.fixture
def demo(tmp_path, monkeypatch):
    """The demo bars in tmp_path, bound to the example's DataFile."""
    import runpy

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "store"))
    runpy.run_path(str(ROOT / "examples" / "columns" / "make_demo_data.py"))
    (tmp_path / "learn_meta.rts").write_text(META)
    return {"columns_demo.csv": str(tmp_path / "columns_demo.csv")}


def _example(demo):
    return __import__("pathlib").Path(demo["columns_demo.csv"]).parent / "learn_meta.rts"


def _plain_episodes(result):
    """(symbol, entry stamp, exit stamp, pnl) of each entry of an RTS run, by its own bar dates."""
    from photontest.rts_variants import _entry_episodes

    out = []
    for row in result.results:
        own = pd.DatetimeIndex(row["bar_dates"])
        out += [(t["symbol"], own[t["entry_date"]], own[t["exit_date"]], round(t["pnl"], 6))
                for t in _entry_episodes(row["trades"])]
    return sorted(out)


def _first_episodes(first):
    dates, symbols = first["grid"]
    return sorted((symbols[e["col"]], dates[e["entry_row"]], dates[e["exit_row"]], round(e["pnl"], 6))
                  for e in first["episodes"])


@pytest.mark.parametrize("core", ["python", "rust"])
def test_the_example_first_pass_equals_its_template_run_alone(monkeypatch, demo, core):
    from photontest.realtest_execution import run_rts

    seen = _first_passes(monkeypatch)
    calls = []
    original = prepass.first_pass_options
    monkeypatch.setattr(prepass, "first_pass_options",
                        lambda *args, **kwargs: calls.append(original(*args, **kwargs)) or calls[-1])
    learned = run_rts(_example(demo), file_bindings=demo, engine_options={"core": core})
    assert len(seen) == 1 and seen[0]["primary"] == "Base" and seen[0]["core"] == core
    assert {t.get("strategy", "Filtered") for row in learned.results for t in row["trades"]} <= {"Filtered"}
    first = calls[0]
    start, end = (pd.Timestamp(first[key]).strftime("%Y-%m-%d") for key in ("analysis_start", "analysis_end"))
    assert start == seen[0]["grid"][0][0].strftime("%Y-%m-%d") < "2021-02-01"   # the first loaded bar
    # The Template run alone, as a plain script over the same dates: no Learn, no other strategy.
    text = META
    won = next(line for line in text.splitlines() if line.strip().startswith("Won:"))
    alone = (text.split("Strategy: Filtered")[0].replace(won, "")
             .replace("StartDate: 2021-02-01", f"StartDate: {start}").replace("EndDate: Latest", f"EndDate: {end}")
             + "Strategy: Base\n    Using: Base\n")
    expected = _plain_episodes(run_rts(_example(demo), source_text=alone, file_bindings=demo, engine_options={"core": core}))
    assert len(expected) >= 20
    assert _first_episodes(seen[0]) == expected


@pytest.mark.parametrize("core", ["python", "rust"])
def test_a_template_primary_leaves_the_rts_run_unchanged(monkeypatch, demo, core):
    from photontest.realtest_execution import run_rts

    seen = _first_passes(monkeypatch)
    text = META.replace("Setup and Won > 0.55", "Setup")
    won = next(line for line in text.splitlines() if line.strip().startswith("Won:"))
    without = run_rts(_example(demo), source_text=text.replace(won, ""), file_bindings=demo, engine_options={"core": core})
    with_learn = run_rts(_example(demo), source_text=text, file_bindings=demo, engine_options={"core": core})
    assert len(seen) == 1 and seen[0]["episodes"]
    assert _plain_episodes(with_learn) == _plain_episodes(without) and _plain_episodes(without)
    for a, b in zip(with_learn.results, without.results):
        assert a.get("warnings") == b.get("warnings")


def test_the_importer_turns_a_template_primary_into_a_first_pass_strategy(demo):
    from photontest.rts_import import import_rts

    config, notes = import_rts(_example(demo), mode="test", file_bindings=demo)
    assert not [note for note in notes if note.level == "error"]
    options = config["engine_options"]
    assert list(options["learn_primaries"]) == ["Base"]
    base = options["learn_primaries"]["Base"]
    assert base["name"] == "Base" and "Setup" in base["entry_setup"]
    assert [s["name"] for s in config["strategies"]] == ["Filtered"]


# ---------------------------------------------------------------- labels from trades (targets.trade_labels)


def _ep(col, entry, exit_, pnl=1.0, notional=100.0, kind="market", open_=False):
    return {"col": col, "entry_row": entry, "exit_row": exit_, "exit_kind": kind, "open": open_, "side": "long",
            "pnl": pnl, "notional": notional}


def _labels(panel, *episodes, target="TradeWon(Base)"):
    first = {"primary": "Base", "core": "python", "fallback": None, "episodes": list(episodes)}
    return targets.trade_labels(targets.parse_target(target), first, panel.O, panel.C, panel.member, panel.dates,
                                list(panel.symbols), panel.meta)


def test_trade_labels_sit_on_the_decision_row_and_complete_at_the_exit():
    panel = learn_fixtures.walk(days=30, symbols=3)
    won = _labels(panel, _ep(0, 5, 8, pnl=10.0, notional=200.0), _ep(1, 10, 12, pnl=-3.0))
    ret = _labels(panel, _ep(0, 5, 8, pnl=10.0, notional=200.0), _ep(1, 10, 12, pnl=-3.0), target="TradeRet(Base)")
    assert np.argwhere(np.isfinite(won.y)).tolist() == [[4, 0], [9, 1]]
    assert (won.y[4, 0], won.y[9, 1]) == (1.0, 0.0)
    assert (ret.y[4, 0], ret.y[9, 1]) == (0.05, -0.03)
    assert (won.done[4, 0], won.done[9, 1]) == (8, 12) and (won.done >= 0).sum() == 2
    np.testing.assert_array_equal(won.outcome, ret.y)
    assert won.k == 1 and won.counts["labels"] == 2 and won.counts["trades"] == 2


def test_open_and_force_closed_trades_are_pending():
    panel = learn_fixtures.walk(days=30, symbols=3)
    out = _labels(panel, _ep(0, 20, 29, kind="eod"), _ep(1, 14, 16, open_=True), _ep(2, 22, 29, kind="end_of_data"),
                  _ep(0, 3, 5))
    assert out.counts["pending"] == 3 and out.counts["labels"] == 1 and np.isfinite(out.y).sum() == 1


@pytest.mark.parametrize("kind", ["end_of_data", "data_ended"])
def test_an_ending_labels_only_with_a_dated_delisting(kind):
    panel = learn_fixtures.unknown_ending(learn_fixtures.dated_delisting(learn_fixtures.walk(days=30, symbols=3), 2, 20),
                                          1, 22)
    out = _labels(panel, _ep(2, 18, 20, pnl=4.0, kind=kind), _ep(1, 19, 22, pnl=4.0, kind=kind))
    assert out.counts["labels"] == 1 and out.counts["unknown_ending"] == 1 and out.counts["delisting_valued"] == 1
    assert out.y[17, 2] == 1.0 and out.done[17, 2] == 21   # known once the delisting day is over
    assert np.isnan(out.y[18, 1])


def test_a_decision_row_outside_the_universe_has_no_label():
    panel = learn_fixtures.missing_open(learn_fixtures.walk(days=30, symbols=3), 0, 9)
    out = _labels(panel, _ep(0, 10, 12), _ep(1, 0, 2))
    assert out.counts["not_member"] == 2 and not np.isfinite(out.y).any()
    with pytest.raises(ValueError, match="two trades of the primary 'Base' were decided on one bar"):
        _labels(panel, _ep(1, 5, 7), _ep(1, 5, 9))


def test_labels_match_the_primary_trades_by_hand_with_partial_exits_a_short_side_and_costs(monkeypatch):
    """A short primary with a commission that exits half first: each entry's label folds its exits, is on the bar
    before its fill and completes at its last exit, as counted from a plain run of the primary's trades."""
    import photontest.learn.fit as fit_module

    panel = _panel(220, 4)
    frame = panel.frame()
    base = pt.AdvancedStrategy(name="Base", side="short", entry_setup="C < O", exit_rule="bars_held >= 2",
                               exit_qty="if(exit_num == 0, 0.5, 1)", commission="Shares * 0.01", qty_type="percent",
                               quantity=0.2, max_positions=2)
    seen = []
    original = fit_module.walk_forward
    monkeypatch.setattr(fit_module, "walk_forward",
                        lambda features, labels, *a, **k: seen.append(labels) or original(features, labels, *a, **k))
    options = {"core": "python", "fee_model": "commission"}
    for target in ("TradeWon(Base)", "TradeRet(Base)"):
        learn = pt.Learn(target, ["C / O - 1"], alias="Won", model="logistic" if "Won" in target else "ridge",
                         retrain=20, window=60)
        _run([_other()], frame, {**options, "learn": [learn], "learn_primaries": {"Base": base}})
    plain = _one(_run([base], frame, options))
    entries: dict[tuple[int, int], dict] = {}
    for t in plain["trades"]:
        entry = entries.setdefault((panel.symbols.index(t["symbol"]), t["entry_date"]),
                                   {"pnl": 0.0, "exit": 0, "partials": 0, "notional": t["entry_price"] * t["qty_in"]})
        entry["pnl"] += t["pnl"]
        entry["exit"] = max(entry["exit"], t["exit_date"])
        entry["partials"] += bool(t.get("partial"))
    assert sum(entry["partials"] for entry in entries.values()) >= 10   # partial exits were folded
    won, ret = seen
    labelled = {(int(r), int(j)) for r, j in np.argwhere(np.isfinite(won.y))}
    assert labelled == {(entry - 1, j) for (j, entry) in entries if entry >= 1}
    for row, j in labelled:
        entry = entries[(j, row + 1)]
        assert won.y[row, j] == float(entry["pnl"] > 0) and won.done[row, j] == entry["exit"]
        assert ret.y[row, j] == pytest.approx(entry["pnl"] / entry["notional"], rel=1e-12)


def test_a_signal_before_a_missing_bar_gives_no_trade_and_no_label(monkeypatch):
    """Daily next-open orders do not carry: a signal on the bar before a missing bar of the symbol expires, so no
    entry fills on the bar after the gap and the signal bar has no label."""
    gap = 100
    panel = learn_fixtures.missing_open(_panel(160, 3), 1, gap)
    frame = panel.frame()
    always = pt.AdvancedStrategy(name="Base", side="long", entry_setup="C > 0", exit_rule="bars_held >= 1",
                                 qty_type="percent", quantity=0.2, max_positions=3)
    seen = _first_passes(monkeypatch)
    _run([_other()], frame, {"core": "python", "learn": [_won()], "learn_primaries": {"Base": always}})
    entries = {e["entry_row"] for e in seen[0]["episodes"] if e["col"] == 1}
    assert gap not in entries and gap + 1 not in entries   # the signal before the gap expired; none carried
    assert {gap - 2, gap + 2} & entries   # the symbol trades around the gap
    out = targets.trade_labels(targets.parse_target("TradeWon(Base)"), seen[0], panel.O, panel.C, panel.member,
                               panel.dates, list(panel.symbols))
    assert np.isnan(out.y[gap - 1:gap + 1, 1]).all()


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize("change, expected", [
    ({"allow_missing_bar": True}, "AllowMissingBar: True"),
    ({"entry_limit": "C * 0.99"}, "a limit entry"),
    ({"entry_stop": "H * 1.01"}, "a stop entry"),
    ({"entry_time": "this_close"}, "enters at this_close"),
    ({"bar_size": "weekly"}, "another clock"),
    ({"allow_pyramid": True, "max_pyramid": 2}, "scales in"),
    ({"entry_setup": "C < O and Won2 > 0"}, "reads Learn 'Won2' in entry_setup"),
    ({"entry_setup": "C < O and Lib > 0"}, "reads Learn 'Won' in entry_setup through 'Lib'"),
    ({"is_tracker": True}, "is a Benchmark"),
    ({"exit_rule": "bars_held >= if(__rts_enddate > 20170101, 5, 2)"}, "reads ?EndDate in exit_rule"),
    ({"commission": "Shares * Late"}, "reads ?StartDate in commission through 'Late'"),
])
def test_a_primary_that_cannot_give_trade_labels_is_refused(change, expected):
    base = _base()
    for key, value in change.items():
        setattr(base, key, value)
    options = {"learn": [_won(), _won(alias="Won2")], "library": {"Lib": "Won * 2"},
               "data_definitions": {"Late": {"expression": "if(__rts_startdate > 20170101, 0.02, 0.01)"}}}
    problems = prepass.primary_problems("Base", base, options)
    assert any(expected in problem for problem in problems), problems
    assert not prepass.primary_problems("Base", _base(), options)
    assert any("entry_order_days = 2" in problem
               for problem in prepass.primary_problems("Base", _base(), {**options, "entry_order_days": 2}))
    assert any("another clock" in problem
               for problem in prepass.primary_problems("Base", _base(), {**options, "timeframe": "1h"}))
    spill = {**options, "max_volume_participation": 0.1, "volume_overflow": "spill"}
    assert any("volume_overflow = spill" in problem for problem in prepass.primary_problems("Base", _base(), spill))
    for kept in ({**spill, "volume_overflow": "truncate"}, {**spill, "max_volume_participation": 0}):
        assert not prepass.primary_problems("Base", _base(), kept)


def test_the_run_refuses_a_primary_before_its_first_pass():
    frame = _panel().frame()
    with pytest.raises(ValueError, match="AllowMissingBar: True"):
        _run([_other()], frame, {"core": "python", "learn": [_won()],
                                 "learn_primaries": {"Base": _base(allow_missing_bar=True)}})
    with pytest.raises(ValueError, match="reads Learn 'Won'"):
        _run([_base(entry_setup="C < O and Won > 0.5"), _other()], frame, {"core": "python", "learn": [_won()]})



@pytest.mark.parametrize("options, expected", [
    ({"use_prev_bar_for_entries": False}, "fills at the open of the bar where it was decided"),
    ({"entry_time": "this_close"}, "enters at this_close"),
    ({"live_entry_row_is_decision_bar": True}, "fills on the bar where it was decided"),
    ({"fill_latency_bars": 2}, "fill_latency_bars = 2"),
])
def test_a_run_wide_entry_route_other_than_the_next_open_is_refused(options, expected):
    """Codex M4 review: with use_prev_bar_for_entries=False and no entry time the primary fills at the open of its
    decision bar, and the label went on the bar before. The check reads the effective route: the strategy's own
    entry time, the run's timing options and the RealTest defaults."""
    problems = prepass.primary_problems("Base", _base(), {"learn": [_won()], **options})
    assert any(expected in problem for problem in problems), problems
    if "use_prev_bar_for_entries" in options:   # a next-open entry time, or the RealTest defaults, keep the route
        assert not prepass.primary_problems("Base", _base(entry_time="next_open"), {"learn": [_won()], **options})
        assert not prepass.primary_problems("Base", _base(), {"learn": [_won()], **options, **RT})
    assert not prepass.primary_problems("Base", _base(entry_time="NextOpen"), {"learn": [_won()]})


@pytest.mark.parametrize("core", ["python", "rust"])
def test_a_same_bar_open_primary_is_refused_before_its_first_pass(core):
    """Codex's probe: the open passes 105 only on row 10, the primary fills on row 10, and the label sat on row 9."""
    from photontest.engine.rust.dispatch import RustFallbackRefused

    days = pd.bdate_range("2021-01-04", periods=90)
    opens = np.full(len(days), 100.0)
    opens[10] = 110.0
    frame = pd.DataFrame({"O": opens, "H": opens + 0.1, "L": np.full(len(days), 99.9), "C": 100.0, "V": 100000.0},
                         index=pd.MultiIndex.from_product([days, ["A"]], names=["date", "symbol"]))
    base = pt.AdvancedStrategy(name="Base", side="long", quantity=1, qty_type="shares", entry_setup="O > 105",
                               exit_rule="BarsHeld >= 1")
    learn = pt.Learn("TradeWon(Base)", ["C / O - 1"], alias="Won", model="logistic", window=40, retrain=10)
    with pytest.raises((ValueError, RustFallbackRefused), match="fills at the open of the bar where it was decided"):
        run_backtest([_other(entry_time="next_open")], frame, 100_000.0, {
            "core": "rust_only" if core == "rust" else core, "learn": [learn], "learn_primaries": {"Base": base},
            "use_prev_bar_for_entries": False})


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_an_entry_the_volume_cap_holds_back_is_refused(core):
    """Codex final review: with a volume cap and ``volume_overflow = spill``, an entry the next open cannot fill keeps
    working. The one setup is on row 9, the next open has no volume, both cores first fill on row 13, and the label
    went on row 12, three bars after the decision. The first pass refuses spill for a trade target's primary."""
    from photontest.engine.rust.dispatch import RustFallbackRefused

    days = pd.bdate_range("2024-01-02", periods=40)
    price = 100.0 + 0.1 * np.arange(len(days))
    volume = np.full(len(days), 1000.0)
    volume[8:12] = 0.0
    frame = pd.DataFrame({"O": price, "H": price + 0.1, "L": price - 0.1, "C": price, "V": volume},
                         index=pd.MultiIndex.from_product([days, ["ABC"]], names=["date", "symbol"]))
    base = pt.AdvancedStrategy(name="Base", side="long", entry_setup="BarNum = 10", exit_rule="BarsHeld >= 2",
                               entry_time="next_open", exit_time="this_close", qty_type="shares", quantity=5)
    options = {"core": core, "allocator_mode": "realtest", "selector_mode": "realtest", "shared_cash": True,
               "max_volume_participation": 0.1, "volume_overflow": "spill", "entry_order_days": 1}
    (trade,) = _one(run_backtest([base], frame, 100_000.0, options))["trades"]
    assert trade["entry_date"] > 10   # nothing filled at the next open; a later bar filled it
    learn = pt.Learn("TradeWon(Base)", ["C"], alias="Won", model="logistic", window=20, retrain=5)
    with pytest.raises((ValueError, RustFallbackRefused), match="volume_overflow = spill"):
        run_backtest([_other(entry_time="next_open")], frame, 100_000.0,
                     {**options, "learn": [learn], "learn_primaries": {"Base": base}})


def _roll_frame():
    """One symbol rising 0.1 a bar with a $2 a contract roll on row 12, as Codex's probe supplies it."""
    from photontest.futures_identity import PreparedRollCosts, attach_prepared_roll_costs

    days = pd.bdate_range("2024-01-02", periods=40)
    price = 100.0 + 0.1 * np.arange(len(days))
    rolls = np.zeros(len(days))
    rolls[12] = 2.0
    frame = pd.DataFrame({"O": price, "H": price + 0.1, "L": price - 0.1, "C": price, "V": 100000.0,
                          "futures_roll_cost": rolls},
                         index=pd.MultiIndex.from_product([days, ["ABC"]], names=["date", "symbol"]))
    prepared = PreparedRollCosts(matrix=rolls[:, None], event_id_matrix=np.full((len(days), 1), "", dtype=object),
                                 event_ids=(), dataset_identities=(), policy_id="supplied-frame",
                                 timing="current_open", cost_basis="legacy_directional_gap")
    for name, value in attach_prepared_roll_costs({}, prepared).items():
        if isinstance(value, np.ndarray):
            frame[name] = value[:, 0]
        else:
            frame.attrs[name] = value
    return frame


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_primary_with_futures_roll_costs_is_refused(core):
    """Codex final review: the price gain is $2 and the roll costs $10, so both cores book an $8 loss, but the label
    was a win with +0.396%: the roll cash goes to the account, and the public trade record holds no per-trade roll
    cash on either core, even with ``attribute_roll_per_trade``. The first pass refuses a run that applies roll
    costs; ``roll_cost_policy = none`` (no roll data) still labels."""
    from photontest.engine.rust.dispatch import RustFallbackRefused

    frame = _roll_frame()
    base = pt.AdvancedStrategy(name="Base", side="long", entry_setup="BarNum = 10", exit_rule="BarsHeld >= 4",
                               entry_time="next_open", exit_time="this_close", qty_type="shares", quantity=5)
    options = {"core": core, "allocator_mode": "realtest", "selector_mode": "realtest", "shared_cash": True,
               "roll_cost_policy": "apply"}
    for asked in (False, True):
        plain = _one(run_backtest([base], frame, 100_000.0, {**options, "attribute_roll_per_trade": asked}))
        (trade,) = plain["trades"]
        assert trade["pnl"] > 0 > float(plain["equity_curve"][-1]) - 100_000.0
        assert "pnl_incl_roll" not in trade and plain.get("roll_cost_policy") == "apply"
        learn = pt.Learn("TradeWon(Base)", ["C"], alias="Won", model="logistic", window=20, retrain=5)
        with pytest.raises((ValueError, RustFallbackRefused), match="roll_cost_policy = apply"):
            run_backtest([_other(entry_time="next_open")], frame, 100_000.0,
                         {**options, "attribute_roll_per_trade": asked, "learn": [learn],
                          "learn_primaries": {"Base": base}})
    flat = frame.drop(columns=[c for c in frame.columns if c.startswith("futures_roll")])
    flat.attrs = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _one(run_backtest([_other(entry_time="next_open")], flat, 100_000.0, {
            **options, "roll_cost_policy": "none", "learn": [learn], "learn_primaries": {"Base": base}}))
    assert result["learn"]["items"][0]["primary"]["trades"] == 1


def _drift_frame(side):
    """One symbol drifting 0.001 a bar in favour of ``side``: a 5-share trade over 4 bars gains $0.02."""
    days = pd.bdate_range("2024-01-02", periods=40)
    price = 100.0 + (1 if side == "long" else -1) * 0.001 * np.arange(len(days))
    return pd.DataFrame({"O": price, "H": price + 0.1, "L": price - 0.1, "C": price, "V": 100000.0},
                        index=pd.MultiIndex.from_product([days, ["ABC"]], names=["date", "symbol"]))


def _drift_base(side):
    return pt.AdvancedStrategy(name="Base", side=side, entry_setup="BarNum = 10", exit_rule="BarsHeld >= 4",
                               entry_time="next_open", exit_time="this_close", qty_type="shares", quantity=5)


@pytest.mark.parametrize("core", ["python", "rust_only"])
@pytest.mark.parametrize("side, interest, named", [
    ("long", {"accrue_financing_interest": True, "long_financing_rate_annual": 0.08}, "long_financing_rate_annual"),
    ("short", {"accrue_financing_interest": True, "short_borrow_rate_annual": 0.08}, "short_borrow_rate_annual"),
    ("short", {"ShortLoanIntPct": 8}, "ShortLoanIntPct"),
    ("short", {"account_interest_model": "balances_v1", "short_borrow_interest_rate_annual": 0.08},
     "ShortLoanIntPct"),
    ("short", {"ShortPrcdsIntPct": 8}, "ShortPrcdsIntPct"),
    ("long", {"AccountType": "margin", "MarginIntPct": 8}, "MarginIntPct"),
])
def test_a_primary_whose_positions_pay_interest_is_refused(core, side, interest, named):
    """Claude's final review: interest on a position goes to the account, not to the trade record, on both cores.
    The trade gains $0.02 and the account loses about $0.64 to financing or short borrow interest, yet the label was
    a win; short-sale cash interest is a credit the label left out the same way. The first pass refuses a run that
    charges or credits interest on the primary's positions, and names the setting."""
    from photontest.engine.rust.dispatch import RustFallbackRefused

    frame, base = _drift_frame(side), _drift_base(side)
    options = {"core": core, "allocator_mode": "realtest", "selector_mode": "realtest", "shared_cash": True,
               **interest}
    plain = _one(run_backtest([base], frame, 100_000.0, options))
    (trade,) = plain["trades"]
    net = float(plain["equity_curve"][-1]) - 100_000.0
    assert trade["pnl"] > 0
    if named != "MarginIntPct":   # 5 shares borrow nothing; margin interest is refused by its rate
        assert abs(net - trade["pnl"]) > 1e-3, (net, trade["pnl"])   # the interest is outside the trade
    learn = pt.Learn("TradeWon(Base)", ["C"], alias="Won", model="logistic", window=20, retrain=5)
    with pytest.raises((ValueError, RustFallbackRefused), match=f"interest on its positions.*{named}"):
        run_backtest([_other(entry_time="next_open")], frame, 100_000.0,
                     {**options, "learn": [learn], "learn_primaries": {"Base": base}})


@pytest.mark.parametrize("core", ["python", "rust_only"])
@pytest.mark.parametrize("side, interest", [
    ("long", {"CashIntPct": 5}),                                   # idle cash, which no position holds
    ("long", {"ShortLoanIntPct": 8, "ShortPrcdsIntPct": 8}),       # a long trade has no short position
    ("short", {"accrue_financing_interest": True, "long_financing_rate_annual": 0.08}),
    ("long", {"accrue_financing_interest": True, "long_financing_rate_annual": 0.0}),
])
def test_interest_no_position_of_the_primary_pays_still_labels(core, side, interest):
    frame, base = _drift_frame(side), _drift_base(side)
    learn = pt.Learn("TradeWon(Base)", ["C"], alias="Won", model="logistic", window=20, retrain=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _one(run_backtest([_other(entry_time="next_open")], frame, 100_000.0, {
            "core": core, "allocator_mode": "realtest", "selector_mode": "realtest", "shared_cash": True, **interest,
            "learn": [learn], "learn_primaries": {"Base": base}}))
    assert result["learn"]["items"][0]["primary"]["trades"] == 1


def test_position_interest_names_each_setting_the_primarys_side_pays():
    long, short = _drift_base("long"), _drift_base("short")
    rates = pd.Series(5.0, index=pd.bdate_range("2023-12-01", periods=3))
    assert prepass.position_interest(long, {"AccountType": "margin", "risk_free_rate_series": rates}) == [
        "RiskFreeRateSym on a Margin account (margin interest at the reference rate)"]
    assert prepass.position_interest(long, {"risk_free_rate_series": rates}) == []   # a cash account borrows nothing
    assert prepass.position_interest(long, {"CashIntPct": 5, "ShortLoanIntPct": 8, "ShortPrcdsIntPct": 1}) == []
    assert prepass.position_interest(short, {"CashIntPct": 5, "ShortLoanIntPct": 8, "ShortPrcdsIntPct": 1}) == [
        "ShortLoanIntPct (short_borrow_interest_rate_annual = 0.08)",
        "ShortPrcdsIntPct (short_proceeds_interest_rate_annual = 0.01)"]
    assert prepass.position_interest(short, {"short_borrow_interest_rate_annual": 0.08}) == []   # the model is off
    financing = {"accrue_financing_interest": True, "long_financing_rate_annual": 0.05,
                 "short_borrow_rate_annual": 0.02}
    assert prepass.position_interest(long, financing) == [
        "accrue_financing_interest with long_financing_rate_annual = 0.05"]
    assert prepass.position_interest(short, financing) == [
        "accrue_financing_interest with short_borrow_rate_annual = 0.02"]


def test_funding_goes_into_the_trade_outcome(monkeypatch):
    """Codex's probe: the trade gains 0.03 before funding and loses 0.27 after it; the label is a loss."""
    import photontest.learn.fit as fit_module

    days = pd.bdate_range("2021-01-04", periods=90)
    prices = 100 + 0.01 * np.arange(len(days))
    frame = pd.DataFrame({"O": prices, "H": prices + 0.1, "L": prices - 0.1, "C": prices, "V": 100000.0,
                          "funding_rate": 0.001},
                         index=pd.MultiIndex.from_product([days, ["A"]], names=["date", "symbol"]))
    base = pt.AdvancedStrategy(name="Base", side="long", quantity=1, qty_type="shares", entry_setup="BarNum = 2",
                               exit_rule="BarsHeld >= 3", entry_time="next_open", exit_time="this_close")
    learn = pt.Learn("TradeWon(Base)", ["C / O - 1"], alias="Won", model="logistic", window=40, retrain=10)
    seen = []
    original = fit_module.walk_forward
    monkeypatch.setattr(fit_module, "walk_forward",
                        lambda features, labels, *a, **k: seen.append(labels) or original(features, labels, *a, **k))
    for core in ("python", "rust_only"):
        for attribute in (True, False):
            options = {"core": core, "accrue_funding": True, "attribute_funding_per_trade": attribute}
            (trade,) = _one(run_backtest([base], frame, 100_000.0, {**options, "attribute_funding_per_trade": True}))[
                "trades"]
            assert trade["pnl"] > 0 > trade["pnl_incl_funding"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run_backtest([_other()], frame, 100_000.0,
                             {**options, "learn": [learn], "learn_primaries": {"Base": base}})
            labels = seen.pop()
            assert labels.y[1, 0] == 0.0, (core, attribute)
            assert labels.outcome[1, 0] == pytest.approx(trade["pnl_incl_funding"] / (trade["entry_price"] * 1.0))


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_position_open_at_the_end_is_pending_without_end_liquidation(monkeypatch, core):
    """Codex's probe: with liquidate_on_end=False a position never closed left no trade row, so the report showed no
    open trade. The first pass always closes the book at the end, so it counts as pending."""
    days = pd.bdate_range("2021-01-04", periods=90)
    frame = pd.DataFrame({"O": 100.0, "H": 100.1, "L": 99.9, "C": 100.0, "V": 100000.0},
                         index=pd.MultiIndex.from_product([days, ["A"]], names=["date", "symbol"]))
    base = pt.AdvancedStrategy(name="Base", side="long", quantity=1, qty_type="shares", entry_setup="BarNum = 10",
                               exit_rule="False")
    learn = pt.Learn("TradeWon(Base)", ["C / O - 1"], alias="Won", model="logistic", window=40, retrain=10)
    for end in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _one(run_backtest([_other()], frame, 100_000.0, {
                "core": core, "learn": [learn], "learn_primaries": {"Base": base}, "liquidate_on_end": end}))
        primary = result["learn"]["items"][0]["primary"]
        assert (primary["trades"], primary["pending"], primary["labels"]) == (1, 1, 0), (end, primary)


def test_traderet_takes_no_budget_and_tradewon_does():
    frame = _panel().frame()
    ret = pt.Learn("TradeRet(Base)", ["C / O - 1"], alias="Gain", budget="normal", retrain=20, window=60)
    with pytest.raises(ValueError, match="TradeRet takes no budget"):
        _run([_base()], frame, {"core": "python", "learn": [ret]})
    won = pt.Learn("TradeWon(Base)", ["C / O - 1", "(C - L) / (H - L)"], alias="Won", budget="normal", retrain=20,
                   window=60)
    result = _run([_base()], frame, {"core": "python", "learn": [won]})
    assert result["learn"]["items"][0]["search"]["metric"] == "log_loss"


def test_trade_names_are_refused_outside_a_target():
    with pytest.raises(ValueError, match="TradeWon"):
        pt.Learn("FwdRet(5)", ["TradeWon(Base)"], alias="X", model="ridge")


# ---------------------------------------------------------------- the walk-forward with labels known at their exit


def _trade_panel(days=300, symbols=6, seed=7):
    """Synthetic trade labels: on a random third of the cells, a trade decided there, closed 1 to 15 bars later."""
    panel = learn_fixtures.planted_edge(seed=seed, days=days, symbols=symbols)
    rng = np.random.default_rng(seed)
    traded = rng.random(panel.C.shape) < 0.3
    ret = np.where(traded, rng.normal(0.0, 0.02, panel.C.shape) + 0.5 * panel.feature, np.nan)
    done = np.where(traded, np.arange(days)[:, None] + rng.integers(1, 16, panel.C.shape), -1)
    keep = done < days
    ret, done = np.where(keep, ret, np.nan), np.where(keep, done, -1)
    return panel, ret, done


def _trade_labels(ret, done, kind="trade_ret"):
    y = (ret > 0).astype(float) if kind == "trade_won" else ret.copy()
    return targets.Labels(y=np.where(np.isfinite(ret), y, np.nan), k=1, counts={}, outcome=ret, done=done)


def _walk(panel, labels, target="TradeRet(Base)", model="ridge", last_fits=0, **settings):
    import photontest.learn.fit as fit_module

    return fit_module.walk_forward({"__learn_feature__0_0": panel.feature,
                                    "__learn_feature__0_1": panel.C / panel.O - 1.0},
                                   labels, panel.member, panel.dates,
                                   {"target": target, "retrain": 20, "window": 120, "min_history_bars": 60,
                                    "pool": "all", **settings}, model=model, seed=1, last_fits=last_fits)


def _record_training(monkeypatch):
    """{cutoff row: training values of its fit} for each fit of the last walk-forward."""
    import photontest.learn.fit as fit_module

    seen: dict[int, np.ndarray] = {}
    original = fit_module._train

    def train(p, model, groups, c, lo, last, *args, **kwargs):
        if last == c:   # the refit itself, not a search candidate
            seen[int(c)] = np.sort(np.concatenate([p.z[r + lo, j] for _, (r, j), _ in groups] or [np.zeros(0)]))
        return original(p, model, groups, c, lo, last, *args, **kwargs)

    monkeypatch.setattr(fit_module, "_train", train)
    return seen


def test_a_fit_trains_only_on_trades_closed_by_its_cutoff(monkeypatch):
    """The label is the exit row itself, so each fit's training values show which trades it used."""
    from photontest.learn import learners

    panel, ret, done = _trade_panel()
    seen = []
    original = learners.fit
    monkeypatch.setattr(learners, "fit", lambda model, X, z, w, **kw: seen.append(np.array(z)) or original(
        model, X, z, w, **kw))
    out = _walk(panel, _trade_labels(np.where(done >= 0, done.astype(float), np.nan), done))
    cutoffs = [int(c) for c, cells in zip(out["cutoffs"], out["rows_per_fit"]) if cells]
    fits = seen[:len(cutoffs)] if len(seen) == len(cutoffs) else seen[0::2]   # ridge has no linear baseline
    assert len(fits) == len(cutoffs) > 5
    for c, z in zip(cutoffs, fits):
        assert z.max() <= c and z.size   # every training trade had closed by the cutoff
    # and the trades closing by c are all used (no fixed horizon cuts them off)
    c, z = cutoffs[-1], fits[-1]
    lo = max(0, c - 120 + 1)
    assert z.size == int(((done[lo:c] >= 0) & (done[lo:c] <= c)).sum())


def test_a_trade_open_at_a_cutoff_changes_neither_training_values_nor_the_feature_baseline(monkeypatch):
    """Codex's probe: per-date clipping and the per-date feature ranking read every label of a date, so a trade still
    open at the cutoff moved a known training value. Trade targets filter by exit time first."""
    panel, ret, done = _trade_panel()
    seen = _record_training(monkeypatch)
    base = _walk(panel, _trade_labels(ret, done))
    before = dict(seen)
    c = int(base["cutoffs"][5])
    row = c - 2
    j = int(np.flatnonzero(np.isnan(ret[row]))[0])
    ret2, done2 = ret.copy(), done.copy()
    ret2[row, j], done2[row, j] = 50.0, c + 3   # an extreme trade decided before c and closed after it
    moved = _walk(panel, _trade_labels(ret2, done2))
    np.testing.assert_array_equal(before[c], seen[c])
    start, stop = c + 1, int(base["cutoffs"][6]) + 1
    np.testing.assert_array_equal(base["baseline_feature"][start:stop], moved["baseline_feature"][start:stop])
    np.testing.assert_array_equal(base["pred"][start:stop], moved["pred"][start:stop])
    later = int(base["cutoffs"][6])
    assert seen[later].max() == 50.0 and before[later].max() < 1   # the next fit trains on it, raw (never clipped)


def test_the_search_trains_candidates_only_on_trades_closed_before_validation(monkeypatch):
    import photontest.learn.fit as fit_module

    panel, ret, done = _trade_panel(days=360)
    calls = []
    original = fit_module._train

    def train(p, model, groups, c, lo, last, *args, **kwargs):
        for _, (r, j), _ in groups:
            if r.size:
                calls.append((c, last, int(p.label_done[r + lo, j].max())))
        return original(p, model, groups, c, lo, last, *args, **kwargs)

    monkeypatch.setattr(fit_module, "_train", train)
    out = _walk(panel, _trade_labels(ret, done, "trade_won"), target="TradeWon(Base)", model=None, budget="normal")
    validation = [(c, last, latest) for c, last, latest in calls if last < c]
    assert validation and all(latest <= last for _, last, latest in validation)
    assert all(latest <= c for c, _, latest in calls)
    assert out["picks"]


@pytest.mark.parametrize("shift", [0, 40])
def test_unique_weights_use_trade_spans(monkeypatch, shift):
    # Each cell spans its trade, from the bar after the row it holds to its exit; the placebo's cell on row t holds
    # the trade of row t + shift (Codex M3 review: its span starts there, not at t + 1).
    import photontest.learn.fit as fit_module

    panel, ret, done = _trade_panel()
    seen = []
    original = fit_module._uniqueness
    monkeypatch.setattr(fit_module, "_uniqueness",
                        lambda rows, cols, ends: seen.append((rows, cols, ends)) or original(rows, cols, ends))
    out = _walk(panel, _trade_labels(ret, done), weights="unique", label_shift=shift)
    assert seen and out["mean_uniqueness"]
    for rows, cols, ends in seen:
        assert (rows >= shift).all() and (ends > rows).all()
        np.testing.assert_array_equal(ends, done[rows, cols])


def test_shifted_trade_labels_keep_their_exit_rows():
    import photontest.learn.fit as fit_module

    _, ret, done = _trade_panel(days=40, symbols=2)
    shifted = fit_module.shift_labels(_trade_labels(ret, done), 5)
    np.testing.assert_array_equal(shifted.done[:-5], done[5:])
    assert (shifted.done[-5:] == -1).all() and shifted.k == 6
    assert fit_module.label_lag(_trade_labels(ret, done)) == int((done - np.arange(40)[:, None])[done >= 0].max())


def test_saved_trade_fits_equal_fresh_ones_and_the_key_hashes_exit_offsets(monkeypatch, tmp_path):
    from dataclasses import replace

    from photontest.learn import store

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "store"))
    panel, ret, done = _trade_panel()
    labels = _trade_labels(ret, done)
    fresh = _walk(panel, labels, use_store=False)
    saved = _walk(panel, labels)
    again = _walk(panel, labels)
    for out in (saved, again):
        np.testing.assert_array_equal(out["pred"], fresh["pred"])
    # A run that starts 40 bars later: the same trades on its own rows (exit rows move with the start).
    m = 40
    late = replace(panel, dates=panel.dates[m:], **{key: getattr(panel, key)[m:] for key in ("O", "H", "L", "C", "V")})
    late_labels = _trade_labels(ret[m:], np.where(done[m:] >= 0, done[m:] - m, -1))
    np.testing.assert_array_equal(_walk(late, late_labels)["pred"], _walk(late, late_labels, use_store=False)["pred"])
    # One trade that closes after a cutoff instead of before it changes that fit's key, with the same label value.
    keys = _walk(panel, labels, last_fits=100)["fits"]
    c = int(keys[4]["cutoff_row"])
    row, j = (int(index) for index in np.argwhere((done[:c] >= 0) & (done[:c] <= c) & (done[:c] > c - 3))[0])
    later = done.copy()
    later[row, j] = c + 1
    moved = _walk(panel, _trade_labels(ret, later), last_fits=100)["fits"]
    assert moved[4]["key"] != keys[4]["key"]
    assert moved[3]["key"] == keys[3]["key"] or int(keys[3]["cutoff_row"]) >= row
    assert store.store_dir() is not None



def _probe_trades(seed, rows=130, symbols=3):
    """Codex M4 review probe: yes/no trades held 2 bars on about three quarters of the cells."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, symbols))
    y = (rng.random(x.shape) < 1 / (1 + np.exp(-x * 0.6))).astype(float)
    eligible = rng.random(x.shape) < 0.75
    done = np.where(eligible, np.arange(rows)[:, None] + 2, -1)
    y[~eligible | (done >= rows)] = np.nan
    done[~np.isfinite(y)] = -1
    return x, y, done


def _probe_walk(x, y, done, **settings):
    import photontest.learn.fit as fit_module

    return fit_module.walk_forward(
        {"x": x}, targets.Labels(y=y, k=1, counts={}, done=done), np.ones(y.shape, dtype=bool),
        pd.bdate_range("2020-01-01", periods=len(y)),
        {"target": "TradeWon(Base)", "retrain": 30, "window": 80, "min_history_bars": 60, "budget": "normal",
         "use_store": False, **settings}, model="logistic", seed=1)


@pytest.mark.parametrize("settings", [{}, {"weights": "unique", "recency": 20}])
@pytest.mark.parametrize("seed", range(4))
def test_trades_that_complete_after_a_cutoff_never_change_that_fit(seed, settings):
    """Codex M4 review: the search's error estimate took its overlap span from the longest trade of the whole run, so
    a trade decided after a cutoff changed that cutoff's pick (seed 0: l2 1.0 became 0.1) and its forecasts. Each
    cutoff's pick, forecasts and baseline must stay the same when every trade still open at it (and every bar after
    it) gets other outcomes, other exits and new long trades."""
    x, y, done = _probe_trades(seed)
    base = _probe_walk(x, y, done, **settings)
    cutoffs = [int(c) for c in base["cutoffs"]]
    assert len(cutoffs) >= 3
    rng = np.random.default_rng(100 + seed)
    n = len(y)
    rows = np.broadcast_to(np.arange(n)[:, None], y.shape)
    for i, c in enumerate(cutoffs):
        later = (done > c) | ((rows > c) & (done < 0))   # open at c, or decided after it
        trade = later & (rng.random(y.shape) < 0.7) & (rows < n - 1)
        y2, done2 = y.copy(), done.copy()
        y2[later], done2[later] = np.nan, -1
        exits = np.maximum(rows, c) + 1 + rng.integers(0, 80, y.shape)
        done2[trade] = np.minimum(exits, n - 1)[trade]
        y2[trade] = (rng.random(y.shape) < 0.5)[trade].astype(float)
        moved = _probe_walk(x, y2, done2, **settings)
        assert moved["picks"][i] == base["picks"][i], (seed, c)
        stop = cutoffs[i + 1] + 1 if i + 1 < len(cutoffs) else n
        for key in ("pred", "baseline_feature"):
            np.testing.assert_array_equal(moved[key][c + 1:stop], base[key][c + 1:stop], err_msg=f"{key} {c}")


def test_fit_and_search_keys_ignore_outcomes_still_open_at_their_cutoff(monkeypatch, tmp_path):
    """Codex M4 review: the store keys hashed every outcome and exit offset of the window, so a trade still open at a
    cutoff (decided on 58, closed on 64) changed the cutoff-60 keys when only its eventual result changed. The keys
    hash only what is known by the cutoff; a later cutoff that knows the result gets new keys."""
    import photontest.learn.fit as fit_module

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "store"))
    keys: list[tuple[str, int, str]] = []
    original = fit_module._store_key

    def record(p, model, c, *args, **kwargs):
        key = original(p, model, c, *args, **kwargs)
        keys.append((model, int(c), key))
        return key

    monkeypatch.setattr(fit_module, "_store_key", record)
    x, y, done = _probe_trades(0)
    row = 58
    y[row, 0], done[row, 0] = 1, 64
    first = _probe_walk(x, y, done, use_store=True)
    seen, keys[:] = sorted(keys), []
    lost = y.copy()
    lost[row, 0] = 0
    second = _probe_walk(x, lost, done, use_store=True)
    at = {c: [item for item in seen if item[1] == c] for c in (60, 90)}
    again = {c: [item for item in sorted(keys) if item[1] == c] for c in (60, 90)}
    assert {model for model, _, _ in at[60]} == {"search", "logistic"} and all(key for _, _, key in at[60])
    assert again[60] == at[60]
    assert all(a[2] != b[2] for a, b in zip(again[90], at[90]))   # known by 90: the keys change
    np.testing.assert_array_equal(first["pred"][61:91], second["pred"][61:91])


def test_a_placebo_counts_each_trade_from_its_own_entry():
    """Codex M4 review probe: two trades held on rows 254 to 255 and 260 to 262 never overlap. After the 252-bar
    placebo shift each cell spans its trade's own bars, not the wait between the shifted row and the entry."""
    import photontest.learn.fit as fit_module

    n = 300
    y = np.full((n, 1), np.nan)
    done = np.full((n, 1), -1, dtype=np.int64)
    y[253, 0], y[259, 0] = 0, 1
    done[253, 0], done[259, 0] = 255, 262
    labels = targets.Labels(y=y, k=1, counts={}, done=done)
    settings = {"target": "TradeWon(Base)", "retrain": 30, "window": 280, "min_history_bars": 270,
                "weights": "unique", "use_store": False}
    args = ({"x": np.arange(n, dtype=float)[:, None]}, labels, np.ones((n, 1), dtype=bool),
            pd.bdate_range("2020-01-01", periods=n))
    usual = fit_module.walk_forward(*args, settings, model="logistic", seed=1)
    placebo = fit_module.walk_forward(*args, {**settings, "label_shift": 252}, model="logistic", seed=1)
    assert usual["rows_per_fit"][0] == placebo["rows_per_fit"][0] == 2
    assert usual["mean_uniqueness"][0] == placebo["mean_uniqueness"][0] == 1.0


# ---------------------------------------------------------------- whole runs: report, audit, cores


def _meta_run(frame, *, core="python", target="TradeWon(Base)", base=None, **options):
    learn = pt.Learn(target, ["C / O - 1", "(C - L) / (H - L)"], alias="Won", rows="C < O", retrain=20, window=150,
                     model="logistic" if "Won" in target else "ridge")
    q = pt.AdvancedStrategy(name="Q", side="long", entry_setup="C < O and Won > 0.5", exit_rule="bars_held >= 3",
                            qty_type="percent", quantity=0.2, max_positions=3)
    base = base or pt.AdvancedStrategy(name="Base", side="long", entry_setup="C < O", exit_rule="bars_held >= 3",
                                       qty_type="percent", quantity=0.2, max_positions=3)
    return _one(_run([q], frame, {"core": core, "learn": [learn], "learn_primaries": {"Base": base}, **options}))


def test_the_report_scores_trades_and_shows_the_take_or_skip_table():
    import json

    from photontest.learn.report import learn_lines

    result = _meta_run(_panel(400, 6).frame())
    (item,) = result["learn"]["items"]
    assert item["output"] == "probability" and "Base trade decided on bar t" in item["label_text"]
    primary = item["primary"]
    assert primary["name"] == "Base" and primary["fallback"] is None and primary["trades"] > 100
    assert primary["labels"] == primary["trades"] - primary["pending"] - primary["not_member"] - \
        primary["unknown_ending"]
    table = item["filter"]
    assert table["outcome"].startswith("the Base trade's net return")
    assert 0 < table["coverage"]["scored"] <= table["coverage"]["labels"] <= primary["labels"]
    assert table["take"]["cells"] + table["skip"]["cells"] == table["all"]["cells"] == table["coverage"]["scored"]
    assert any(line.startswith("  primary Base (first pass): ") for line in learn_lines(result["learn"]))
    assert result["trades"]   # Q reads the forecasts
    json.dumps(result["learn"], allow_nan=False)


def test_the_audit_cut_test_passes_and_a_peek_at_a_later_exit_fails_it(monkeypatch):
    import photontest.learn.fit as fit_module

    frame = _panel(400, 6).frame()
    result = _meta_run(frame, learn_audit={})
    audit = result["learn"]["items"][0]["audit"]
    assert audit["cut"]["status"] == "pass", audit
    assert audit["placebo"]["shift"] == 252

    original = fit_module.walk_forward

    def peeking(features, labels, *args, **kwargs):
        from dataclasses import replace

        done = np.asarray(labels.done)   # every trade claims to close 2 bars sooner, so a fit reads later exits
        return original(features, replace(labels, done=np.where(done >= 0, np.maximum(done - 2, 0), -1)),
                        *args, **kwargs)

    monkeypatch.setattr(fit_module, "walk_forward", peeking)
    audit = _meta_run(frame, learn_audit={})["learn"]["items"][0]["audit"]
    assert audit["cut"]["status"] == "fail" and audit["cut"]["first_change"], audit


def _without_date_refusal(monkeypatch):
    """The first pass without its ?StartDate and ?EndDate refusal: a stand-in for a leak no static check sees, so
    the audit's own comparison is tested."""
    original = prepass.primary_problems
    monkeypatch.setattr(prepass, "primary_problems", lambda *a, **k: [
        problem for problem in original(*a, **k) if "?EndDate" not in problem and "?StartDate" not in problem])


def test_a_primary_whose_exit_reads_the_end_date_is_refused_and_fails_the_cut_test(monkeypatch):
    frame = _panel(400, 6).frame()
    base = pt.AdvancedStrategy(name="Base", side="long", entry_setup="C < O",
                               exit_rule="bars_held >= if(__rts_enddate > 20170101, 5, 2)", qty_type="percent",
                               quantity=0.2, max_positions=3)
    with pytest.raises(ValueError, match=r"the primary 'Base' reads \?EndDate in exit_rule"):
        _meta_run(frame, base=base)
    _without_date_refusal(monkeypatch)
    audit = _meta_run(frame, base=base, learn_audit={})["learn"]["items"][0]["audit"]
    assert audit["cut"]["status"] == "fail", audit
    assert audit["cut"]["first_change"]["label"] == "a trade label known by the cut date changed"


def test_changing_prices_after_an_exit_leaves_its_label_unchanged(monkeypatch):
    import photontest.learn.fit as fit_module

    seen = []
    original = fit_module.walk_forward
    monkeypatch.setattr(fit_module, "walk_forward",
                        lambda features, labels, *a, **k: seen.append(labels) or original(features, labels, *a, **k))
    panel = _panel(400, 6)
    _meta_run(panel.frame())
    after = 300
    _meta_run(learn_fixtures.future_changed(panel, after).frame())
    full, changed = seen
    kept = (full.done >= 0) & (full.done < after)
    assert kept.sum() > 100
    np.testing.assert_array_equal(full.y[kept], changed.y[kept])
    np.testing.assert_array_equal(full.done[kept], changed.done[kept])



def _probe_frame(open_, close):
    days = pd.bdate_range("2021-01-04", periods=len(close))
    return pd.DataFrame({"O": open_, "H": np.maximum(open_, close) + 0.1, "L": np.minimum(open_, close) - 0.1,
                         "C": close, "V": 100000.0},
                        index=pd.MultiIndex.from_product([days, ["A"]], names=["date", "symbol"]))


def _probe_audit(frame, base, **options):
    learn = pt.Learn("TradeWon(Base)", ["C/O - 1"], alias="Won", model="logistic", window=40, retrain=10)
    other = pt.AdvancedStrategy(name="Other", side="long", quantity=1, qty_type="shares", entry_setup="False",
                                exit_rule="False")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _one(run_backtest([other], frame, 100_000.0, {"learn": [learn], "learn_primaries": {"Base": base},
                                                               "learn_audit": {}, **options}))
    return result["learn"]["items"][0]["audit"]["cut"]


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_the_audit_cuts_the_data_a_provider_reads(core):
    """Codex's probe: the primary reads a feature provider that uses the final close. The cut first pass got the
    original data, so it saw the same future close and the audit passed. Each cut now runs on the data cut there."""
    close = 101 + 3 * np.sin(np.arange(90) / 5)
    close[-1] = 90
    base = pt.AdvancedStrategy(name="Base", side="long", quantity=1, qty_type="shares", exit_rule="BarsHeld >= 1",
                               entry_setup="BarNum % 8 = 2 or (FinalClose > 100 and BarNum % 8 = 6)")
    options = {"core": core, "feature_providers": ["tests.learn_fixtures:final_close_provider"]}
    cut = _probe_audit(_probe_frame(close, close), base, **options)
    assert cut["status"] == "fail", cut
    assert cut["first_change"]["label"] == "a trade label known by the cut date changed"
    honest = pt.AdvancedStrategy(name="Base", side="long", quantity=1, qty_type="shares", exit_rule="BarsHeld >= 1",
                                 entry_setup="BarNum % 8 = 2 or (C > 100 and BarNum % 8 = 6)")
    assert _probe_audit(_probe_frame(close, close), honest, **options)["status"] == "pass"


def test_the_audit_compares_each_known_trade_return(monkeypatch):
    """Codex's probe: fees read the requested test end, so a cut changes a closed trade's return (1.19013% to
    1.19208%) while every win flag stays. The take-or-skip table scores that return, so the audit fails. (The run
    refuses such a primary now; the refusal is lifted here to test the audit itself.)"""
    _without_date_refusal(monkeypatch)
    price = 100 + 7 * np.sin(np.arange(90) / 5)
    base = pt.AdvancedStrategy(name="Base", side="long", quantity=1, qty_type="shares", entry_setup="BarNum % 4 = 2",
                               exit_rule="BarsHeld >= 1", commission="if(__rts_enddate > 20210430, 0.002, 0.001)")
    cut = _probe_audit(_probe_frame(price, price), base, core="rust_only", fee_model="commission")
    assert cut["status"] == "fail", cut
    assert cut["first_change"]["label"] == "a trade return known by the cut date changed"
    assert cut["first_change"]["full"] != cut["first_change"]["got"]


def test_the_chain_runs_on_the_rust_core_only(demo):
    from photontest.realtest_execution import run_rts

    result = run_rts(_example(demo), file_bindings=demo, engine_options={"core": "rust_only"})
    assert result.core_path == "rust"
    (item,) = result.results[0]["learn"]["items"]
    assert item["primary"]["fallback"] is None and item["primary"]["labels"] > 20 and item["fits"] > 0
    assert result.results[0]["trades"]   # Filtered trades on the forecasts


@pytest.mark.parametrize("edit, expected", [
    (("    Side: Long\n", "    Side: Long\n    AllowMissingBar: True\n"), "AllowMissingBar: True"),
    (("TradeWon(Base)", "TradeWon(Nope)"), "names 'Nope', which is not a Strategy or Template"),
    (("Template: Base", "Template: Common\n    EntrySetup: Setup\n\nTemplate: Base"), None),
    (("    Using: Base\n    EntrySetup: Setup and Won > 0.55", "    Using: Base\n    EntrySetup: TradeWon(Base) > 0"),
     "TradeWon(...) reads future bars"),
])
def test_the_importer_refuses_what_the_run_refuses(demo, edit, expected):
    from photontest.rts_import import import_rts

    path = _example(demo)
    path.write_text(META.replace(*edit))
    _, notes = import_rts(path, mode="test", file_bindings=demo)
    errors = [note.message for note in notes if note.level == "error"]
    if expected is None:
        assert not errors
    else:
        assert any(expected in message for message in errors), errors


@pytest.mark.parametrize("edit, expected", [
    # Claude's final review: ?EndDate in the primary was bound at import to the run's test end, so every first pass,
    # the audit's cuts too, read the full run's end; the forecasts depended on it and the audit passed.
    ({"ExitRule: BarsHeld >= 10": "ExitRule: BarsHeld >= IF(?EndDate > 20220901, 10, 5)"},
     "the primary 'Base' reads ?EndDate in exit_rule"),
    ({"ExitRule: BarsHeld >= 10": "ExitRule: BarsHeld >= Hold",
      "    Setup: C > MA": "    Hold: IF(?StartDate > 20210101, 10, 5)\n    Setup: C > MA"},
     "the primary 'Base' reads ?StartDate in exit_rule through 'Hold'"),
])
def test_a_primary_that_reads_the_test_dates_is_refused_in_rts(demo, edit, expected):
    from photontest.realtest_execution import run_rts
    from photontest.rts_import import import_rts

    text = META
    for old, new in edit.items():
        assert old in text
        text = text.replace(old, new)
    path = _example(demo)
    path.write_text(text)
    _, notes = import_rts(path, mode="test", file_bindings=demo)
    errors = [note.message for note in notes if note.level == "error"]
    assert any(expected in message for message in errors), errors
    with pytest.raises(Exception, match=expected.replace("?", r"\?")):
        run_rts(path, file_bindings=demo, engine_options={"core": "python"})


def test_a_short_primary_with_short_loan_interest_is_refused_in_rts(demo):
    # Claude's final review: with ShortLoanIntPct: 8 all 49 trades of a short Base were labelled won while the
    # account lost $199.72 over them; the short loan interest is booked to the account, not to the trades.
    from photontest.realtest_execution import run_rts

    text = META.replace("    BarSize: Daily", "    BarSize: Daily\n    ShortLoanIntPct: 8").replace(
        "Template: Base\n    Side: Long", "Template: Base\n    Side: Short\n    Compounded: True")
    assert "ShortLoanIntPct" in text and "Side: Short" in text
    path = _example(demo)
    path.write_text(text)
    with pytest.raises(Exception, match="the primary 'Base' runs with interest on its positions: ShortLoanIntPct"):
        run_rts(path, file_bindings=demo, engine_options={"core": "python"})


def test_a_strategy_primary_that_reads_the_learn_is_refused_on_import(demo):
    from photontest.rts_import import import_rts

    text = META.replace("Strategy: Filtered", "Strategy: Base\n    Using: Base\n    EntrySetup: Setup and Gate > 0\n\n"
                        "Strategy: Filtered").replace("    Setup: C > MA", "    Gate: Won - 0.5\n    Setup: C > MA")
    path = _example(demo)
    path.write_text(text)
    _, notes = import_rts(path, mode="test", file_bindings=demo)
    errors = [note.message for note in notes if note.level == "error"]
    assert any("the primary 'Base' reads Learn 'Won' in entry_setup through 'Gate'" in message for message in errors), \
        errors


def test_compare_keeps_a_left_out_strategy_primary_and_its_forecasts(demo):
    """``learn compare`` runs Filtered alone: the Strategy Base, which the Learn names, stays as its primary only,
    so the Learn's first pass, labels and forecasts are those of the full script."""
    from photontest.realtest_execution import run_rts
    from photontest.rts_variants import execute_plan, prepare_alone

    text = META.replace("Template: Base", "Template: Common").replace("Using: Base", "Using: Common") + \
        "\nStrategy: Base\n    Using: Common\n"
    path = _example(demo)
    path.write_text(text)
    options = {"core": "python"}
    full = run_rts(path, file_bindings=demo, engine_options=options)
    plan = prepare_alone(path, only=["Filtered"], include_portfolio=False, file_bindings=demo, engine_options=options)
    (job,) = plan["jobs"]
    assert "Template: Base" in job["execution_text"] and "Strategy: Base" not in job["execution_text"]
    alone = run_rts(path, source_text=job["execution_text"], file_bindings=demo, engine_options=job["engine_options"])
    assert alone.results[0]["learn"] == full.results[0]["learn"]
    assert {t.get("strategy", "Filtered") for t in alone.results[0]["trades"]} == {"Filtered"}
    (unit,) = execute_plan(plan)["units"]
    assert unit["status"] == "completed", unit.get("error")


@pytest.mark.parametrize("extra", [
    # Codex's probes: a group limits the primary to one position (68 labels in the full script, 187 alone) ...
    "\nStatsGroup: Small\n    Using: Base\n    MaxPositions: 1\n",
    # ... and a Strategy: Base that uses Template: Base and overrides its cap (the variant had two Template: Base).
    None,
])
def test_compare_labels_the_full_scripts_first_pass(demo, extra):
    """``learn compare`` runs Filtered alone; its Learn's first pass is the full script's: the same primary with the
    same group limits, so labels and forecasts do not change."""
    from photontest.realtest_execution import run_rts
    from photontest.rts_variants import execute_plan, prepare_alone

    if extra is None:
        text = META + "\nStrategy: Base\n    Using: Base\n    MaxPositions: 1\n"
    else:
        text = META.replace("Template: Base", "Template: Common").replace("Using: Base", "Using: Common") + \
            "\nStrategy: Base\n    Using: Common\n" + extra
    path = _example(demo)
    path.write_text(text)
    options = {"core": "rust_only"}
    full = run_rts(path, file_bindings=demo, engine_options=options)
    plan = prepare_alone(path, only=["Filtered"], include_portfolio=False, file_bindings=demo, engine_options=options)
    (job,) = plan["jobs"]
    assert job["execution_text"].count("Template: Base") <= 1
    alone = run_rts(path, source_text=job["execution_text"], file_bindings=demo, engine_options=job["engine_options"])
    assert alone.core_path == full.core_path == "rust"
    assert alone.results[0]["learn"] == full.results[0]["learn"]
    (unit,) = execute_plan(plan)["units"]
    assert unit["status"] == "completed", unit.get("error")
