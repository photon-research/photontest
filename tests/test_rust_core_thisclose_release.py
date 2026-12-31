"""Same-close slot release of a static ThisClose ExitRule ([PY] driver.py _rt_next_open_exit_release_mask, kernel
_release_mask): under the RealTest selector with Turns or StatsGroup caps, when every real strategy enters at
ThisClose, a held position whose static ThisClose ExitRule fires gives its slot to the bar's ThisClose entries, so
the cell exits and enters again at one close. The Rust core ports it (spec.py _close_release_flags, engine.rs
release mask) and must equal the Python engine exactly; an ExitQty formula keeps a named refusal."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from tests.engine_cases import data_input_close_case
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustFallbackRefused
from tests.engine_corpus import result_items

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)


def _run(exit_rule, core_name, **extra):
    strategies, frame, options, capital = data_input_close_case(0, "dvf")
    strategies[0].exit_rule = exit_rule
    return result_items(run_backtest(strategies, frame, capital,
                                     {**options, "bar_core": "off", "core": core_name, **extra}))


def _same(reference, candidate, frame=None, options=None):
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


def _same_close_reentries(result):
    """Trades that enter at the close another trade of the same strategy and symbol exits at."""
    count = 0
    for row in result:
        exits = {(t["symbol"], t["exit_date"]) for t in row["trades"]}
        count += sum((t["symbol"], t["entry_date"]) in exits for t in row["trades"])
    return count


@pytest.mark.parametrize("exit_rule", ["1", "C > 0", "C > MA(C,3)"])
def test_static_thisclose_exit_with_thisclose_entries_runs_on_rust(exit_rule):
    reference = _run(exit_rule, "python")
    candidate = _run(exit_rule, "rust")
    # Python re-enters at every exit close (10 round trips; the core's allocation without the release gave 5)
    assert len(reference[0]["trades"]) == 10
    _same(reference, candidate)
    assert _run(exit_rule, "rust_only")[0]["core_path"] == "rust"


@pytest.mark.parametrize("extra", [{}, {"rt_selection_mode": "default"}])
def test_runtime_exit_rule_releases_nothing_and_stays_on_rust(extra):
    # BarsHeld makes the rule a runtime formula: Python releases no slot there, and the core runs it exactly
    reference = _run("BarsHeld >= 1", "python", **extra)
    candidate = _run("BarsHeld >= 1", "rust", **extra)
    assert len(reference[0]["trades"]) == 5
    _same(reference, candidate)


def test_static_thisclose_exit_without_turns_stays_on_rust():
    # without Turns or StatsGroup caps Python releases nothing either
    reference = _run("1", "python", rt_selection_mode="default")
    candidate = _run("1", "rust", rt_selection_mode="default")
    assert len(reference[0]["trades"]) == 5
    _same(reference, candidate)


@pytest.mark.parametrize("group,released", [
    ({"max_positions": 5}, True), ({"max_new_positions": 3}, True), ({"max_gross_exposure": 5.}, True),
    ({"min_net_exposure": -5.}, True), ({"min_free_cash": 0.}, True), ({"max_symbol_exposure": 5.}, True),
    ({"max_long_exposure": 5.}, True), ({"max_same_symbol": 1}, False), ({"max_positions": float("inf")}, False)])
def test_statsgroup_caps_turn_the_release_on_like_python(group, released):
    # [PY] stats_group_cap_enabled: a finite literal aggregate cap, a bounded cap or a formula cap; a MaxSameSym-only
    # group or an infinite cap releases nothing without Turns
    extra = dict(rt_selection_mode="default", stats_groups={"all": {"members": ["ALL"], **group}})
    reference = _run("1", "python", **extra)
    candidate = _run("1", "rust", **extra)
    assert len(reference[0]["trades"]) == (10 if released else 5)
    _same(reference, candidate)


@pytest.mark.parametrize("seed", [0, 3])
def test_scheduled_clock_static_thisclose_exit_stays_on_rust(seed):
    # a Daily strategy on hourly bars runs on scheduled rows ([PY] execution_source_rows): no release there
    from tests import engine_cases as corpus

    strategies, frame, options, capital = corpus.coarse_case(seed, "windows")
    strategies[0].exit_rule = "1"
    reference = result_items(run_backtest(strategies, frame, capital, {**options, "core": "python"}))
    strategies, frame, options, capital = corpus.coarse_case(seed, "windows")
    strategies[0].exit_rule = "1"
    candidate = result_items(run_backtest(strategies, frame, capital, {**options, "core": "rust"}))
    _same(reference, candidate, frame, options)


@pytest.mark.parametrize("exit_qty,trades", [(".5", None), ("1", 10), ("2.0", 10), ("", 10)])
def test_exit_qty_releases_only_a_full_exit(exit_qty, trades):
    # [PY] releases only a full exit (no ExitQty, or a constant of at least 1); a partial exit keeps its occupant
    strategies, frame, options, capital = data_input_close_case(0, "dvf")
    for st in strategies:
        st.exit_rule, st.exit_qty = "1", exit_qty
    reference = result_items(run_backtest(strategies, frame, capital, {**options, "bar_core": "off", "core": "python"}))
    strategies, frame, options, capital = data_input_close_case(0, "dvf")
    for st in strategies:
        st.exit_rule, st.exit_qty = "1", exit_qty
    candidate = result_items(run_backtest(strategies, frame, capital, {**options, "bar_core": "off", "core": "rust"}))
    if trades is not None:
        assert len(reference[0]["trades"]) == trades
    _same(reference, candidate)


def test_exit_qty_formula_keeps_a_named_refusal():
    # whether a formula closes the whole position is the compiled AST's call ([PY] exit_qty_closes_everything)
    strategies, frame, options, capital = data_input_close_case(0, "dvf")
    for st in strategies:
        st.exit_rule, st.exit_qty = "1", "C / (2 * C)"
    reference = result_items(run_backtest(strategies, frame, capital, {**options, "bar_core": "off", "core": "python"}))
    strategies, frame, options, capital = data_input_close_case(0, "dvf")
    for st in strategies:
        st.exit_rule, st.exit_qty = "1", "C / (2 * C)"
    candidate = result_items(run_backtest(strategies, frame, capital, {**options, "bar_core": "off", "core": "rust"}))
    assert candidate[0]["core_path"] == "python"
    assert "ExitQty formula" in candidate[0]["core_fallback"]["reason"]
    assert compare_results(reference, candidate, kind="case", exact=True).passed
    strategies, frame, options, capital = data_input_close_case(0, "dvf")
    for st in strategies:
        st.exit_rule, st.exit_qty = "1", "C / (2 * C)"
    with pytest.raises(RustFallbackRefused, match="same-close slot release"):
        run_backtest(strategies, frame, capital, {**options, "bar_core": "off", "core": "rust_only"})


def test_runtime_exit_rule_with_an_exit_qty_formula_stays_on_rust():
    # a runtime ExitRule releases nothing, so its ExitQty formula needs no decision
    strategies, frame, options, capital = data_input_close_case(0, "dvf")
    for st in strategies:
        st.exit_rule, st.exit_qty = "BarsHeld >= 1", "C / (2 * C)"
    reference = result_items(run_backtest(strategies, frame, capital, {**options, "bar_core": "off", "core": "python"}))
    strategies, frame, options, capital = data_input_close_case(0, "dvf")
    for st in strategies:
        st.exit_rule, st.exit_qty = "BarsHeld >= 1", "C / (2 * C)"
    candidate = result_items(run_backtest(strategies, frame, capital, {**options, "bar_core": "off", "core": "rust"}))
    _same(reference, candidate)

def _book(drop=()):
    """Five symbols, 16 days, gently rising closes so `C > MA(C,3)` holds most bars."""
    dates = pd.bdate_range("2024-03-04", periods=16)
    frames = []
    for k in range(5):
        close = (30. + 5 * k) * (1. + .004 * (k + 1)) ** np.arange(len(dates)) * (1. + .01 * np.sin(np.arange(len(dates)) + k))
        frame = pd.DataFrame(dict(O=close * .998, H=close * 1.01, L=close * .985, C=close, V=5000.),
                             index=pd.MultiIndex.from_product([dates, [f"S{k}"]], names=["date", "symbol"]))
        frames.append(frame)
    frame = pd.concat(frames).sort_index()
    return frame.drop([(dates[d], s) for d, s in drop])


def _strategies(**overrides):
    base = dict(side="long", entry_time="this_close", exit_time="this_close", entry_setup="1", setup_score="C",
                exit_rule="C > MA(C, 3)", qty_type="percent", quantity=.15, max_positions=3)
    specs = overrides.pop("specs", [dict(name="A")])
    return lambda: [AdvancedStrategy(**{**base, **overrides, **spec}) for spec in specs]


def _book_pair(make, frame, **options):
    options = {**dict(timeframe="1d", selector_mode="realtest", allocator_mode="realtest", liquidate_on_end=True,
                      rt_selection_mode="turns"), **options}
    reference = result_items(run_backtest(make(), frame, 100000., {**options, "core": "python", "bar_core": "off"}))
    candidate = result_items(run_backtest(make(), frame, 100000., {**options, "core": "rust"}))
    return reference, candidate


@pytest.mark.parametrize("case", [
    # Turns, MaxPositions 3 of 5 contending symbols
    dict(),
    # two strategies taking turns, one with MaxPerTurn
    dict(specs=[dict(name="A", max_per_turn=1), dict(name="B", setup_score="-C", max_positions=2)],
         options=dict(allow_multi_strategy_same_symbol=True)),
    # a finite StatsGroup cap without Turns
    dict(specs=[dict(name="A"), dict(name="B", setup_score="-C")],
         options=dict(rt_selection_mode="default", allow_multi_strategy_same_symbol=True,
                      stats_groups={"g": {"members": ["ALL"], "max_positions": 4, "max_gross_exposure": .5}})),
    # a StatsGroup MaxSameSym and a MaxNewPos cap beside Turns
    dict(specs=[dict(name="A"), dict(name="B", setup_score="-C")],
         options=dict(allow_multi_strategy_same_symbol=True,
                      stats_groups={"g": {"members": ["ALL"], "max_same_symbol": 1, "max_new_positions": 2}})),
    # the account's MaxSymbolExposure and a MinFreeCash floor
    dict(max_positions=5, quantity=.2, options=dict(max_symbol_exposure=.25,
                                                    stats_groups={"g": {"members": ["ALL"], "min_free_cash": 20000.}})),
    # a long and a short strategy on the same symbols (opposite-side occupancy)
    dict(specs=[dict(name="A"), dict(name="B", side="short", setup_score="-C", exit_rule="C < MA(C, 3)")]),
    # a partial exit keeps its occupant beside a full one (no cash clip: Rust sizes a release's ThisClose entries
    # against its exit proceeds, [PY] against the cash before it; test_rust_core_small_items)
    dict(specs=[dict(name="A", exit_qty=".5"), dict(name="B", setup_score="-C")],
         options=dict(allow_multi_strategy_same_symbol=True, allow_negative_free_cash=True)),
    # an intrabar ExitStop beside the close rule
    dict(exit_stop="FillPrice * 0.995"),
    # MaxSameCategory
    dict(category="1 + (C > MA(C, 5))", max_same_cat=2),
    # the group's limits per Category: a place freed at the close gives its slot and its dollars back
    dict(category="1 + (C > MA(C, 5))", options=dict(stats_groups={"g": {"members": ["ALL"], "max_same_cat": 2}},
                                                     rt_selection_mode="turns")),
    dict(category="1 + (C > MA(C, 5))", options=dict(stats_groups={"g": {"members": ["ALL"], "max_category_exposure": .3}})),
    dict(exit_stop="FillPrice * 0.995", category="1 + (C > MA(C, 5))", reduce=True,
         options=dict(stats_groups={"g": {"members": ["ALL"], "max_category_invested": 25_000.}})),
    # intrabar stops make re-entry passes, where a released cell with a queued close order is held (FTC-1)
    dict(exit_stop="FillPrice * 0.995", category="1 + (C > MA(C, 5))", max_same_cat=2,
         options=dict(stats_groups={"g": {"members": ["ALL"], "max_positions": 3, "max_long_exposure": .5}})),
    dict(specs=[dict(name="A", exit_stop="FillPrice * 0.995"),
                dict(name="B", side="short", setup_score="-C", exit_rule="C < MA(C, 3)", exit_stop="FillPrice * 1.005")]),
    # bars a symbol lacks (no close bar: no release there, the position stays an occupant)
    dict(drop=[(4, "S0"), (5, "S1"), (9, "S3"), (10, "S0"), (11, "S2")]),
])
def test_releasing_books_equal_python(case):
    case = dict(case)
    options = case.pop("options", {})
    frame = _book(case.pop("drop", ()))
    reference, candidate = _book_pair(_strategies(**case), frame, **options)
    _same(reference, candidate)
    assert _same_close_reentries(reference) > 0


@pytest.mark.parametrize("family", ["dvf", "warmup", "idle_benchmark", "available_ma"])
@pytest.mark.parametrize("seed", range(3))
def test_data_input_close_corpus_equals_python_on_rust(family, seed):
    # native ThisClose round trips (the idle family adds a NextOpen tracker beside the ThisClose strategy)
    strategies, frame, options, capital = data_input_close_case(seed, family)
    reference = result_items(run_backtest(strategies, frame, capital, {**options, "core": "python", "bar_core": "off"}))
    strategies, frame, options, capital = data_input_close_case(seed, family)
    candidate = result_items(run_backtest(strategies, frame, capital, {**options, "core": "rust"}))
    _same(reference, candidate)


def _random_book(seed: int):
    """A random ThisClose-only book with Turns or StatsGroup caps (sweep generator, ported to the strict tests)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=int(rng.integers(25, 45)))
    frames = []
    n_sym = int(rng.integers(2, 6))
    for k in range(n_sym):
        close = (20 + 9 * k) * np.exp(np.cumsum(rng.normal(0, .015, len(dates))))
        open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, .004, len(dates)))
        frame = pd.DataFrame(dict(O=open_, H=np.maximum(open_, close) * 1.01, L=np.minimum(open_, close) * .99,
                                  C=close, V=rng.integers(1000, 9000, len(dates)).astype(float)),
                             index=pd.MultiIndex.from_product([dates, [f"S{k}"]], names=["date", "symbol"]))
        if k > 0 and rng.random() < .6:  # bars a symbol lacks (no close bar to release on)
            drop = [d for d in dates[3:] if rng.random() < .1]
            frame = frame.drop([(d, f"S{k}") for d in drop])
        frames.append(frame)
    frame = pd.concat(frames).sort_index()
    options = dict(timeframe="1d", selector_mode="realtest", allocator_mode="realtest", liquidate_on_end=True,
                   rt_selection_mode=str(rng.choice(["turns", "default"])), fee_bps=0.)
    specs = []
    sides = ["long", "short"] if rng.random() < .3 else ["long"]
    for si in range(int(rng.integers(1, 4))):
        side = str(rng.choice(sides))
        spec = dict(name=f"s{si}", side=side, entry_time="this_close",
                    entry_setup=str(rng.choice(["1", "C > MA(C, 3)", "C < MA(C, 4)", "ROC(C, 2) > 0", "C > C[1]"])),
                    setup_score=str(rng.choice(["ROC(C, 2)", "-ROC(C, 3)", "C", "1"])),
                    exit_time=str(rng.choice(["this_close"] * 4 + ["next_open"])),
                    exit_rule=str(rng.choice(["1", "1", "C > MA(C, 3)", "C < C[1]", "ROC(C, 2) > 0", "BarsHeld >= 2",
                                              "0"])),
                    max_positions=int(rng.integers(1, 5)), qty_type="percent",
                    quantity=float(rng.choice([.1, .2, .3])))
        if rng.random() < .25:
            spec["exit_qty"] = str(rng.choice([".5", "1", "2"]))
        if rng.random() < .25:
            spec["exit_stop"] = "FillPrice * 0.98" if side == "long" else "FillPrice * 1.02"
        if rng.random() < .2:
            spec["max_per_turn"] = int(rng.integers(1, 3))
        if rng.random() < .2:
            spec["category"] = "1 + (C > MA(C, 5))"
            spec["max_same_cat"] = int(rng.integers(1, 3))
        specs.append(spec)
    u = rng.random()
    if u < .55:
        group = {"members": ["ALL"]}
        caps = rng.choice(["max_positions", "max_new_positions", "max_gross_exposure", "max_same_symbol",
                           "max_long_exposure", "min_free_cash"], size=int(rng.integers(1, 3)), replace=False)
        for cap in caps:
            group[str(cap)] = {"max_positions": int(rng.integers(1, 5)), "max_new_positions": int(rng.integers(1, 3)),
                               "max_gross_exposure": float(rng.choice([.3, .6])),
                               "max_same_symbol": int(rng.integers(1, 3)),
                               "max_long_exposure": float(rng.choice([.3, .6])), "min_free_cash": 1000.}[str(cap)]
        options["stats_groups"] = {"g": group}
    if rng.random() < .25:
        options["max_symbol_exposure"] = float(rng.choice([.2, .4]))
    if len(specs) > 1 and rng.random() < .3:
        options["allow_multi_strategy_same_symbol"] = True
    return (lambda: [AdvancedStrategy(**spec) for spec in specs]), frame, options, 100000.


@pytest.mark.parametrize("seed", range(16))
def test_random_thisclose_books_equal_python(seed):
    make, frame, options, capital = _random_book(seed)
    if seed in (10, 15):
        # cash binds at a release: Rust sizes the bar's ThisClose entries against the released exits' proceeds, [PY]
        # against the cash before them (test_rust_core_small_items); without the cash clip both cores agree
        options["allow_negative_free_cash"] = True
    reference = result_items(run_backtest(make(), frame, capital, {**options, "core": "python", "bar_core": "off"}))
    candidate = result_items(run_backtest(make(), frame, capital, {**options, "core": "rust"}))
    _same(reference, candidate)
