"""A StatsGroup's limits hold with every selector, or the run stops and names them. Until 0.11.1 the default selector of a Python
strategy left them out without a word."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

LIMITS = {"max_positions": 5, "max_new_positions": 2, "max_invested": 60_000, "max_long_invested": 30_000, "max_short_invested": 20_000,
          "max_long_exposure": 0.4, "max_short_exposure": 0.25, "max_net_exposure": 0.3, "min_net_exposure": -0.1,
          "max_gross_exposure": 0.5}


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(1)
    days, rows = pd.bdate_range("2024-01-02", periods=120), []
    for k in range(12):
        close = (20 + 10 * k) * np.exp(np.cumsum(rng.normal(0, 0.02, len(days))))
        opens = np.r_[close[0], close[:-1]]
        rows.append(pd.DataFrame({"date": days, "symbol": f"S{k:02d}", "O": opens, "H": np.maximum(opens, close) * 1.006,
                                  "L": np.minimum(opens, close) * 0.994, "C": close, "V": 1e6}))
    return pd.concat(rows).set_index(["date", "symbol"]).sort_index()


def _strategies():  # never out of cash: there the two selectors go on in different ways
    common = dict(qty_type="percent", max_positions=8)
    return [AdvancedStrategy(name="a", side="long", entry_setup="C > MA(C, 5)", setup_score="ROC(C, 5)", exit_rule="BarsHeld >= 4",
                             quantity=0.1, **common),
            AdvancedStrategy(name="b", side="short", entry_setup="RSI(3) > 50", setup_score="RSI(3)", exit_rule="BarsHeld >= 3",
                             quantity=0.1, **common)]


def _run(frame, core, limits, **options):
    if limits is not None:
        options["stats_groups"] = [{"name": "book", "members": ["a", "b"], **limits}]
    return run_backtest(_strategies(), frame, 100_000.0, {"core": core, **options})


def _trades(results):
    return [(row["strategy_name"], t["symbol"], t["entry_date"], t["exit_date"], round(float(t["shares"]), 4))
            for row in results if row["strategy_name"] != "PORTFOLIO" for t in row["trades"]]


@pytest.mark.parametrize("limit", LIMITS)
def test_the_default_selector_keeps_a_group_limit(frame, limit):
    pytest.importorskip("photon_rust_core")
    limits = {limit: LIMITS[limit]}
    kept = _trades(_run(frame, "rust_only", limits))
    assert kept == _trades(_run(frame, "python", limits, selector_mode="realtest"))
    assert kept != _trades(_run(frame, "rust_only", None))


def test_five_positions_are_five(frame):
    pytest.importorskip("photon_rust_core")
    trades = _trades(_run(frame, "rust_only", {"max_positions": 5}))
    assert max(sum(start <= day < end for _, _, start, end, _ in trades) for day in range(120)) == 5


@pytest.mark.parametrize("selector", ["sequential", "turns", "global"])
@pytest.mark.parametrize("limit", LIMITS)
def test_the_python_engine_names_a_limit_it_cannot_keep(frame, limit, selector):
    with pytest.raises(ValueError, match=f"'book': the Python engine keeps {limit} only with selector_mode='realtest'"):
        _run(frame, "python", {limit: LIMITS[limit]}, selector_mode=selector)


def test_a_formula_limit_is_named_too(frame):
    with pytest.raises(ValueError, match="keeps max_gross_exposure only"):
        _run(frame, "python", {"max_gross_exposure": "0.25 * 2"})


@pytest.mark.parametrize("core", ["python", "rust"])
@pytest.mark.parametrize("key,meant", [("max_position", "max_positions"), ("MaxSameSym", "max_same_symbol"), ("MaxEntries", "max_entries")])
def test_a_misspelled_limit_stops_the_run(frame, core, key, meant):
    with pytest.raises(ValueError, match=f"'book' has no setting '{key}'. Did you mean '{meant}'"):
        _run(frame, core, {key: 1})


def test_a_tracker_is_no_member_of_all(frame):
    """A target strategy keeps the group's limit with every selector, and "ALL" leaves a tracker out."""
    target = AdvancedStrategy(name="t", side="long", entry_setup="", exit_rule="", position_mode="target", quantity_expr="1", qty_type="shares",
                              symbols=["S00", "S01"])
    benchmark = AdvancedStrategy(name="bench", side="long", entry_setup="1", exit_rule="0", qty_type="shares", quantity=1, max_positions=1,
                                 symbols=["S02"], is_tracker=True)
    run = lambda members: run_backtest([target, benchmark], frame, 100_000.0, {"core": "python", "stats_groups": {
        "book": {"members": members, "max_gross_exposure": 0.5}}})
    assert run("ALL")
    with pytest.raises(ValueError, match="keeps max_gross_exposure only"):
        run(["t", "bench"])


@pytest.mark.parametrize("options, keeps", [
    ({}, False), ({"selector_mode": None}, False), ({"selector_mode": "Sequential"}, False), ({"selector_mode": "realtest"}, True),
    ({"allocator_mode": "realtest"}, True), ({"allocator_mode": "RealTest", "selector_mode": " RealTest "}, True),
    ({"allocator_mode": "realtest", "selector_mode": None}, False), ({"allocator_mode": "realtest", "selector_mode": ""}, False),
    ({"allocator_mode": "realtest", "selector_mode": "global"}, False)], ids=str)
def test_the_check_and_the_run_read_one_selector(frame, options, keeps):
    """A test keeps the limit or stops, however the selector is written; ``selector_mode: None`` beside an allocator is the default."""
    from photontest.engine.options import validate_photon_options

    strategy = AdvancedStrategy(name="a", side="long", entry_setup="C > 0", setup_score="1", exit_rule="0", entry_time="next_open",
                                qty_type="shares", quantity=1, max_positions=2, max_per_turn=2)
    options = {**options, "core": "python", "stats_groups": {"G": {"members": "ALL", "max_positions": 1}}}
    assert (validate_photon_options(options)["selector_mode"] == "realtest") == keeps
    if not keeps:
        with pytest.raises(ValueError, match="keeps max_positions only"):
            run_backtest([strategy], frame, 100_000.0, options)
    else:
        assert len(run_backtest([strategy], frame, 100_000.0, {**options, "liquidate_on_end": True})["trades"]) == 1
