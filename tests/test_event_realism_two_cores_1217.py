"""event_realism's fill blocks on both cores (owner 601, row 50a): a halt, a LULD pause, no short availability or an
active SSR block a fill the same way on Python and Rust; the costs, target mode and QtyPrice: FillPrice are refused
by name on Rust."""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.dispatch import CoreFallbackWarning
from photontest.feature_providers import FeatureProviderDefinition

DAYS = pd.bdate_range("2026-03-02", periods=12)
ZERO_COSTS = {"event_realism": True, "event_realism_participation_bps": 0.0}


@pytest.fixture(params=["python", "rust_only"])
def core(request):
    return request.param


def frame(**states):
    """Daily bars of AAA (rising 1 a day), with zero-cost event state; ``states`` maps a column to {day: value}."""
    price = 100.0 + np.arange(len(DAYS))
    data = pd.DataFrame({"O": price, "H": price + 1, "L": price - 1, "C": price, "V": 1_000.0,
                         "SpreadBps": 0.0, "HaltState": 0.0, "LuldState": 0.0, "CanShort": 1.0, "BorrowFee": 0.0,
                         "SsrActive": 0.0}, index=pd.MultiIndex.from_product([DAYS, ["AAA"]], names=["date", "symbol"]))
    for column, days in states.items():
        for day, value in days.items():
            data.loc[(DAYS[day], "AAA"), column] = value
    return data


def strategy(**changes):
    return AdvancedStrategy(**{"name": "s", "side": "long", "qty_type": "shares", "quantity": 10, "max_positions": 1,
                               "entry_setup": "1", "exit_rule": "BarsHeld >= 2", **changes})


def trades(data, st, core, **options):
    result = run_backtest([st], data, 100_000, {"core": core, **ZERO_COSTS, **options})
    if core == "rust_only":
        assert result["core_path"] == "rust"
    return [(DAYS[t["entry_date"]].day, DAYS[t["exit_date"]].day, t["exit_kind"], t["shares"])
            for t in result["trades"]]


def entry_days(data, st, core):
    result = run_backtest([st], data, 100_000, {"core": core, **ZERO_COSTS})
    return [int(t["entry_date"]) for t in result["trades"]]


@pytest.mark.parametrize(("states", "side", "changes"), [
    ({}, "long", {}),
    ({"HaltState": {1: 1.0}}, "long", {}),
    ({"LuldState": {4: 1.0, 5: 1.0}}, "long", {}),
    ({"HaltState": {2: 1.0, 3: 1.0}}, "long", {"exit_stop": "FillPrice - 0.5"}),
    ({"CanShort": {1: 0.0}}, "short", {}),
    ({"SsrActive": {1: 1.0, 2: 1.0}}, "short", {}),
    ({"SsrActive": {3: 1.0, 4: 1.0}}, "short", {}),
    ({"HaltState": {2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0}}, "long",
     {"allow_pyramid": True, "max_pyramid": 2, "exit_rule": "BarsHeld >= 5"}),
])
def test_blocks_give_the_same_trades_on_both_cores(states, side, changes):
    data = frame(**states)
    st = strategy(side=side, **changes)
    assert trades(data, st, "python") == trades(data, st, "rust_only")


@pytest.mark.parametrize(("column", "side"), [("HaltState", "long"), ("LuldState", "long"),
                                               ("CanShort", "short"), ("SsrActive", "short")])
def test_a_blocked_first_entry_waits_a_bar(core, column, side):
    st = strategy(side=side)
    assert entry_days(frame(), st, core)[0] == 1
    assert entry_days(frame(**{column: {1: 0.0 if column == "CanShort" else 1.0}}), st, core)[0] == 2


def test_the_ambiguity_mode_is_event_realisms(core):
    # flat bars that touch both levels and close down: the plain default mode takes the target (the high came first),
    # event_realism's default takes the stop
    data = frame()
    data[["O", "H", "L", "C"]] = [100.0, 101.0, 99.0, 99.9]
    st = strategy(exit_stop="FillPrice - 0.5", exit_limit="FillPrice + 0.5", exit_rule="0")
    assert trades(data, st, core, event_realism=False)[0][2] == "limit"
    assert trades(data, st, core)[0][2] == "stop"
    assert trades(data, st, core, event_realism_ambiguity_mode="target")[0][2] == "limit"


@pytest.mark.parametrize(("options", "data", "changes", "name"), [
    ({"event_realism_participation_bps": 25.0}, {}, {}, "event_realism_participation_bps"),
    ({}, {"SpreadBps": {0: 3.0}}, {}, "SpreadBps"),
    ({}, {"BorrowFee": {0: 1.0}}, {"side": "short"}, "BorrowFee"),
    ({}, {}, {"position_mode": "target", "entry_setup": "", "exit_rule": "", "quantity_expr": "1"}, "target"),
])
def test_rust_refuses_event_realism_costs_and_target_mode_by_name(options, data, changes, name):
    with pytest.raises(RuntimeError, match=name):
        run_backtest([strategy(**changes)], frame(**data), 100_000, {"core": "rust_only", **ZERO_COSTS, **options})


def test_fill_priced_sizes_are_refused_on_both_cores(core):
    with pytest.raises(ValueError, match="QtyPrice: FillPrice"):
        run_backtest([strategy(qty_price="fill_price")], frame(), 100_000, {"core": core, **ZERO_COSTS})


@pytest.mark.parametrize(("column", "side"), [("SpreadBps", "long"), ("BorrowFee", "short")])
def test_rust_refuses_a_missing_cost_input_by_name(column, side):
    with pytest.raises(RuntimeError, match=column):
        run_backtest([strategy(side=side)], frame(**{column: {1: np.nan}}), 100_000,
                     {"core": "rust_only", **ZERO_COSTS})


def halts(config=None):
    def compute(cache, matrices, context):
        state = np.zeros(np.shape(matrices["C"]), dtype=np.float32)
        state[1] = 1.0
        return {"HaltState": state}

    return FeatureProviderDefinition(name="halts", outputs=("HaltState",), live_support="supported",
                                     history_bars_required=0, compute=compute)


def test_an_event_input_from_a_feature_provider_runs_on_python():
    data = frame().drop(columns="HaltState")
    options = {**ZERO_COSTS, "feature_providers": [f"{__name__}:halts"]}
    with pytest.raises(RuntimeError, match="HaltState"):
        run_backtest([strategy()], data, 100_000, {"core": "rust_only", **options})
    with pytest.warns(CoreFallbackWarning, match="HaltState"):
        result = run_backtest([strategy()], data, 100_000, {"core": "rust", **options})
    assert result["trades"][0]["entry_date"] == 2


def test_the_blocks_need_the_wheel_that_has_them(monkeypatch):
    import photon_rust_core

    monkeypatch.delattr(photon_rust_core, "supports_session_risk")
    with pytest.raises(RuntimeError, match="event_realism.*rebuilt Rust core"):
        run_backtest([strategy()], frame(), 100_000, {"core": "rust_only", **ZERO_COSTS})
