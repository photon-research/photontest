"""event_realism's fill blocks on both cores (owner 601, row 50a): a halt, a LULD pause, no short availability or an
active SSR block a fill the same way on Python and Rust, and its costs give the same prices; target mode and QtyPrice:
FillPrice are refused by name on Rust."""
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


@pytest.mark.parametrize(("side", "changes", "entry", "exit_"), [
    # 10 shares of the 500 traded the day before at 100 bps = 2 bps, half of a 40 bps spread = 20 bps, 15 bps to borrow
    ("long", {}, 101 * (1 + 22e-4), 103 * (1 - 21e-4)),
    ("short", {}, 101 * (1 - 37e-4), 103 * (1 + 21e-4)),
    ("long", {"exit_rule": "0", "exit_stop": "98"}, 101 * (1 + 22e-4), 98 * (1 - 21e-4)),
    ("short", {"exit_rule": "0", "exit_stop": "110"}, 101 * (1 - 37e-4), 110 * (1 + 21e-4)),
])
def test_the_costs_by_hand(core, side, changes, entry, exit_):
    data = frame(V={0: 500.0}, H={3: 120.0}, L={3: 90.0})
    data["SpreadBps"], data["BorrowFee"] = 40.0, 15.0
    result = run_backtest([strategy(side=side, **changes)], data, 100_000,
                          {"core": core, "event_realism": True, "event_realism_participation_bps": 100.0})
    first = result["trades"][0]
    assert (first["entry_date"], first["exit_date"]) == (1, 3)
    assert (first["entry_price"], first["exit_price"]) == pytest.approx((entry, exit_), rel=1e-6)


def test_a_day_without_volume_takes_no_fill_when_size_costs_money(core):
    st, data = strategy(allow_no_volume=True), frame(V={1: 0.0})
    assert entry_days(data, st, core)[0] == 1
    result = run_backtest([st], data, 100_000, {"core": core, "event_realism": True})
    assert result["trades"][0]["entry_date"] == 2


def panel():
    """Eight made-up stocks: one late, one that ends early, one with missing days; halts, days without volume and full
    cost tables."""
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2024-01-02", periods=160)
    parts = []
    for k in range(8):
        close = 50.0 * np.exp(np.cumsum(rng.normal(0, 0.02, len(days))))
        open_ = close * np.exp(rng.normal(0, 0.008, len(days)))
        part = pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * 1.01, "L": np.minimum(open_, close) * 0.99,
                             "C": close, "V": rng.integers(500, 5_000, len(days)).astype(float),
                             "SpreadBps": rng.uniform(0, 60, len(days)), "BorrowFee": rng.uniform(0, 30, len(days)),
                             "HaltState": rng.random(len(days)) < 0.03, "LuldState": rng.random(len(days)) < 0.02,
                             "CanShort": rng.random(len(days)) < 0.9, "SsrActive": rng.random(len(days)) < 0.05},
                            index=days).astype(float)
        part.loc[rng.random(len(days)) < 0.03, "V"] = 0.0
        part = part.iloc[40:] if k == 0 else part.iloc[:90] if k == 1 else part.drop(days[[50, 51, 77]]) if k == 2 else part
        parts.append(part.assign(symbol=f"S{k}").set_index("symbol", append=True))
    return pd.concat(parts).rename_axis(["date", "symbol"]).sort_index()


@pytest.mark.parametrize("options", [{}, {"slippage_bps": 3.0, "slippage_model": "sqrt_impact", "slippage_model_coef": 0.01},
                                     {"fee_bps": 2.0, "stop_slip_bps": 5.0, "max_volume_participation": 0.2},
                                     {"event_realism_participation_bps": 0.0, "selector_mode": "realtest"}])
@pytest.mark.parametrize("changes", [
    {}, {"entry_limit": "C * 0.99"}, {"entry_stop": "H"}, {"entry_time": "this_close", "exit_time": "this_close"},
    {"allow_pyramid": True, "max_pyramid": 2, "exit_rule": "BarsHeld >= 5"}])
def test_the_costs_give_the_same_trades_on_both_cores(options, changes):
    base = {"qty_type": "percent", "quantity": 0.3, "max_positions": 3, "setup_score": "ROC(C, 3)",
            "exit_rule": "BarsHeld >= 3", **changes}
    book = [strategy(**{**base, "name": "long", "entry_setup": "C > MA(C, 5)", "exit_stop": "FillPrice * 0.97"}),
            strategy(**{**base, "name": "short", "side": "short", "entry_setup": "C < MA(C, 5)",
                        **({"entry_limit": "C * 1.01"} if "entry_limit" in changes else {}),
                        **({"entry_stop": "L"} if "entry_stop" in changes else {}), "exit_stop": "FillPrice * 1.03"})]
    data, runs = panel(), {}
    for core in ("python", "rust_only"):
        results = run_backtest(book, data, 100_000, {"core": core, "event_realism": True, **options})
        runs[core] = [{**trade, "side": k} for k, result in enumerate(results) for trade in result["trades"]]
    python, rust = runs["python"], runs["rust_only"]
    keys = ("side", "symbol", "entry_date", "exit_date", "exit_kind")
    assert len(python) > 50 and [[t.get(k) for k in keys] for t in python] == [[t.get(k) for k in keys] for t in rust]
    for name in ("entry_price", "exit_price", "shares", "pnl"):
        assert [t[name] for t in rust] == pytest.approx([t[name] for t in python], rel=1e-6, abs=1e-6)


def test_live_does_not_take_the_costs_yet():
    from photontest.engine.rust import dispatch, spec

    token = dispatch._LIVE_RUN.set(True)
    try:
        with pytest.raises(dispatch.RustUnsupported, match="the costs of event_realism runs in tests only"):
            spec.run([strategy()], frame(), 100_000, {"event_realism": True})
        assert spec.run([strategy()], frame(), 100_000, dict(ZERO_COSTS))["trades"]
    finally:
        dispatch._LIVE_RUN.reset(token)


def test_rust_refuses_target_mode_by_name():
    st = strategy(position_mode="target", entry_setup="", exit_rule="", quantity_expr="1")
    with pytest.raises(RuntimeError, match="target"):
        run_backtest([st], frame(), 100_000, {"core": "rust_only", **ZERO_COSTS})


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
