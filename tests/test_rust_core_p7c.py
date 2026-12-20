"""P7-C: entry_order_days working-order lifetimes and data_validation_mode on the Rust core, strictly against Python."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.core import corpus
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import ExpectedDifference, compare_results
from tests.rust_core_reference import daily_last_row_bars_held

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

DAILY = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True)
HOURLY = dict(DAILY, timeframe="1h", bar_label="end", time_index_guard="off")


def _rows(result):
    return result if isinstance(result, list) else [result]


def _strict(build, frame, options, capital=10_000., check_warnings=True, rust_only=()):
    reference = run_backtest(build(), frame, capital, dict(options))
    candidate = run_backtest(build(), frame, capital, {**options, "core": "rust"})
    assert all(row["core_path"] == "rust" for row in _rows(candidate)), _rows(candidate)[0].get("core_fallback")
    case1 = daily_last_row_bars_held(reference, candidate, frame, options)  # Daily-Intraday-1 case 1 only
    report = compare_results(reference, candidate, kind="case", expected=[*case1, *rust_only])
    assert report.passed, report.text()
    for left, right in zip(_rows(reference), _rows(candidate)):
        assert not check_warnings or left.get("build_warning_details", []) == right.get("build_warning_details", [])
    return reference, candidate


def _fallback(build, frame, options, capital=10_000.):
    reference = run_backtest(build(), frame, capital, dict(options))
    candidate = run_backtest(build(), frame, capital, {**options, "core": "rust"})
    assert _rows(candidate)[0]["core_path"] == "python"
    # The whole run is the Python engine's (its own warn-mode cash valuation breaks the attribution identity).
    assert [list(row["equity_curve"]) for row in _rows(candidate)] == [list(row["equity_curve"]) for row in _rows(reference)]
    return _rows(candidate)[0]["core_fallback"]["reason"]


def _panel(closes, lows=None, dates=None, symbol="S"):
    closes = np.asarray(closes, dtype=float)
    lows = closes - .5 if lows is None else np.asarray(lows, dtype=float)
    dates = pd.bdate_range("2024-09-03", periods=len(closes)) if dates is None else dates
    return pd.DataFrame(dict(O=closes, H=closes + .5, L=lows, C=closes, V=1000.),
                        index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))


# ---------------------------------------------------------------- entry_order_days

@pytest.mark.parametrize("tif", [None, "bar", "day"])
@pytest.mark.parametrize("days", [1, 2, 3, 4, 5])
def test_unscheduled_price_order_lives_entry_order_days_bars(days, tif):
    closes = [100.] * 12
    closes[6] = 95.
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="BarNum == 2", exit_rule="BarsHeld >= 2",
                                      entry_limit="96", entry_order_tif=tif, qty_type="shares", quantity=10.)]
    reference, _ = _strict(build, _panel(closes), dict(DAILY, entry_order_days=days))
    # Created on row 2, the order reaches the touch on row 6 only with a five-bar lifetime.
    assert [t["entry_date"] for t in reference["trades"]] == ([6] if days >= 5 else [])


@pytest.mark.parametrize("decision", [None, "1d"])
@pytest.mark.parametrize("tif", [None, "day"])
@pytest.mark.parametrize("days", [1, 3, 6])
@pytest.mark.parametrize("touch", [3, 5, 8])
def test_intraday_day_tif_rests_for_its_session_unless_scheduled(touch, days, tif, decision):
    sessions = pd.bdate_range("2024-01-02", periods=4)
    dates = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in sessions for h in range(10, 17)])
    closes = np.full(len(dates), 100.)
    closes[touch] = 95.
    frame = _panel(closes, dates=dates)
    frame.attrs.update(timeframe="1h", bar_label="end")
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="BarNum == 1", exit_rule="BarsHeld >= 2",
                                      entry_limit="96", entry_order_tif=tif, decision_timeframe=decision,
                                      qty_type="shares", quantity=10.)]
    # The Rust results omit Python's incomplete-Daily-period ClockWarning (a separate, existing gap).
    reference, _ = _strict(build, frame, dict(HOURLY, entry_order_days=days), check_warnings=decision is None)
    if tif == "day" and decision is None:
        # F2: an unscheduled Day order rests through its session's bars (rows 1-6) whatever entry_order_days says,
        # and the next session's first bar cancels it
        assert [t["entry_date"] for t in _rows(reference)[0]["trades"]] == ([touch] if touch <= 6 else [])


def _cash_clip_frame():
    dates = pd.bdate_range("2024-09-03", periods=10)
    closes = np.array([100., 101, 102, 103, 104, 105, 99, 99, 99, 99])
    lows = closes - .5
    lows[6] = 98.
    held = 50 * 1.05 ** np.arange(10)
    other = pd.DataFrame(dict(O=held, H=held * 1.01, L=held * .99, C=held, V=1000.),
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    return pd.concat([_panel(closes, lows, dates), other]).sort_index()


@pytest.mark.parametrize("negative_cash", [False, True])
@pytest.mark.parametrize("setup", ["BarNum == 2", "BarNum >= 2"])
@pytest.mark.parametrize("days", [1, 3, 5])
def test_resting_order_is_cash_clipped_at_its_order_price(days, setup, negative_cash):
    def build():
        return [AdvancedStrategy(name="H", side="long", entry_setup="BarNum == 1", exit_rule="False",
                                 entry_time="next_open", symbols=["A"], qty_type="shares", quantity=100.),
                AdvancedStrategy(name="T", side="long", entry_setup=setup, exit_rule="BarsHeld >= 1",
                                 entry_limit="C - 1.5", symbols=["S"], qty_type="percent", quantity=.5)]
    _strict(build, _cash_clip_frame(), dict(DAILY, entry_order_days=days, allow_negative_free_cash=negative_cash))


def test_daily_working_order_on_intraday_is_cash_clipped_at_its_order_price():
    sessions = pd.bdate_range("2024-01-02", periods=5)
    dates = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in sessions for h in range(10, 17)])
    closes = np.full(len(dates), 104.)
    closes[:7] = np.linspace(100., 106., 7)
    lows = closes - .5
    lows[10] = 95.
    held = 50 * 1.01 ** np.arange(len(dates))
    other = pd.DataFrame(dict(O=held, H=held * 1.001, L=held * .999, C=held, V=1000.),
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    frame = pd.concat([_panel(closes, lows, dates), other]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")

    def build():
        return [AdvancedStrategy(name="H", side="long", entry_setup="BarNum == 1", exit_rule="False",
                                 entry_time="next_open", symbols=["A"], qty_type="shares", quantity=100.),
                AdvancedStrategy(name="T", side="long", entry_setup="BarNum == 1", decision_timeframe="1d",
                                 exit_rule="False", entry_limit="C - 4", symbols=["S"], qty_type="percent", quantity=.5)]
    reference, _ = _strict(build, frame, HOURLY, check_warnings=False)  # the same ClockWarning gap
    assert reference[1]["trades"][0]["shares"] == pytest.approx(4950. / 102.)


def _book(seed):
    """Several strategies with resting price orders beside market and ThisClose entries, group and symbol caps."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=int(rng.integers(120, 200)))
    frames = []
    for k in range(int(rng.integers(3, 6))):
        close = (20 + 9 * k) * np.exp(np.cumsum(rng.normal(0, .015, len(dates))))
        open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, .004, len(dates)))
        spread = np.abs(rng.normal(0, .008, len(dates)))
        frames.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * (1 + spread),
                                    "L": np.minimum(open_, close) * (1 - spread), "C": close,
                                    "V": rng.integers(1000, 50000, len(dates)).astype(float)},
                                   index=pd.MultiIndex.from_product([dates, [f"S{k}"]], names=["date", "symbol"])))
    frame = pd.concat(frames).sort_index()
    specs = []
    for si, kind in enumerate(["limit", "stop", str(rng.choice(["market", "close", "limit"]))]):
        short = kind != "stop" and rng.random() < .3
        spec = dict(name=f"s{si}", side="short" if short else "long",
                    entry_setup=str(rng.choice(["C > MA(C, 5)", "C < MA(C, 8)", "ROC(C, 3) > 0", "C > C[1]"])),
                    setup_score=str(rng.choice(["ROC(C, 5)", "-ROC(C, 3)", "C"])),
                    exit_rule=str(rng.choice(["BarsHeld >= 3", "BarsHeld >= 6", "C < MA(C, 10)"])),
                    max_positions=int(rng.integers(1, 4)), max_per_turn=int(rng.integers(1, 3)),
                    qty_type="percent", quantity=float(rng.choice([.1, .2, .3])))
        if kind == "limit":
            spec["entry_limit"] = "C * 1.01" if short else str(rng.choice(["C * 0.99", "C * 0.97", "L"]))
        elif kind == "stop":
            spec["entry_stop"] = "H * 1.005"
        else:
            spec["entry_time"] = "next_open" if kind == "market" else "this_close"
        if kind in ("limit", "stop") and rng.random() < .4:
            spec["entry_order_tif"] = str(rng.choice(["bar", "day"]))
        specs.append(spec)
    options = dict(DAILY, rt_selection_mode="turns", qty_round_step=0, fee_model="commission",
                   commission_fixed=float(rng.choice([0., 1.])), slippage_bps=float(rng.choice([0., 2.])),
                   allow_opposite_same_sym=bool(rng.random() < .5), entry_order_days=int(rng.choice([2, 3, 5])),
                   allow_negative_free_cash=bool(rng.random() < .3))
    if rng.random() < .6:
        options.update(rt_group_caps=True, stats_groups=[{"name": "grp", "strategies": [s["name"] for s in specs],
                                                          "max_positions": int(rng.integers(1, 4))}])
    if rng.random() < .4:
        options["max_symbol_exposure"] = float(rng.choice([.2, .5]))
    return (lambda: [AdvancedStrategy(**spec) for spec in specs]), frame, options


@pytest.mark.parametrize("seed", range(1, 13))
def test_resting_orders_share_caps_reservations_and_reentry_with_python(seed):
    build, frame, options = _book(seed)
    _strict(build, frame, options, capital=100_000.)



GROSS_LONG = dict(max_gross_exposure=1.0, max_long_net_exposure=1.0, exposure_mode="weight")
ALL_CAPS = dict(max_gross_exposure=.7, max_long_net_exposure=.6, max_short_net_exposure=.3, exposure_mode="weight")


@pytest.mark.parametrize("seed, caps", [(21, GROSS_LONG), (38, GROSS_LONG), (38, ALL_CAPS), (57, ALL_CAPS),
                                        (39, dict(max_gross_exposure=.6, exposure_mode="weight")),
                                        (166, ALL_CAPS),
                                        (184, dict(max_gross_exposure=1.0, exposure_mode="weight"))])
def test_account_exposure_caps_match_python(seed, caps):
    # [PY] D14: the re-entry and order-release passes (both "reentry" allocations) reserve the working orders and
    # the queued ThisClose orders at their order price (seeds 21, 38, 39, 57 queue them). Each check adds
    # the running book and the row-major reservations (lv + rl), the book summed as NumPy's pairwise tree over the
    # dense cells (kernel._mark_sums): seeds 166 and 184 sit on one-ulp ties of a cash-clipped fill; E1: an entry
    # landing exactly on a cap (within cap * 1e-9) passes.
    build, frame, options = _book(seed)
    _strict(build, frame, dict(options, **caps), capital=100_000.)


@pytest.mark.parametrize("seed", [9, 53])
def test_point_value_equity_ties_the_symbol_cap_as_python(seed):
    # [PY] equity_at_px: a homogeneous point value scales the summed marks once (cash + sum(side x shares x price)
    # x point_value), not each term. With point_value=100 the summed-per-term equity was one ulp off, and an entry
    # sized at 20% of equity met MaxSymbolExposure 20% exactly: Python admitted it, Rust refused it (P7-P).
    build, frame, options = _book(seed)
    assert options.get("max_symbol_exposure") == .2
    _strict(build, frame, dict(options, point_value=100.), capital=100_000.)


def test_a_cash_exhausting_fill_leaves_the_same_residual_cash_as_python():
    # [PY] a fill that spends the cash leaves float residue; the next long entry cut to it (~1e-15 shares) is a float
    # artifact (step_rounding.drop_dust) and is dropped on both engines. Rust's residue once differed by an ulp
    # (per-term point value in the equity sums, P7-P), and the core filled the dust Python drops (P7-T).
    build, frame, options = _book(216)
    reference, _ = _strict(build, frame, dict(options, futures_margin=5000., point_value=100.), capital=100_000.)
    assert not any(0.0 < t["shares"] < 1e-9 for row in _rows(reference) for t in row["trades"])


@pytest.mark.parametrize("seed, extra", [(5, {}), (8, {}), (5, dict(max_gross_exposure=1.5, exposure_mode="weight")),
                                         (8, dict(max_gross_exposure=1.5, exposure_mode="weight")),
                                         (225, dict(max_gross_exposure=1.5, exposure_mode="weight")),
                                         (305, dict(max_leverage=2.0))])
def test_leverage_buying_power_matches_python(seed, extra):
    # [PY] Admission sizing reads the allocator's running long book without the working-order reservations
    # (kernel.py:5887 lvrun); a working order freezes its size against the pass's opening book (long_val_open,
    # driver.py:9355 _compute_frozen_pending_shares) and is clipped again at its fill.
    build, frame, options = _book(seed)
    _strict(build, frame, dict(options, enable_leverage=True, **{"max_leverage": 1.5, **extra}), capital=100_000.)

def test_entry_order_days_zero_runs_on_rust():
    # Python creates no working order at all, scheduled ones included (driver.py:3049); a price order lives its
    # creation bar on Rust too (batch B, C17)
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="BarNum == 2", exit_rule="False",
                                      entry_limit="96", qty_type="shares", quantity=10.)]
    _strict(build, _panel([100.] * 8), dict(DAILY, entry_order_days=0))


# ---------------------------------------------------------------- data_validation_mode

def _held_build():
    return [AdvancedStrategy(name="T", side="long", entry_setup="BarNum == 1", exit_rule="False",
                             entry_time="next_open", qty_type="shares", quantity=10.)]


PRICES = [100., 101., 105., 105., 100., 100., 102., 103.]


@pytest.mark.parametrize("mode", ["strict", "warn", "off"])
def test_clean_data_runs_on_rust_in_every_mode(mode):
    frame = pd.concat([_panel(PRICES), _panel(np.array(PRICES) * 2, symbol="U")]).sort_index()
    _strict(_held_build, frame, dict(DAILY, data_validation_mode=mode))


def test_an_unknown_data_validation_mode_is_refused():
    # L2: an unknown mode was silently 'strict'; it is an error before either core runs.
    frame = pd.concat([_panel(PRICES), _panel(np.array(PRICES) * 2, symbol="U")]).sort_index()
    for core in ("python", "rust"):
        with pytest.raises(ValueError, match="data_validation_mode"):
            run_backtest(_held_build(), frame, 10_000., dict(DAILY, data_validation_mode="unknown", core=core))


@pytest.mark.parametrize("field,value", [("C", np.nan), ("O", np.nan), ("H", 90.), ("V", -1.)])
def test_invalid_data_raises_like_python_when_strict(field, value):
    frame = _panel(PRICES)
    frame.loc[(frame.index[4][0], "S"), field] = value
    for options in (DAILY, dict(DAILY, data_validation_mode="strict")):
        with pytest.raises(ValueError) as reference:
            run_backtest(_held_build(), frame, 10_000., dict(options))
        with pytest.raises(ValueError) as candidate:
            run_backtest(_held_build(), frame, 10_000., {**options, "core": "rust"})
        assert str(candidate.value) == str(reference.value)


def _missing_close_frame():
    frame = _panel(PRICES)
    frame.loc[(frame.index[4][0], "S"), :] = np.nan  # padding passes validation; the held mark has no close
    return frame


@pytest.mark.parametrize("mode", [None, "strict", "warn", "off"])
def test_held_position_over_a_gap_carries_the_last_close_on_rust(mode):
    # G4: without the lifecycle a wholly missing bar inside the data carries the last close in every mode and warns
    # once (symbol_data_gap), on the Rust core as in Python (P7-O; was: a refusal of that bar)
    options = DAILY if mode is None else dict(DAILY, data_validation_mode=mode)
    _, candidate = _strict(_held_build, _missing_close_frame(), options)
    gaps = [w for w in _rows(candidate)[0]["build_warning_details"] if w["handler"] == "symbol_data_gap"]
    assert [(w["symbol"], w["bar"], w["fallback_action"]) for w in gaps] == [("S", 4, "hold_at_last_close")]


@pytest.mark.parametrize("mode", [None, "strict", "warn", "off"])
def test_source_lifecycle_carries_the_missing_close_on_rust(mode):
    options = dict(DAILY, rt_source_lifecycle=True)
    if mode is not None:
        options["data_validation_mode"] = mode
    _strict(_held_build, _missing_close_frame(), options)


def test_coarse_daily_symbols_with_warn_stay_on_python():
    strategies, frame, options, capital = corpus.coarse_case(0, "windows")
    candidate = run_backtest(strategies, frame, capital, {**options, "data_validation_mode": "warn", "core": "rust"})
    reason = _rows(candidate)[0]["core_fallback"]["reason"]
    assert "Daily-only coarse symbols" in reason


# ---------------------------------------------------------------- P7-D: Daily strategies on hourly bars with gaps

def _hourly(drop=(), spikes=(), sessions=14, seed=1):
    """Two symbols on 10:00-16:00 bars; B misses the `drop` rows; a V spike on B makes `V > 7500` true that day."""
    days = pd.bdate_range("2024-01-02", periods=sessions)
    dates = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(10, 17)])
    rng = np.random.default_rng(seed)
    frames = []
    for k, symbol in enumerate(["A", "B"]):
        close = (20 + 5 * k) * np.exp(np.cumsum(rng.normal(0, .01, len(dates))))
        open_ = np.r_[close[0], close[:-1]]
        frame = pd.DataFrame(dict(O=open_, H=np.maximum(open_, close) * 1.004, L=np.minimum(open_, close) * .996,
                                  C=close, V=1000.), index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
        if symbol == "B":
            for spike in spikes:
                frame.loc[(pd.Timestamp(spike), "B"), "V"] = 5000.
            frame = frame.drop([(pd.Timestamp(t), "B") for t in drop])
        frames.append(frame)
    frame = pd.concat(frames).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _strict_daily(build, frame, options=HOURLY):
    return _strict(build, frame, options, capital=100_000.)


@pytest.mark.parametrize("drop", [[], ["2024-01-05 13:00"]])
def test_incomplete_daily_period_clock_warning_matches_python(drop):
    # P7-F: Python warns once per strategy about Daily periods it cannot prove complete (a missing hour); the Rust
    # path publishes the same warning from the same plans.
    # The data ends before the last session's 16:00 close (a full declared last day completes, Q6).
    frame = _hourly(drop=[*drop, "2024-01-19 16:00"])
    frame = frame[frame.index.get_level_values("symbol") == "B"]
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1",
                                      entry_time="next_open", decision_timeframe="1d", qty_type="percent", quantity=.1,
                                      max_positions=1, setup_score="ROC(C, 5)")]
    reference, candidate = _strict_daily(build, frame)
    for row in (reference, candidate):
        for key in ("build_warning_details", "engine_warning_details", "warning_events", "fallback_counts"):
            assert row.get(key) == reference.get(key), key
    # D7: the data's last day (no later bar proves it complete) is an info line; a gap inside the data warns.
    by_handler = {w["handler"]: w for w in candidate["build_warning_details"]}
    assert by_handler["data_ends_before_session_close"]["stage"] == "info"
    assert "2024-01-19" in by_handler["data_ends_before_session_close"]["message"]
    if drop:
        assert by_handler["scheduled_period_incomplete"]["message"] == (
            "1 incomplete Daily period(s); decisions skipped on 2024-01-05")
    else:
        assert "scheduled_period_incomplete" not in by_handler


def test_incomplete_day_has_no_daily_bar_for_lookbacks():
    # Jan 5 is incomplete. It cannot trigger a Jan 8 entry, and the Jan 12 score skips it and reads Jan 4.
    frame = _hourly(drop=["2024-01-05 13:00"])
    frame = frame[frame.index.get_level_values("symbol") == "B"]
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1",
                                      entry_time="next_open", decision_timeframe="1d", qty_type="percent", quantity=.1,
                                      max_positions=1, setup_score="ROC(C, 5)")]
    reference, _ = _strict_daily(build, frame)
    entries = {pd.Timestamp(t["entry_timestamp"]).normalize() for t in reference["trades"]}
    assert pd.Timestamp("2024-01-08") not in entries
    assert pd.Timestamp("2024-01-15") in entries
    assert pd.Timestamp("2024-01-16") in entries


_DROPS = {"decision_row": ["2024-01-08 16:00"], "mid_row": ["2024-01-08 13:00"], "next_first_row": ["2024-01-09 10:00"],
          "next_day": [f"2024-01-09 {h}:00" for h in range(10, 17)]}
_ENTRIES = {"market": dict(entry_time="next_open"), "stop": dict(entry_stop="L"), "limit": dict(entry_limit="L * 1.01"),
            "close": dict(entry_time="this_close")}


@pytest.mark.parametrize("missing", [None, True, False])
@pytest.mark.parametrize("entry", list(_ENTRIES))
@pytest.mark.parametrize("drop", list(_DROPS))
def test_daily_entry_routing_around_missing_hourly_bars(drop, entry, missing):
    # Python routes a Daily order by AllowMissingBar: True needs a bar that day (1e item 6; was the decision-row
    # bar) and starts on the symbol's next bar (any later day); otherwise a market order needs any bar that day and
    # starts on the next day's first symbol bar (carried past a missing day unless AllowMissingBar is False); price
    # orders start on the common next row. A market order missing its decision close is sized at its fill price.
    if entry == "close" and drop in ("next_first_row", "next_day"):
        pytest.skip("Python raises for the held position without a close (strict data validation)")
    def build(amb=missing):
        return [AdvancedStrategy(name="T", side="long", entry_setup="V > 7500", exit_rule="BarsHeld >= 2",
                                 decision_timeframe="1d", qty_type="percent", quantity=.2, max_positions=2,
                                 setup_score="C", allow_missing_bar=amb, **_ENTRIES[entry])]
    frame = _hourly(drop=_DROPS[drop], spikes=["2024-01-08 11:00"])
    if drop == "next_first_row" and entry in ("stop", "limit") and missing is not True:
        # Rust-only, native agrees (KNOWN_BUGS Daily-Intraday-1 case 4, RUST_CORE_SEMANTICS "a price order rests to
        # the symbol's first bar of the day"): B's 1/8 order rests from 1/9's first row to B's first 1/9 bar
        # (11:00) whatever AllowMissingBar says, so it fills there at its open as with AllowMissingBar True; Python
        # starts it on the common next row, where B has no bar, and drops it.
        candidate = _rows(run_backtest(build(), frame, 100_000., {**HOURLY, "core": "rust"}))
        assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
        _, control = _strict_daily(lambda: build(True), frame)
        trades = [(t["symbol"], str(t["entry_timestamp"]), str(t["exit_timestamp"]), t["entry_price"],
                   t["exit_price"], t["shares"]) for t in candidate[0]["trades"]]
        assert trades == [(t["symbol"], str(t["entry_timestamp"]), str(t["exit_timestamp"]), t["entry_price"],
                           t["exit_price"], t["shares"]) for t in _rows(control)[0]["trades"]]
        first = frame.loc[(pd.Timestamp("2024-01-09 11:00"), "B")]
        assert [(t[0], t[1], t[3]) for t in trades] == [("B", "2024-01-09 10:00:00", pytest.approx(first["O"]))]
        return
    _strict_daily(build, frame)


@pytest.mark.parametrize("entry", ["limit", "stop"])
def test_daily_price_order_rests_to_the_symbol_first_bar_and_fills_from_that_bar(entry):
    # KNOWN_BUGS Daily-Intraday-1 case 4 on Rust: B has no bar on 1/9's first row (e, 10:00 end-labelled), so B's 1/8
    # order rests to B's first 1/9 bar (q, 11:00) and fills there and only there: at q's open (the limit and the stop
    # are through it), its commission from that fill. It equals Python with AllowMissingBar True, where the order
    # starts on the symbol's next bar (Python drops it otherwise, so AllowMissingBar is left unset here).
    frame = _hourly(drop=["2024-01-09 10:00"], spikes=["2024-01-08 11:00"])
    e, q = pd.Timestamp("2024-01-09 10:00"), pd.Timestamp("2024-01-09 11:00")
    assert (e, "B") not in frame.index
    # q opens 1% lower: under the long limit L * 1.01 and over the long stop L * 0.98, so both fill at q's open
    frame.loc[(q, "B"), "O"] *= .99
    frame.loc[(q, "B"), "L"] = min(frame.loc[(q, "B"), "L"], frame.loc[(q, "B"), "O"])
    levels = {"limit": dict(entry_limit="L * 1.01"), "stop": dict(entry_stop="L * 0.98")}[entry]

    def build(amb=None):
        return [AdvancedStrategy(name="T", side="long", entry_setup="V > 7500", exit_rule="BarsHeld >= 2",
                                 decision_timeframe="1d", qty_type="percent", quantity=.2, max_positions=2,
                                 setup_score="C", commission="0.001 * FillValue", allow_missing_bar=amb, **levels)]
    options = {**HOURLY, "fee_model": "commission"}
    candidate = _rows(run_backtest(build(), frame, 100_000., {**options, "core": "rust"}))
    assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
    [trade] = [t for t in candidate[0]["trades"] if t["symbol"] == "B"]
    # entry_timestamp is the fill bar's start: q's, never e's
    assert pd.Timestamp(trade["entry_timestamp"]) == q - pd.Timedelta(hours=1)
    assert trade["entry_price"] == pytest.approx(frame.loc[(q, "B"), "O"], rel=1e-6)
    assert trade["entry_commission"] == pytest.approx(.001 * trade["shares"] * trade["entry_price"], rel=1e-9)
    _, control = _strict(lambda: build(True), frame, options, capital=100_000.)
    keys = ("entry_timestamp", "exit_timestamp", "entry_price", "exit_price", "shares", "entry_commission",
            "exit_commission", "pnl")
    assert [{k: t[k] for k in keys} for t in candidate[0]["trades"]] == [
        {k: t[k] for k in keys} for t in _rows(control)[0]["trades"]]


def _slot_frame(variant):
    """A (200) ranks above B (100); both set up on 1/3; on 1/4 B opens at 99.5, under its limit 99.99 (L * 1.01) at
    10:00, and A has all its bars, only 13:00, only 16:00 or none."""
    dates = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in pd.bdate_range("2024-01-02", periods=6)
                              for h in range(10, 17)])
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"])
    close = np.where(index.get_level_values("symbol") == "A", 200., 100.)
    frame = pd.DataFrame(dict(O=close, H=close * 1.001, L=close * .999, C=close, V=1000.), index=index)
    frame.loc[index.get_level_values("date").normalize() == pd.Timestamp("2024-01-03"), "V"] = 9000.
    first = (pd.Timestamp("2024-01-04 10:00"), "B")
    frame.loc[first, ["O", "L"]] = [99.5, 99.5 * .999]
    keep = {"full": range(10, 17), "noon": [13], "late": [16], "empty": []}[variant]
    frame = frame.drop([(t, "A") for t in dates if t.normalize() == pd.Timestamp("2024-01-04") and t.hour not in keep])
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


@pytest.mark.parametrize("variant", ["full", "noon", "late", "empty"])
def test_allow_missing_bar_price_order_takes_no_slot_before_the_symbol_s_first_bar(variant):
    # Codex fix check P1 on #6 (pre-existing, causal, Rust equals Python): with AllowMissingBar True a Daily price
    # order starts on the symbol's first bar of the next day, so it holds no slot before that bar; B takes the
    # opening slot whenever A has no 10:00 bar, the same whatever A's later bars are (13:00, 16:00 or none), so no
    # later bar decides at the open. Without AllowMissingBar the order rests from the first row and holds its slot
    # there (case 4): A fills at its first bar, or keeps the slot unfilled on its empty day.
    def build(amb):
        return [AdvancedStrategy(name="T", side="long", entry_setup="V > 7500", exit_rule="BarsHeld >= 2",
                                 decision_timeframe="1d", qty_type="percent", quantity=.2, max_positions=1,
                                 setup_score="C", entry_limit="L * 1.01", allow_missing_bar=amb)]
    frame = _slot_frame(variant)
    reference, _ = _strict_daily(lambda: build(True), frame)
    first = [(t["symbol"], str(t["entry_timestamp"]), t["entry_price"]) for t in reference["trades"]][:1]
    assert first == ([("A", "2024-01-04 09:00:00", 200.)] if variant == "full"
                     else [("B", "2024-01-04 09:00:00", pytest.approx(99.5))])
    rows = _rows(run_backtest(build(None), frame, 100_000., {**HOURLY, "core": "rust"}))
    assert rows[0]["core_path"] == "rust", rows[0].get("core_fallback")
    entries = [(t["symbol"], str(t["entry_timestamp"])) for t in rows[0]["trades"]][:1]
    assert entries == {"full": [("A", "2024-01-04 09:00:00")], "noon": [("A", "2024-01-04 12:00:00")],
                       "late": [("A", "2024-01-04 15:00:00")], "empty": []}[variant]


@pytest.mark.parametrize("limit", [None, "0"])
def test_a_zero_level_daily_fill_counts_bars_as_the_market_fill_it_is(limit):
    # Codex fix check P2 on #6: EntryLimit 0 is no level, so the order fills as a market order (`zero_market`).
    # B's only 1/9 bar is 16:00, the day's decision row: with AllowMissingBar True the 1/8 order fills there and,
    # as a market fill on its day's decision row, holds that close, so `BarsHeld >= 1` exits at the 1/10 open.
    # Rust counts by the route taken (it counted by the field and started the zero-level fill at 0, a day late);
    # [PY] keeps that (KNOWN_BUGS Daily-Intraday-1) and exits on 1/11.
    frame = _hourly(drop=[f"2024-01-09 {h}:00" for h in range(10, 16)], spikes=["2024-01-08 11:00"])
    extra = {} if limit is None else {"entry_limit": limit}
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="V > 7500", exit_rule="BarsHeld >= 1",
                                      decision_timeframe="1d", qty_type="percent", quantity=.2, max_positions=2,
                                      setup_score="C", allow_missing_bar=True, **extra)]
    rows = _rows(run_backtest(build(), frame, 100_000., {**HOURLY, "core": "rust"}))
    assert rows[0]["core_path"] == "rust", rows[0].get("core_fallback")
    [trade] = [t for t in rows[0]["trades"] if t["symbol"] == "B"]
    assert (str(trade["entry_timestamp"]), str(trade["exit_timestamp"]), trade["entry_kind"], trade["bars_held"]) == (
        "2024-01-09 15:00:00", "2024-01-10 09:00:00", "market", 1)
    python = [t for t in _rows(run_backtest(build(), frame, 100_000., dict(HOURLY)))[0]["trades"] if t["symbol"] == "B"]
    assert str(python[0]["exit_timestamp"]) == ("2024-01-10 09:00:00" if limit is None else "2024-01-11 09:00:00")


def test_daily_exit_rule_fires_when_the_decision_row_bar_is_missing():
    # B is held over Jan 10, which lacks its 16:00 bar: Python still evaluates the Daily exit rule there and
    # exits at the next open (Rust used to wait for a stop or a later decision).
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="V > 7500", exit_rule="V > 7500",
                                      entry_time="next_open", decision_timeframe="1d", qty_type="shares",
                                      quantity=50., max_positions=1)]
    frame = _hourly(drop=["2024-01-10 16:00"], spikes=["2024-01-08 11:00", "2024-01-10 11:00"])
    # Source lifecycle carries the missing close, which strict validation would otherwise reject.
    reference, _ = _strict_daily(build, frame, dict(HOURLY, rt_source_lifecycle=True))
    exits = [pd.Timestamp(t["exit_timestamp"]) for t in reference["trades"] if t["symbol"] == "B"]
    assert exits[0].normalize() == pd.Timestamp("2024-01-11")


# ---------------------------------------------------------------- P7-D: working orders and the re-entry pass

def _bars(rows, symbol):
    """Daily bars from (O, H, L, C) rows."""
    dates = pd.bdate_range("2024-09-03", periods=len(rows))
    o, h, l, c = (np.asarray(col, dtype=float) for col in zip(*rows))
    return pd.DataFrame(dict(O=o, H=h, L=l, C=c, V=1000.),
                        index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))


def test_resting_order_entry_bar_stop_reads_the_order_s_own_price():
    # [PY] D3: an exit attached to a working order reads FillPrice on its fill bar as the order's own price (L of
    # row 1, 100: stop 95, untouched by row 3's low 97), not the entry formula re-read at the fill bar (104).
    flat = (100., 100.5, 99.5, 100.)
    rows = [(110., 110.5, 109.5, 110.), (105., 105.5, 100., 105.), (108., 108.5, 104., 108.), (99., 99.5, 97., 99.)] + [flat] * 6
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="BarNum == 2", exit_rule="BarsHeld >= 3",
                                      entry_limit="L", exit_stop="FillPrice * 0.95", qty_type="shares", quantity=10.)]
    reference, _ = _strict(build, _bars(rows, "S"), dict(DAILY, entry_order_days=3))
    assert [(t["entry_date"], t["exit_date"], t["exit_kind"]) for t in reference["trades"]] == [(3, 6, "market")]


def _reentry_frame():
    flat, quiet = (100., 100.5, 99.5, 100.), (50., 50.5, 49.5, 50.)
    x = [flat, flat, (100., 100.5, 99.8, 100.), (100., 100.5, 95., 96.)] + [(96., 96.5, 95.5, 96.)] * 4
    y = [quiet, quiet, (50., 50.5, 49.8, 50.), (50., 50.5, 49., 49.5)] + [quiet] * 4
    return pd.concat([_bars(x, "X"), _bars(y, "Y")]).sort_index()


@pytest.mark.parametrize("case", ["new_order", "working_order_same_symbol", "working_order_other_symbol"])
def test_order_sized_to_zero_waits_for_a_later_bar_after_an_intrabar_exit(case):
    # Row 3: an open fill takes the cash, so B's touched limit is sized to zero in the main pass; A's stop on X
    # then frees cash intrabar. Wave Q1: the re-entry pass fills only close executions, so B's intrabar limit
    # does not fill on row 3; a new order (entry_order_days=1) expires, a working order (entry_order_days=3)
    # keeps resting and fills on row 4 whatever symbol exited.
    stop = dict(exit_stop="FillPrice * 0.97", qty_type="percent", max_positions=1, entry_time="next_open")
    if case == "new_order":
        days = 1
        build = lambda: [
            AdvancedStrategy(name="A", side="long", entry_setup="BarNum == 1", exit_rule="BarsHeld >= 4",
                             quantity=.5, setup_score="C", **stop),
            AdvancedStrategy(name="B", side="long", entry_setup="BarNum == 3", exit_rule="BarsHeld >= 2", entry_limit="L",
                             qty_type="percent", quantity=.3, max_positions=1, setup_score="C"),
            AdvancedStrategy(name="C", side="long", entry_setup="BarNum == 3", exit_rule="BarsHeld >= 2",
                             entry_time="next_open", qty_type="percent", quantity=1., max_positions=1, setup_score="-C")]
    else:
        days = 3
        score = "C" if case == "working_order_same_symbol" else "-C"
        build = lambda: [
            AdvancedStrategy(name="A", side="long", entry_setup="BarNum == 3", exit_rule="BarsHeld >= 4",
                             quantity=1., setup_score="C", **stop),
            AdvancedStrategy(name="B", side="long", entry_setup="BarNum == 2", exit_rule="BarsHeld >= 2", entry_limit="L",
                             qty_type="percent", quantity=.3, max_positions=1, setup_score=score)]
    reference, _ = _strict(build, _reentry_frame(), dict(DAILY, entry_order_days=days))
    assert [t["entry_date"] for t in _rows(reference)[1]["trades"]] == ([] if case == "new_order" else [4])


def test_test_clock_strategy_beside_daily_on_a_grid_missing_an_hour_runs_on_rust():
    # Python evaluates the hourly strategy on its interval clock, where the missing 14:00 is a NaN bar; plan 543 row
    # 37(e): the core runs that test plan as a native clock (sessions.prepare), so the run stays on Rust.
    frame = _hourly(drop=["2024-01-08 14:00"])
    frame = frame[frame.index.get_level_values("symbol") == "B"]
    build = lambda: [AdvancedStrategy(name="H", side="long", entry_setup="ROC(C, 3) > 0", exit_rule="BarsHeld >= 3",
                                      entry_limit="L", qty_type="shares", quantity=50., setup_score="ROC(C, 5)"),
                     AdvancedStrategy(name="D", side="long", entry_setup="C < MA(C, 8)", exit_rule="False",
                                      entry_limit="L", decision_timeframe="1d", qty_type="percent", quantity=.3)]
    _strict(build, frame, HOURLY, capital=100_000.)
    # Without the Daily strategy the run is not clock-managed and stays on Rust.
    _strict(lambda: build()[:1], frame, HOURLY, capital=100_000.)


# ---------------------------------------------------------------- P7-F: commission formula fallback warnings

@pytest.mark.parametrize("fixed", [None, 1.0])
@pytest.mark.parametrize("formula, expression", [("C[20] * 0 + 1", "commission"),
                                                 ("Sum(C[25] * 0 + 0.01, BarsHeld)", "commission lifetime Sum")])
def test_non_finite_commission_formula_falls_back_to_scalar_with_python_warnings(formula, expression, fixed):
    # Python charges the scalar commission (CommissionFixed, else 0) when the formula is non-finite, and a
    # non-finite lifetime-Sum term counts 0 (D9); one warning per fill row. Early fills read C[20]/C[25] before the
    # data has them.
    closes = 100 + np.sin(np.arange(60) / 3) * 5
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 3",
                                      commission=formula, commission_fixed=fixed, qty_type="shares", quantity=10.,
                                      max_positions=1)]
    reference, candidate = _strict(build, _panel(closes), dict(DAILY, fee_model="commission"))
    for key in ("build_warning_details", "engine_warning_details", "warning_events", "fallback_events", "fallback_counts"):
        assert candidate.get(key) == reference.get(key), key
    fallbacks = [w for w in candidate["build_warning_details"] if w["handler"] == "commission_formula_eval"]
    # D9: a non-finite lifetime-Sum term is the Sum's neutral 0 (the formula is charged), not the scalar fallback.
    action = "fallback_to_scalar_commission" if expression == "commission" else "treat_term_as_zero"
    assert fallbacks and all(w["expression"] == expression and w["fallback_action"] == action
                             and w["message"] == "expression evaluated to non-finite value (nan)" for w in fallbacks)


# ---------------------------------------------------------------- P7-G: refusals real research work hits

def _late_and_early(frame):
    """One symbol lists late and another ends early, so a dense cache holds NaN rows at both ends (1d: 4 rows at
    the end, was 29: a held position there closes after 5 sessions without a bar, which the Rust core does not)."""
    symbols, dates = frame.index.get_level_values(1), frame.index.get_level_values(0)
    first, last = symbols.unique()[0], symbols.unique()[-1]
    return frame[~((symbols == first) & (dates < dates.unique()[20]))
                 & ~((symbols == last) & (dates > dates.unique()[-5]))]


@pytest.mark.parametrize("costs", [dict(entry_fee_rate=1.0, exit_fee_rate=2.5), dict(commission_rate=3.0),
                                   dict(entry_fee_rate=1.0, commission_fixed=1.0, realtest_cost_semantics=True),
                                   dict(per_strategy=True, entry_fee_rate=1.0, exit_fee_rate=2.0),
                                   dict(per_strategy=True, fee_model="price_impact", entry_fee_rate=1.0)])
@pytest.mark.parametrize("seed", [1, 4, 7, 10])
def test_commission_rates_match_python(seed, costs):
    # driver.py _commission_for: |shares| x price x bps / 1e4 + fixed (cents under RealTest cost semantics), with
    # entry/exit_commission_rate -> commission_rate -> global entry/exit_fee_rate per strategy.
    build, frame, options = _book(seed)
    costs = dict(costs)
    per_strategy = costs.pop("per_strategy", False)

    def priced():
        strategies = build()
        if per_strategy:
            strategies[0].commission_rate = 4.0
            strategies[1].entry_commission_rate, strategies[1].exit_commission_rate = 0.0, 7.0
            strategies[2].exit_commission_rate = 1.5
        return strategies
    if costs.get("fee_model", "commission") != "commission":
        # L2: a declared cost the fee model cannot charge is refused on both cores (it ran uncosted)
        for core in ("python", "rust"):
            with pytest.raises(ValueError, match="fee_model is 'price_impact'"):
                run_backtest(priced(), frame, 100_000., {**options, **costs, "core": core})
        return
    reference, _ = _strict(priced, frame, {**options, **costs}, capital=100_000.)
    commissions = [t["entry_commission"] + t["exit_commission"] for row in _rows(reference) for t in row["trades"]]
    assert sum(commissions) > 0


def test_invalid_strategy_commission_rate_stays_on_python():
    build, frame, options = _book(1)

    def invalid():
        strategies = build()
        strategies[0].commission_rate = True  # Python ignores a bool rate with a compile warning
        return strategies
    assert "commission_rate must be a finite nonnegative number" in _fallback(invalid, frame, options, 100_000.)


@pytest.mark.parametrize("seed", [2, 5, 8, 11])
def test_prebuilt_cache_input_runs_on_rust(seed):
    from photontest.engine.run import coerce_to_cache

    build, frame, options = _book(seed)
    frame = _late_and_early(frame)
    _, candidate = _strict(build, coerce_to_cache(frame), options, capital=100_000.)
    on_frame = run_backtest(build(), frame, 100_000., {**options, "core": "rust"})
    assert [row["equity_curve"] for row in _rows(on_frame)] == [row["equity_curve"] for row in _rows(candidate)]


def test_float64_cache_runs_on_rust_only_when_float32_keeps_its_values():
    from photontest.engine.run import coerce_to_cache

    build, frame, options = _book(3)
    exact = coerce_to_cache(frame, {"data_validation_mode": "strict"})
    exact.O, exact.H, exact.L, exact.C, exact.V = (np.asarray(m, dtype=np.float64)
                                                   for m in (exact.O, exact.H, exact.L, exact.C, exact.V))
    _strict(build, exact, options, capital=100_000.)
    wide = coerce_to_cache(frame)
    wide.C = np.asarray(wide.C, dtype=np.float64) + 1e-9
    wide.O, wide.H, wide.L = (np.asarray(m, dtype=np.float64) for m in (wide.O, wide.H, wide.L))
    wide.H, wide.L = np.maximum(wide.H, wide.C), np.minimum(wide.L, wide.C)
    assert "float32 does not keep exactly" in _fallback(build, wide, options, 100_000.)


@pytest.mark.parametrize("seed", [3, 6, 9, 12])
def test_alloc_uses_prev_close_equity_matches_python(seed):
    # Python sizes from the previous close's account already; the flag only changes alloc_base_mode='cash'.
    build, frame, options = _book(seed)
    _strict(build, frame, dict(options, alloc_uses_prev_close_equity=True), capital=100_000.)


def test_alloc_uses_prev_close_equity_with_cash_base_stays_on_python():
    build, frame, options = _book(3)
    reason = _fallback(build, frame, dict(options, alloc_uses_prev_close_equity=True, alloc_base_mode="cash"),
                       100_000.)
    assert "alloc_base_mode" in reason


@pytest.mark.parametrize("costs", [{}, dict(entry_fee_rate=1.0, exit_fee_rate=1.0)])
@pytest.mark.parametrize("seed", [1, 2, 5, 8, 13, 17])
def test_legacy_market_entry_sizes_at_its_setup_close_under_the_realtest_selector(seed, costs):
    # [PY] D11 _scheduled_order_price_anchor: without EntryTime (and without allocator_mode='realtest' timing
    # defaults) a market entry set up on the prior bar is sent at that bar's close, as NextOpen.
    build, frame, options = _book(seed)

    def legacy():
        strategies = build()
        for strategy in strategies:
            if strategy.entry_time == "next_open":
                strategy.entry_time = None
        return strategies
    options = {key: value for key, value in options.items() if key != "allocator_mode"}
    _strict(legacy, frame, {**options, **costs}, capital=100_000.)


def test_legacy_market_entry_percent_size_reads_the_setup_close():
    closes = 100. + np.arange(12.)
    frame = _panel(closes)
    frame["O"] = frame["C"] - 3.
    frame["L"] = frame["O"] - .5
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="BarNum == 3", exit_rule="BarsHeld >= 2",
                                      qty_type="percent", quantity=.5)]
    reference, _ = _strict(build, frame, dict(timeframe="1d", selector_mode="realtest"))
    assert reference["trades"][0]["shares"] == 5_000. / 102.  # D11: the setup close, not the fill bar's open 100


@pytest.mark.parametrize("column", ["ATR_5", "RSI_2", "MA_20", "ema_20", "EMA_20", "SMA_20"])
def test_data_column_named_like_an_indicator_reads_the_column(column):
    # [PY] D10 (run.py): a data column named like an indicator is the user's data and wins over the computed
    # indicator, with an info line (data_column_shadows_indicator); SMA_20 is no indicator name.
    closes = 100 + np.sin(np.arange(60) / 2) * 5
    frame = _panel(closes)
    frame[column] = 50.
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup=f"(C > {column}) & (C < C[1])",
                                      exit_rule="BarsHeld >= 1", qty_type="shares", quantity=1.)]
    _strict(build, frame, DAILY)


def _ema_frame():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2023-01-02", periods=160)
    frames = []
    for k in range(3):
        close = (30 + 10 * k) * np.exp(np.cumsum(rng.normal(0, .02, len(dates))))
        frame = pd.DataFrame(dict(O=close * (1 + rng.normal(0, .003, len(dates))), H=close * 1.02, L=close * .98, C=close,
                                  V=1000.), index=pd.MultiIndex.from_product([dates, [f"S{k}"]], names=["date", "symbol"]))
        # late listing, delisting (1d: 4 rows before the end, was 30: 5 sessions would close a held S2, data_ended)
        frames.append(frame.iloc[30:] if k == 1 else frame.iloc[:156] if k == 2 else frame)
    return pd.concat(frames).sort_index()


@pytest.mark.parametrize("setup, library", [("C > EMA(C, 20)", None), ("C < EMA(20)", None),
                                            ("EMA(C, 5) > EMA(C, 20)", None), ("C > EMA(H, 10) * 0.99", None),
                                            ("EMA(C - L, 5) > 0.3", None), ("C > EMA(C, 1)", None),
                                            ("C > X", {"X": "EMA(C, 15)"}), ("C > X", {"X": "EMA(H - 1, 15)"})])
def test_ema_matches_python(setup, library):
    # indicators_v2._ema_kernel: seed at the first value, a missing bar carries; precomputed EMA(C, n) is float32.
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup=setup, exit_rule="BarsHeld >= 2",
                                      setup_score="-ROC(C, 2)", max_positions=2, qty_type="percent", quantity=.3)]
    _strict(build, _ema_frame(), dict(DAILY, **({"library": library} if library else {})), capital=100_000.)


# ---------------------------------------------------------------- P7-I: wave 8 parity

@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize("field, rule", [("exit_stop", "if(Cash > 8500, 99.5, 95)"),
                                         ("exit_limit", "if(Cash > 8500, 100.5, 120)")])
def test_resting_level_reading_cash_is_set_before_another_symbols_intrabar_exit(field, rule, drop):
    # Q2 (b574e9ca3): A and B are held (cash 8,000); on row 4 A's stop at 95 fills only when its low reaches it,
    # freeing cash. B's level was set before the bar traded, so the freed cash moves it only from row 5.
    lows = [99.5] * 6
    lows[4] = 90. if drop else 99.5
    frame = pd.concat([_panel([100.] * 6, lows=lows, symbol="A"), _panel([100.] * 6, symbol="B")]).sort_index()
    build = lambda: [
        AdvancedStrategy(name="a", side="long", symbols=["A"], entry_setup="BarNum == 1", exit_rule="BarsHeld >= 9",
                         exit_stop="95", qty_type="shares", quantity=10.),
        AdvancedStrategy(name="b", side="long", symbols=["B"], entry_setup="BarNum == 1", exit_rule="BarsHeld >= 9",
                         qty_type="shares", quantity=10., **{field: rule})]
    reference, _ = _strict(build, frame, DAILY)
    exits = sorted((t["strategy"], t["exit_date"], t["exit_kind"]) for t in _rows(reference)[-1]["trades"])
    kind = field.removeprefix("exit_")
    assert [e for e in exits if e[2] in ("stop", "limit")] == ([("a", 4, "stop"), ("b", 5, kind)] if drop else [])


@pytest.mark.parametrize("nan_rows", ["all", "exit_only", "late_entry"])
@pytest.mark.parametrize("liquidate", [True, False])
def test_missing_round_step_warnings_match_python(nan_rows, liquidate):
    # Q9 (bc3a46f1b, 96b8fca74): a non-finite QtyRound/PriceRound step that a fill read is reported once per strategy,
    # field and symbol at its first row in fill order, closed trades first, then positions still open at the end.
    dates = pd.bdate_range("2025-01-06", periods=8)
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "symbol"])
    frame = pd.DataFrame({"O": 100., "H": 101., "L": 99., "C": 100., "V": 1e4}, index=index)
    rows = np.arange(len(frame)) // 2
    bbb = index.get_level_values("symbol") == "BBB"
    missing = {"all": bbb, "exit_only": bbb & (rows == 4), "late_entry": bbb & (rows >= 5)}[nan_rows]
    frame["step"] = np.where(missing, np.nan, 1.)
    exit_rule = "BarsHeld >= 2" if liquidate else "0"
    build = lambda: [AdvancedStrategy("A", "long", "BarNum == 1 or BarNum == 5", exit_rule, qty_type="shares",
                                      quantity_expr="10.5", qty_round="step", price_round="step / 100",
                                      entry_time="next_open", max_positions=2)]
    reference, candidate = _strict(build, frame, dict(DAILY, liquidate_on_end=liquidate))
    events = lambda result: [w for w in _rows(result)[0]["warning_events"] if w["handler"] == "round_step_missing"]
    assert events(candidate) == events(reference)
    # Held positions never re-enter, so without exits only the first entries read a step.
    assert bool(events(reference)) == (liquidate or nan_rows == "all")


@pytest.mark.parametrize("score", ["IIF(0, 0, 1000) - StratNum", "IIF(1 > 0, 5, 6)", "1000 - StratNum"])
@pytest.mark.parametrize("missing", ["late", "gap_day"])
def test_strategy_score_iif_nan_warnings_on_a_daily_clock_match_python(score, missing):
    # [PY] a daily-clock strategy without a candidate no longer evaluates its StrategyScore (it used to read symbol 0
    # at the visible day, where an IIF is NaN: a strategy_score_eval warning and score 0); a constant IIF is folded.
    days = pd.bdate_range("2024-01-02", periods=6)
    dates = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(24)])
    index = pd.MultiIndex.from_product([dates, ["AAA", "BBB"]], names=["date", "symbol"])
    close = 100. + np.sin(np.arange(len(index)) / 7.)
    frame = pd.DataFrame(dict(O=close, H=close + .5, L=close - .5, C=close, V=1e4), index=index)
    when, aaa = index.get_level_values("date"), index.get_level_values("symbol") == "AAA"
    hole = aaa & ((when < dates[30]) if missing == "late" else ((when >= dates[48]) & (when < dates[72])))
    frame.loc[hole, ["O", "H", "L", "C", "V"]] = np.nan
    frame.attrs.update(timeframe="1h", bar_label="start")
    build = lambda: [
        AdvancedStrategy(name="D", side="long", symbols=["BBB"], entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                         strategy_score=score, decision_timeframe="1d", qty_type="shares", quantity=1.),
        AdvancedStrategy(name="H", side="long", symbols=["BBB"], entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                         strategy_score=score, qty_type="shares", quantity=1.)]
    options = dict(timeframe="1h", bar_label="start", allocator_mode="realtest", selector_mode="realtest",
                   liquidate_on_end=True, time_index_guard="off")
    reference, candidate = _strict(build, frame, options)
    events = lambda result: [w for w in _rows(result)[0]["warning_events"] if w["handler"] == "strategy_score_eval"]
    assert events(reference) == []
    assert events(candidate) == events(reference)


@pytest.mark.parametrize("seed", [67, 158])
def test_entry_skipped_at_fill_is_allocated_again_by_the_reentry_pass(seed):
    # [PY] an order skipped at fill (EntrySkip on the live book) is not consumed: after another strategy's intrabar
    # exit on that symbol the re-entry pass allocates it again and it rests (sweep seeds 67/158, Extern(@s0, Shares)).
    _, frame, options, capital = corpus.hetero_session_case(seed)
    options = {k: v for k, v in options.items() if not k.startswith(("slippage_model", "_corpus_"))}
    # KNOWN_BUGS Daily-Intraday-1 case 5 (Rust-only), seed 67: s0's 1/28 S02 long holds one close (1/28) when
    # liquidated at the end, S02's last bar inside its 09:00 - 11:00 window being on 1/28; [PY] counts the empty days
    rust_only = [ExpectedDifference(candidate_values={"bars_held": 1}, predicate=lambda piece: (
        piece["strategy"] == "s0" and piece["symbol"] == "S02" and piece["entry_date"] == 98))] if seed == 67 else []
    _strict(lambda: corpus.hetero_session_case(seed)[0], frame, options, capital=capital, rust_only=rust_only)


def test_shared_exit_qty_reading_cash_is_set_before_another_symbols_intrabar_exit():
    # Q2 with the shared ExitQty (no ExitStopQty): two longs (cash 8,000) both stop at 95 on row 4. Both quantities were
    # set before the bar traded (full exits); the first exit's proceeds must not turn the second into a half exit.
    lows = [99.5] * 6
    lows[4] = 90.
    frame = pd.concat([_panel([100.] * 6, lows=lows, symbol="A"), _panel([100.] * 6, lows=lows, symbol="B")]).sort_index()
    build = lambda: [AdvancedStrategy(name=name, side="long", symbols=[symbol], entry_setup="BarNum == 1",
                                      exit_rule="BarsHeld >= 9", exit_stop="95", exit_qty="if(Cash > 8500, .5, 1)",
                                      qty_type="shares", quantity=10.) for name, symbol in (("a", "A"), ("b", "B"))]
    reference, _ = _strict(build, frame, DAILY)
    stops = sorted((t["strategy"], t["exit_date"], t["shares"]) for t in _rows(reference)[-1]["trades"]
                   if t["exit_kind"] == "stop")
    assert stops == [("a", 4, 10.), ("b", 4, 10.)]
