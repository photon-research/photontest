"""T3: scheduled rebalance (rebalance_mode calendar/threshold, trim only) on the Rust core, strictly against Python.

The fixtures of test_p5_rebalance (which drive the Python loop directly) run here through run_backtest with
core="rust_only": each case runs on Rust (core_path == "rust") and matches the Python reference exactly
(compare_results kind="case", warnings equal). Shapes the port does not mirror fall back with their own reason.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")

from tests.test_rust_core_p7c import _book  # noqa: E402

OPTIONS = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
               qty_round_step=0, fee_model="commission", bar_core="off")
WARNING_KEYS = ("warning_events", "fallback_events", "fallback_counts", "engine_warning_details", "engine_warnings",
                "build_warning_details")


def _rows(result):
    return result if isinstance(result, list) else [result]


def _frame(prices, dates=None, symbols=None, **columns):
    """test_p5_rebalance._mats as a (date, symbol) frame: flat-within-bar OHLC on a per-symbol close path."""
    close = np.asarray(prices, dtype=np.float64)
    d, n = close.shape
    dates = pd.bdate_range("2024-01-02", periods=d) if dates is None else pd.DatetimeIndex(dates)
    symbols = symbols or [f"S{j}" for j in range(n)]
    frame = pd.DataFrame({"O": close.ravel(), "H": close.ravel() + .01, "L": close.ravel() - .01, "C": close.ravel(),
                          "V": 1e9}, index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]))
    for name, values in columns.items():
        frame[name] = np.asarray(values, dtype=np.float64).ravel()
    return frame


def _hold(name="p", side="long", quantity=100., **extra):
    """test_p5_rebalance._strat: enters every symbol on the first bar, holds until a trim or the end."""
    spec = dict(name=name, side=side, entry_setup="BarNum == 1", setup_score="1", entry_time="next_open",
                exit_rule="False", max_positions=4, qty_type="shares", quantity=quantity)
    spec.update(extra)
    return spec


def _strict(specs, frame, options, capital=1e5):
    build = lambda: [AdvancedStrategy(**spec) for spec in specs]  # noqa: E731
    reference = run_backtest(build(), frame, capital, dict(options))
    candidate = run_backtest(build(), frame, capital, {**options, "core": "rust_only"})
    assert all(row["core_path"] == "rust" for row in _rows(candidate))
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    for left, right in zip(_rows(reference), _rows(candidate)):
        for key in WARNING_KEYS:
            assert right.get(key, []) == left.get(key, []), key
    return reference, candidate


def _trims(result):
    return [t for row in _rows(result) for t in row.get("trades", []) if t.get("exit_kind") == "rebalance_trim"]


TWO = np.tile([50., 150.], (6, 1))
JAN_FEB = pd.date_range("2024-01-20", periods=40, freq="D")


def test_rebalance_on_rust_threshold():
    # test_threshold_trims_only_overweight_position: target 20% => 10% a position; S1 (15%) is trimmed to ~$10k.
    reference, _ = _strict([_hold()], _frame(TWO), {**OPTIONS, "rebalance_mode": "threshold",
                                                     "rebalance_threshold_pct": 2., "rebalance_target_weights": {"p": .2}})
    trims = _trims(reference)
    assert trims and {t["symbol"] for t in trims} == {"S1"}


def test_rebalance_on_rust_calendar():
    # test_calendar_trims_on_month_boundary: the monthly boundary (first February bar) trims S1.
    frame = _frame(np.tile([50., 150.], (40, 1)), dates=JAN_FEB)
    reference, _ = _strict([_hold()], frame, {**OPTIONS, "rebalance_mode": "calendar", "rebalance_frequency": "monthly",
                                               "rebalance_target_weights": {"p": .2}})
    trims = _trims(reference)
    assert trims and {t["symbol"] for t in trims} == {"S1"}
    assert {t["exit_date"] for t in trims} == {int(np.flatnonzero((JAN_FEB.month == 2) & (JAN_FEB.day == 1))[0])}


@pytest.mark.parametrize("prices, options", [
    (np.tile([90., 110.], (6, 1)), dict(rebalance_mode="threshold", rebalance_threshold_pct=3.,
                                        rebalance_target_weights={"p": .2})),  # inside the band
    (TWO, dict(rebalance_mode="threshold", rebalance_threshold_pct=2.)),  # equal weight: 100% target, no trim
    (TWO, dict(rebalance_mode="threshold", rebalance_target_weights={"other": .2})),  # no rebalanced strategy
])
def test_rebalance_fixtures_without_trims_on_rust(prices, options):
    reference, _ = _strict([_hold()], _frame(prices), {**OPTIONS, **options})
    assert not _trims(reference)


def _drift(d=60, n=3, seed=0, dates=None):
    rng = np.random.default_rng(seed)
    return _frame((20. + 15. * np.arange(n)) * np.exp(np.cumsum(rng.normal(0, .03, (d, n)), axis=0)), dates=dates)


CASES = {
    "weekly": ({}, dict(rebalance_mode="calendar", rebalance_frequency="weekly")),
    "quarterly": ({}, dict(rebalance_mode="calendar", rebalance_frequency="quarterly")),
    "default_frequency": ({}, dict(rebalance_mode="calendar")),
    "threshold_default_band": ({}, dict(rebalance_mode="threshold")),
    "short": (dict(side="short"), dict(rebalance_mode="threshold", rebalance_threshold_pct=1.)),
    "percent": (dict(qty_type="percent", quantity=.3), dict(rebalance_mode="threshold", rebalance_threshold_pct=1.)),
    "commission": (dict(commission="Shares * .01 + 1"), dict(rebalance_mode="calendar", rebalance_frequency="weekly")),
    "global_bps": ({}, dict(rebalance_mode="threshold", rebalance_threshold_pct=1., slippage_bps=7., open_slip_bps=3.,
                            close_slip_bps=5.)),
    "slippage_formula": (dict(slippage=".02"), dict(rebalance_mode="threshold", rebalance_threshold_pct=1.)),
    "close_slip": (dict(close_slip=".03", open_slip=".01"), dict(rebalance_mode="calendar",
                                                                rebalance_frequency="weekly")),
    "this_close": (dict(entry_time="this_close"), dict(rebalance_mode="threshold", rebalance_threshold_pct=1.)),
    "exit_rule": (dict(exit_rule="BarsHeld >= 7"), dict(rebalance_mode="threshold", rebalance_threshold_pct=.5)),
    "separate_cash": ({}, dict(rebalance_mode="threshold", rebalance_threshold_pct=1., shared_cash=False)),
    "price_round": (dict(price_round=".05"), dict(rebalance_mode="threshold", rebalance_threshold_pct=1.)),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_rebalance_variants_on_rust(name):
    extra, options = CASES[name]
    specs = [_hold("a", **{"quantity": 400., **extra}), _hold("b", **{"quantity": 150., **extra, "max_positions": 2})]
    weights = {"rebalance_target_weights": {"a": .12, "b": .06}} if "rebalance_target_weights" not in options else {}
    if name == "threshold_default_band":
        weights = {"rebalance_target_weights": {"a": .05, "b": .02}}
    reference, _ = _strict(specs, _drift(d=140, dates=pd.bdate_range("2024-01-02", periods=140)) if name == "quarterly"
                           else _drift(), {**OPTIONS, **weights, **options})
    assert _trims(reference)


def test_rebalance_tracker_is_not_rebalanced_on_rust():
    specs = [_hold("a", quantity=400.), _hold("t", quantity=400., is_tracker=True)]
    reference, _ = _strict(specs, _drift(), {**OPTIONS, "rebalance_mode": "threshold", "rebalance_threshold_pct": 1.,
                                             "rebalance_target_weights": {"a": .1, "t": .1}})
    assert _trims(reference) and {t.get("tracker", False) for t in _trims(reference)} == {False}


def test_rebalance_dividends_on_rust():
    dividend = np.zeros((60, 3))
    dividend[[10, 30], :] = .5
    frame = _drift()
    frame["dividend"] = dividend.ravel()
    reference, _ = _strict([_hold("a", quantity=400.)], frame, {
        **OPTIONS, "rebalance_mode": "threshold", "rebalance_threshold_pct": 1., "rebalance_target_weights": {"a": .1},
        "corporate_action_policy": "raw_with_separate_actions", "adjustment_policy": "raw"})
    assert _trims(reference)


def test_rebalance_hourly_calendar_on_rust():
    days = pd.bdate_range("2024-01-02", periods=25)
    dates = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(10, 17)])
    frame = _drift(d=len(dates), dates=dates)
    frame.attrs.update(timeframe="1h", bar_label="end")
    reference, _ = _strict([_hold("a", quantity=400.)], frame, {
        **OPTIONS, "timeframe": "1h", "bar_label": "end", "time_index_guard": "off", "rebalance_mode": "calendar",
        "rebalance_frequency": "weekly", "rebalance_target_weights": {"a": .1}})
    assert _trims(reference)


def _rebalance_options(seed):
    rng = np.random.default_rng(77_000 + seed)
    options = {"rebalance_mode": "calendar" if seed % 2 else "threshold"}
    if seed % 2:
        options["rebalance_frequency"] = str(rng.choice(["weekly", "monthly", "quarterly"]))
    else:
        options["rebalance_threshold_pct"] = float(rng.choice([.5, 1., 3.]))
    if rng.random() < .7:
        options["rebalance_target_weights"] = {f"s{si}": float(rng.choice([.03, .08, .2])) for si in range(3)
                                               if rng.random() < .8}
    return options


@pytest.mark.parametrize("seed", range(1, 11))
def test_rebalance_on_p7h_books(seed):
    # P7-H books (resting price orders, ThisClose and market entries, group and symbol caps) with a rebalance.
    build, frame, options = _book(seed)
    reference = run_backtest(build(), frame, 100_000., {**options, **_rebalance_options(seed)})
    candidate = run_backtest(build(), frame, 100_000., {**options, **_rebalance_options(seed), "core": "rust_only"})
    assert all(row["core_path"] == "rust" for row in _rows(candidate))
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    for left, right in zip(_rows(reference), _rows(candidate)):
        for key in WARNING_KEYS:
            assert right.get(key, []) == left.get(key, []), key


# Row 48: shapes that refused before now run on Rust with Python's warnings, fallback values and trims.
INVALID = {  # driver.py P5 Slice B: warn and use the fallback value (the first three disable the rebalance)
    "invalid_mode": dict(rebalance_mode="calender"),
    "invalid_weights": dict(rebalance_target_weights=[.1]),
    "invalid_weights_string": dict(rebalance_target_weights="a"),
    "invalid_frequency": dict(rebalance_mode="calendar", rebalance_frequency="daily"),  # monthly
    "invalid_threshold": dict(rebalance_threshold_pct=-1.),  # 5%
    "nan_threshold": dict(rebalance_threshold_pct="abc"),
}


@pytest.mark.parametrize("shape", sorted(INVALID))
def test_rebalance_invalid_values_warn_on_rust(shape):
    options = {**OPTIONS, "rebalance_mode": "threshold", "rebalance_threshold_pct": 1.,
               "rebalance_target_weights": {"a": .03}, **INVALID[shape]}
    reference, _ = _strict([_hold("a", quantity=400.)], _drift(), options)
    handlers = [w["handler"] for w in _rows(reference)[0]["warning_events"]]
    assert any(h.startswith("rebalance_") for h in handlers), handlers
    assert bool(_trims(reference)) == (shape in ("invalid_frequency", "invalid_threshold", "nan_threshold"))


def _split_frame(row=30, ratio=2.):
    frame = _drift()
    frame["split_ratio"] = np.where(np.arange(len(frame)) // 3 == row, ratio, 1.)
    return frame


@pytest.mark.parametrize("mode", ["threshold", "calendar"])
def test_rebalance_with_splits_on_rust(mode):
    # a split mid-run: the trims before and after it use the split-adjusted shares and the raw close
    options = {**OPTIONS, "rebalance_mode": mode, "rebalance_threshold_pct": 1., "rebalance_frequency": "weekly",
               "rebalance_target_weights": {"a": .1}, "corporate_action_policy": "raw_with_separate_actions",
               "adjustment_policy": "raw"}
    reference, _ = _strict([_hold("a", quantity=400.)], _split_frame(), options)
    assert _trims(reference)
    assert any(t.get("split_adjusted") or t["entry_date"] < 30 < t["exit_date"] for row in _rows(reference)
               for t in row["trades"])  # a position held through the split


@pytest.mark.parametrize("fields", [dict(exit_trade_value="C * 1.01"), dict(entry_trade_value="O * .99"),
                                    dict(entry_trade_value="O", exit_trade_value="(H + L) / 2")])
def test_rebalance_with_trade_values_on_rust(fields):
    options = {**OPTIONS, "rebalance_mode": "threshold", "rebalance_threshold_pct": 1.,
               "rebalance_target_weights": {"a": .1}}
    reference, _ = _strict([_hold("a", quantity=400., **fields)], _drift(), options)
    assert _trims(reference)


@pytest.mark.parametrize("seed,family", [(0, "open"), (1, "mixed")])
def test_rebalance_with_coarse_symbols_refuses(seed, family):
    # [PY] trims a Daily-only symbol on any fine row at its carried published mark (seed 0: at 08:30 at the day's
    # open, where the core would trim at the Daily close): a narrow, named refusal
    from photontest.engine.core import corpus
    from tests.test_rust_core_target import _assert_refused

    strategies, frame, options, capital = corpus.coarse_case(seed, family)
    options = {**options, "rebalance_mode": "threshold", "rebalance_threshold_pct": .5,
               "rebalance_target_weights": {st.name: .02 for st in strategies}}
    _assert_refused(corpus.coarse_case(seed, family)[0], frame, capital, options,
                    "rebalance_mode with Daily-only coarse symbols")


def _short_target(expr="-150"):
    return dict(name="t", side="long", position_mode="target", entry_setup="", exit_rule="", quantity_expr=expr,
                qty_type="shares", entry_time="next_open", exit_time="next_open", symbols=["S2"])


@pytest.mark.parametrize("options", [
    dict(rebalance_mode="threshold", rebalance_threshold_pct=.5, rebalance_target_weights={"a": .1}),
    # equal default weights: the target sleeve counts (a gets 1/2) but is never trimmed
    dict(rebalance_mode="calendar", rebalance_frequency="weekly"),
], ids=["weights", "equal_weights"])
def test_rebalance_beside_target_sleeves_on_rust(options):
    # R4.1: the rebalance equity marks the short target holding by its own side, not the strategy's declared long
    # the sleeves trade apart (an opposite holding on one symbol is refused by default)
    specs = [_hold("a", quantity=400. if "rebalance_target_weights" in options else 1600., symbols=["S0", "S1"]),
             _short_target()]
    reference, _ = _strict(specs, _drift(), {**OPTIONS, **options})
    assert _trims(_rows(reference)[0]) and not _trims(_rows(reference)[1])  # the target sleeve is never trimmed
    assert any(f["signed_quantity"] < 0 for f in _rows(reference)[1]["target"]["fills"])  # the short target holding


def test_rebalance_needs_a_core_that_has_it(monkeypatch):
    # A Rust core built before T3 would ignore the rebalance spec: the glue refuses unless the core says it has it.
    monkeypatch.delattr(core, "supports_rebalance", raising=False)
    options = {**OPTIONS, "rebalance_mode": "threshold", "rebalance_threshold_pct": 1., "rebalance_target_weights": {"p": .2}}
    candidate = run_backtest([AdvancedStrategy(**_hold())], _frame(TWO), 1e5, {**options, "core": "rust"})
    assert _rows(candidate)[0]["core_path"] == "python"
    assert "rebuild the Rust core" in _rows(candidate)[0]["core_fallback"]["reason"]
