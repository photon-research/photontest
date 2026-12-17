"""E3a: formula-source StdDev in strategy fields and RealTest EMA-family windows in static price fields on the Rust
core, strictly against Python (ENGINE_PARITY_PLAN.md E3a)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.lower import lower
from tests.engine_corpus import result_items
from tests.rust_core_reference import python_carry_reference  # noqa: F401  (Python's carry fields for the compare)

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

DAILY = dict(allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True)


def _frame(periods=120, seed=11):
    """Prices with full float32 mantissas, a symbol with interior gaps and a late listing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=periods)
    frames = []
    for k, symbol in enumerate(("AAA", "BBB", "CCC", "DDD")):
        close = (40 + 9 * k) * np.exp(np.cumsum(rng.normal(0, .02, len(dates))))
        open_ = close * (1 + rng.normal(0, .01, len(dates)))
        high = np.maximum(open_, close) * (1 + rng.uniform(0, .015, len(dates)))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, .015, len(dates)))
        frame = pd.DataFrame({"O": open_, "H": high, "L": low, "C": close, "V": 1e6},
                             index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]))
        if symbol == "CCC":
            frame = frame.drop(index=[(dates[i], symbol) for i in (7, 8, 30, 55, 56, 57)])
        if symbol == "DDD":
            frame = frame.iloc[25:]
        frames.append(frame)
    return pd.concat(frames).sort_index()


def _trade_keys(rows):
    return [(t["symbol"], str(t["entry_date"]), str(t["exit_date"]), t["entry_price"], t["exit_price"], t["shares"])
            for row in rows if row["strategy_name"] != "PORTFOLIO" for t in row["trades"]]


def _strict(build, frame, options=DAILY, capital=100_000.):
    reference = result_items(run_backtest(build(), frame, capital, dict(options)))
    candidate = result_items(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    # exact: every fill date, price and size
    assert _trade_keys(candidate) == _trade_keys(reference)
    assert _trade_keys(reference)
    return reference, candidate


def _fallback_reason(build, frame, options=DAILY, capital=100_000.):
    rows = result_items(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert rows[0]["core_path"] == "python"
    return str(rows[0]["core_fallback"]["reason"])


# ---------------------------------------------------------------- RealTest windows in a static price field

ATR3 = "rt_inline_atr(C, 3, H, L, C, 0)"


@pytest.mark.parametrize("side,field,price", [
    ("long", "entry_limit", f"(C - 0.10 * {ATR3}) * 1.003"),
    ("long", "entry_limit", f"Max((C - 0.5 * {ATR3}) * 1.001, C * (1 - 0.10))"),
    ("long", "entry_stop", "(Highest(H, 3) + 0.75 * rt_inline_atr(C, 1, H, L, C, 0)) * 0.997"),
    ("short", "entry_limit", "(C + 0.2 * rt_inline_atr(C, 5, H, L, C, 0)) * 0.998"),
    ("long", "entry_limit", "C - rt_inline_atr(C, 5, H, L, C, 0, 0.01)"),
    ("long", "entry_limit", "C - 0.3 * rt_inline_atr(C, 4, H, L, C, 1)"),
    ("long", "entry_limit", "C - 0.3 * rt_stored_atr(C, 4, H, L, C, 0)"),
    ("long", "entry_limit", "rt_inline_ema(C, 5, C, 0) * 0.995"),
    ("long", "entry_limit", "rt_stored_ema(C, 5, C, 0) * 0.995"),
    ("long", "entry_limit", "C * (1 - rt_inline_rsi(C, 4, C, 0) / 2000)"),
    ("long", "entry_limit", "C * (1 - rt_stored_rsi(C, 4, C, 0) / 2000)"),
    ("long", "entry_limit", "C * (1 - rt_inline_rsif(C - O, 4, C, 0) / 2000)"),
    ("long", "entry_limit", "C * (1 - rt_stored_rsif(C - O, 4, C, 0) / 2000)"),
    ("long", "entry_limit", "C * (1 - rt_inline_adx(C, 3, H, L, C, 0) / 3000)"),
    ("long", "entry_limit", "C * (1 - rt_stored_adx(C, 3, H, L, C, 0) / 3000)"),
    ("long", "entry_limit", "C - 3 * rt_inline_ema(C - O, 3, C, 0)"),
])
def test_realtest_window_in_a_static_price_field(side, field, price):
    build = lambda: [AdvancedStrategy(name="W", side=side, entry_setup="C > O", exit_rule="BarsHeld >= 2",
                                      qty_type="percent", quantity=.2, max_positions=3, **{field: price})]
    _strict(build, _frame())


def test_realtest_window_price_needs_a_core_with_numpy_dot(monkeypatch):
    assert core.supports_numpy_dot
    monkeypatch.setattr(core, "supports_numpy_dot", False)
    build = lambda: [AdvancedStrategy(name="W", side="long", entry_setup="C > O", exit_rule="BarsHeld >= 2",
                                      qty_type="percent", quantity=.2, max_positions=3, entry_limit=f"C - {ATR3}")]
    assert "rt_inline_atr in a static price field needs a newer Rust core" in _fallback_reason(build, _frame())
    # a setup keeps running on that build, as before
    build = lambda: [AdvancedStrategy(name="W", side="long", entry_setup=f"{ATR3} > 0.5", exit_rule="BarsHeld >= 2",
                                      qty_type="percent", quantity=.2, max_positions=3)]
    rows = result_items(run_backtest(build(), _frame(), 100_000., {**DAILY, "core": "rust"}))
    assert rows[0]["core_path"] == "rust"


def test_realtest_window_price_lowers_with_float32_source_rounding():
    strategy = AdvancedStrategy(name="W", side="long", entry_setup="1", exit_rule="0",
                                entry_limit="C - rt_inline_ema(C - O, 3, C, 0)")
    program = lower([strategy], {})
    assert not program.refusals
    price = program.nodes[program.strategies[0]["entry_limit"]]  # C - window: float64, no rounding
    window = program.nodes[price.args[1]]
    assert window.op == "fn:rt_inline_ema"
    assert program.nodes[window.args[0]].op == "round32"  # C - O is a float32 subtraction in compile_static


# ---------------------------------------------------------------- StdDev of a formula in a strategy field

@pytest.mark.parametrize("fields", [
    dict(entry_setup="StdDev(C - O, 5) > 0.35"),
    dict(entry_setup="StdDev(C / C[1], 5) > 0.012"),
    dict(entry_setup="StdDev(C * 1.5, 4) > 0.9"),
    dict(entry_setup="StdDev((H - L) * 2, 6) > 1.4"),
    dict(entry_setup="StdDev(-(C - C[2]), 3) > 0.5"),
    dict(entry_setup="StdDev(C - O, 5) > 0.2", setup_score="StdDev(H - L, 7)"),
    dict(entry_setup="C > O", exit_rule="StdDev(C - O, 3) > 0.5"),
    dict(entry_setup="C > O", exit_rule="BarsHeld >= 4 or StdDev(C - O, 5) > 0.6"),
    dict(entry_setup="C > O", exit_rule="BarsHeld >= 2 and StdDev(C / C[1], 4) < 0.02"),
])
def test_stddev_of_a_formula(fields):
    fields = {"exit_rule": "BarsHeld >= 2", **fields}
    build = lambda: [AdvancedStrategy(name="S", side="long", qty_type="percent", quantity=.2, max_positions=3,
                                      **fields)]
    _strict(build, _frame())


def test_stddev_formula_lowering_rounds_static_float32_arithmetic_only():
    static = lower([AdvancedStrategy(name="S", side="long", entry_setup="StdDev(C - O, 5) > 1", exit_rule="0")], {})
    runtime = lower([AdvancedStrategy(name="S", side="long", entry_setup="1",
                                      exit_rule="BarsHeld > 2 or StdDev(C - O, 5) > 1")], {})
    for program, rounded in ((static, True), (runtime, False)):
        assert not program.refusals
        node = next(n for n in program.nodes if n.op == "fn:stddev")
        assert node.attr[:3] == (True, False, False)  # available bars, not the prepared indicator
        assert (program.nodes[node.args[0]].op == "round32") is rounded


REFUSED = "series:StdDev outside a prepared base-clock indicator or a strategy field's price arithmetic"


@pytest.mark.parametrize("setup,library", [
    ("StdDev(MA(C, 3), 5) > 0.2", {}),  # an indicator source
    ("StdDev(Spread, 5) > 0.2", {"Spread": "C - O"}),  # a Library item: [PY] reads its stored float64 matrix
    ("StdDev(Spread * C, 5) > 0.2", {"Spread": "C - O"}),
    ("StdDev(C - O, 5.5) > 0.2", {}),
    ("StdDev(C - O, 5) > BarsHeld", {}),  # eval_scalar with a source that is fine, but a count read elsewhere
])
def test_other_stddev_sources_keep_a_named_refusal(setup, library):
    program = lower([AdvancedStrategy(name="S", side="long", entry_setup=setup, exit_rule="0")], library)
    if setup.endswith("BarsHeld"):
        assert not program.refusals  # control: the runtime (eval_scalar) form is ported
    else:
        assert program.refusals == {REFUSED: 1} or REFUSED in program.refusals, program.refusals


def test_stddev_inside_a_library_item_is_ported():
    # row 9 (P2-b2): the Library post-process (indicators_v2._roll_std_2d over the symbol's own bars, the Library
    # availability); parity in tests/test_rust_core_stddev_series.py
    program = lower([AdvancedStrategy(name="S", side="long", entry_setup="X > 0.2", exit_rule="0")],
                    {"X": "StdDev(C - O, 5)"})
    assert not program.refusals, dict(program.refusals)


@pytest.mark.parametrize("field", ["exit_qty", "strategy_score"])
def test_stddev_formula_in_a_flattened_field_stays_refused(field):
    # compiler._compile_optional_expr flattens these fields; FlatExpr has no StdDev of a formula ([PY] raises)
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="1", exit_rule="BarsHeld > 1",
                                **{field: "StdDev(C - O, 5) * 0 + 50"})
    assert REFUSED in lower([strategy], {}).refusals


def test_refused_stddev_source_falls_back_to_python():
    build = lambda: [AdvancedStrategy(name="S", side="long", entry_setup="StdDev(Spread, 5) > 0.3",
                                      exit_rule="BarsHeld >= 2", qty_type="percent", quantity=.2, max_positions=3)]
    assert REFUSED in _fallback_reason(build, _frame(), {**DAILY, "library": {"Spread": "C - O"}})


# ---------------------------------------------------------------- C40: float64 cache values float32 does not keep

def _wide_cache(seed=4):
    """A float64 cache with full float64 prices and extras (no value is exact in float32), as research books build."""
    from photontest.shared_cache import SharedDataCache

    frame = _frame(seed=seed)
    dates = frame.index.get_level_values(0).unique()
    symbols = list(frame.index.get_level_values(1).unique())
    wide = {key: frame[key].unstack().reindex(index=dates, columns=symbols).to_numpy(np.float64) for key in "OHLCV"}
    wide["V"] = wide["V"] * 1.0000001
    close = wide["C"]
    rng = np.random.default_rng(seed)
    extras = {"sig": (rng.random(close.shape) < .3).astype(float),
              "level": close * (1 + rng.normal(0, .01, close.shape)),
              "known_shares": 25_000 / close}
    assert not np.array_equal(close.astype(np.float32).astype(np.float64), close, equal_nan=True)
    return SharedDataCache(**wide, all_dates=pd.DatetimeIndex(dates), symbols=symbols,
                           date_to_row={d: i for i, d in enumerate(dates)},
                           symbol_to_col={s: j for j, s in enumerate(symbols)}, dtype="float64",
                           extra_matrices=extras)


@pytest.mark.parametrize("side,fields", [
    ("long", dict(entry_setup="sig > 0", exit_rule="BarsHeld >= 2")),
    ("short", dict(entry_setup="sig > 0", entry_stop="level", setup_score="1", quantity_expr="known_shares",
                   qty_type="shares", exit_rule="BarsHeld >= 1", exit_time="this_close")),
    ("long", dict(entry_setup="sig > 0 and C > O", entry_limit="min(level, C * 0.999)", setup_score="C / O",
                  exit_rule="C > FillPrice * 1.01 or BarsHeld >= 3")),
    ("long", dict(entry_setup="sig > 0", entry_limit="C - (H - L) * 0.25", quantity_expr="known_shares * 0.5",
                  qty_type="shares", exit_limit="FillPrice * 1.004", exit_rule="BarsHeld >= 2",
                  entry_commission_rate=2., exit_commission_rate=1.)),
])
def test_float64_cache_with_values_float32_does_not_keep(side, fields):
    fields = {"qty_type": "percent", "quantity": .2, "max_positions": 3, **fields}
    build = lambda: [AdvancedStrategy(name="F", side=side, **fields)]
    options = {**DAILY, "fee_model": "commission"} if "entry_commission_rate" in fields else DAILY
    _strict(build, _wide_cache(), options)


def test_float64_cache_research_book_options():
    # the r96 research book's options (selector aside): cash account, balance and borrow interest, same-bar entry
    # and exit, known share counts, a stop entry at a float64 level. Python's result builder does not publish the
    # carry fields (interest_cash_flow, account_interest_curve); python_carry_reference adds them from its ledger.
    options = {**DAILY, "same_bar_entry_exit": True, "block_same_bar_reentry": True, "use_prev_bar_for_entries": True,
               "allow_multi_strategy_same_symbol": False, "allow_opposite_same_sym": False, "account_type": "cash",
               "fee_model": "commission", "account_interest_model": "balances_v1",
               "short_borrow_interest_rate_annual": .01, "cash_interest_rate_annual": .02, "return_portfolio": True}
    build = lambda: [AdvancedStrategy(name="short", side="short", entry_setup="sig > 0", entry_stop="level",
                                      setup_score="1", qty_type="shares", quantity_expr="known_shares",
                                      exit_rule="bars_held >= 1", exit_time="this_close", max_positions=20,
                                      max_setups=20, entry_commission_rate=2., exit_commission_rate=1.)]
    reference, candidate = _strict(build, _wide_cache(seed=9), options, capital=1e6)
    for left, right in zip(reference, candidate):
        assert left["equity_curve"] == right["equity_curve"]
        assert left["account_interest_curve"] == right["account_interest_curve"]
        # the reference total adds the engine's per-bar posted sums (rust_core_reference), as the core does
        assert left["interest_cash_flow"] == right["interest_cash_flow"]
    assert any(row["interest_cash_flow"] != 0 for row in reference)


@pytest.mark.parametrize("setup", ["sig > 0 and C > MA(C, 3)", "sig > 0 and StdDev(C - O, 3) > 0.1",
                                   "sig > 0 and rt_inline_atr(C, 3, H, L, C, 0) > 0.5", "sig > 0 and log(C) > 3"])
def test_float64_cache_with_other_reads_stays_on_python(setup):
    build = lambda: [AdvancedStrategy(name="F", side="long", entry_setup=setup, exit_rule="BarsHeld >= 2",
                                      qty_type="percent", quantity=.2, max_positions=3)]
    assert "float32 does not keep exactly" in _fallback_reason(build, _wide_cache())


# ---------------------------------------------------------------- canary: window sums vs NumPy's BLAS dot

@pytest.mark.parametrize("period", [2, 3, 4, 5, 10, 12, 13, 20, 50, 60, 200])
def test_window_sums_match_numpy_convolve(period):
    """Rust's inline EMA window sum (funcs.rs blas_dot, the OpenBLAS Haswell/Zen ddot order) against np.convolve on
    random data, through the existing evaluate binding; windows of 9 to 530 values (14 is all tail, 49 and 52 bracket
    50, 530 has many 16-wide blocks)."""
    from photontest.realtest_indicators import DEFAULT_EMA_PRECISION_PCT, _precision_weights

    rng = np.random.default_rng(period)
    n = 1200
    close = 50 + np.cumsum(rng.normal(0, 1, n)) + rng.random(n)
    strategy = AdvancedStrategy(name="K", side="long", entry_setup=f"rt_inline_ema(C, {period}, C, 0) > 0",
                                exit_rule="0")
    program = lower([strategy], {})
    node = program.nodes[program.strategies[0]["entry_setup"]].args[0]
    assert program.nodes[node].op == "fn:rt_inline_ema"
    t = (pd.bdate_range("2020-01-01", periods=n).as_unit("ns").asi8 // 1_000_000).astype(np.int64)
    (rust,) = core.evaluate(program.to_json(), [node], np.array([0, n], dtype=np.int64), t, close, close, close,
                            close, np.ones(n), 86_400_000)
    weights = _precision_weights(period, 2 / (period + 1), period, precision=DEFAULT_EMA_PRECISION_PCT)
    size = len(weights)
    expected = np.convolve(close, weights[::-1], mode="valid")
    actual = np.asarray(rust)[size - 1:]
    assert np.array_equal(actual, expected), (
        f"BLAS kernel differs from the Haswell/Zen kernel (window {size}): NumPy's np.convolve sums differ from "
        f"Rust's fixed order in {int(np.sum(actual != expected))} of {len(expected)} windows")
