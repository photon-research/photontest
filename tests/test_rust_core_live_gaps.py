"""Live-book Rust gaps (LIVE_RUST_STEP_PLAN_2026-11-16 P1, G2-G6), each compared with the Python engine."""
import numpy as np
import pandas as pd
import pytest

from tests.rust_core_reference import python_carry_reference  # noqa: F401

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.dispatch import RustUnsupported
from photontest.engine.rust.spec import run

pytest.importorskip("photon_rust_core")


def _frame(symbols=("AAA", "BBB", "LATE", "DDD"), rows=60):
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    frames = []
    for i, symbol in enumerate(symbols):
        start = 10 if symbol == "LATE" else 0
        k = np.arange(rows - start)
        close = 40 + .15 * k * (i - 1.5) + 2 * np.sin(k * .3 * (i + 1))
        frames.append(pd.DataFrame({"date": dates[start:], "symbol": symbol, "O": close, "H": close + 1,
                                    "L": close - 1, "C": close, "V": 1000. + k}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _strategy(name="S", **fields):
    return AdvancedStrategy(**dict(name=name, side="long", entry_setup="C > 0", exit_rule="bars_held == 2",
                                   setup_score="C", qty_type="percent", quantity=0.2, max_positions=2) | fields)


def _match(strategies, options, frame=None):
    frame = _frame() if frame is None else frame
    reference = run_backtest(strategies, frame, 100_000, dict(options))
    candidate = run_backtest(strategies, frame, 100_000, {**options, "core": "rust"})
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in rows)
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    return reference


def test_strict_window_warmup_delays_the_rust_start_like_python():
    # G2: run.py starts at the largest strict-window lookback (MA 12 here) unless rt_execution_warmup=False.
    strategies = [_strategy(exit_rule="bars_held == 2 or C > 100 * MA(C,12)")]
    delayed = _match(strategies, {"rt_use_available_bars": False})
    undelayed = _match(strategies, {"rt_use_available_bars": False, "rt_execution_warmup": False})
    first = lambda result: min(trade["entry_date"] for trade in result["trades"])  # noqa: E731
    assert first(delayed) >= 12 > first(undelayed)


def test_strict_window_warmup_with_trackers_stays_on_python():
    strategies = [_strategy(entry_setup="C > MA(C,12)"), _strategy(name="T", is_tracker=True)]
    with pytest.raises(RustUnsupported, match="tracker"):
        run(strategies, _frame(), 100_000, {"rt_use_available_bars": False})


@pytest.mark.parametrize("formula", ["MA(C, min(bar_num, 4))", "Highest(H, min(bar_num, 4))",
                                     "Lowest(C, min(bar_num, 4))", "rt_ma(C, min(bar_num, 4))",
                                     "rt_percentrank(C, min(bar_num, 4))", "MA(min(bar_num, 4))"])
@pytest.mark.parametrize("field", ["setup_score", "entry_setup"])
def test_bar_count_window_in_a_strategy_field_reads_available_bars(formula, field):
    # min(BarNum, n) reads the bars available so far in strategy fields too, also with strict windows.
    fields = ({"entry_setup": "bar_num >= 2", "setup_score": formula} if field == "setup_score"
              else {"entry_setup": f"bar_num >= 2 and not IsNaN({formula})"})
    _match([_strategy(**fields)], {"rt_use_available_bars": False, "rt_execution_warmup": False})


@pytest.mark.parametrize("name", ["ROC30", "-ROC7", "MA20", "RSI14", "ATR7", "ADX5", "CCI9", "EMA10", "roc_30"])
def test_indicator_shorthand_names_lower_like_python(name):
    # G3: compiler.py reads ROC30 / roc_30 as the precomputed ROC(30).
    _match([_strategy(setup_score=name, entry_setup=f"{name} > 0 or {name} <= 0")], {})


def test_infinite_account_net_cap_is_the_default():
    # G4: driver.py's absent max_net_exposure is +inf.
    strategies = [_strategy(setup_score="ROC(C,5)"), _strategy(name="Short", side="short", setup_score="-ROC(C,5)")]
    _match(strategies, {"max_net_exposure": float("inf")})


@pytest.mark.parametrize("selection", ["default", "turns"])
@pytest.mark.parametrize("option,field", [(1, None), (99, None), (1, 3)])
def test_rt_max_per_turn_is_the_strategies_default(selection, option, field):
    # G5: compiler.py C.4 uses rt_max_per_turn when a strategy has no MaxPerTurn. At 20 % a position the cash runs
    # out: an entry cut to the ~1e-14 of cash an all-cash fill leaves is dust both engines drop (P7-T).
    first = _strategy(name="L", entry_setup="C > MA(C,3)", setup_score="ROC(C,5)", max_positions=4)
    if field is not None:
        first.max_per_turn = field
    second = _strategy(name="M", entry_setup="C > MA(C,5)", setup_score="-ROC(C,3)", max_positions=4)
    _match([first, second], {"allocator_mode": "realtest", "selector_mode": "realtest",
                             "rt_selection_mode": selection, "rt_max_per_turn": option})


def test_nonpositive_max_per_turn_admits_no_entry():
    # C23 (batch B): Rust admits no entry, as Python does
    _match([_strategy()], {"allocator_mode": "realtest", "selector_mode": "realtest", "rt_max_per_turn": 0})


def test_max_setups_reads_strategy_positions():
    # G6: compiler.py maps S.Positions to PosCount.
    strategies = [_strategy(name="L", entry_setup="C > MA(C,3)", exit_rule="bars_held == 4", setup_score="ROC(C,5)",
                            quantity=0.1, max_positions=8, max_setups="3 - S.Positions"),
                  _strategy(name="M", entry_setup="C < MA(C,3)", setup_score="ROC(C,3)", quantity=0.1)]
    _match(strategies, {"allocator_mode": "realtest", "selector_mode": "realtest"})


def test_shorthand_reads_a_supplied_canonical_column():
    # compiler.py canonicalizes MA20 to ma_20, which a supplied column of that name answers.
    frame = _frame()
    frame["ma_20"] = 100.0
    _match([_strategy(entry_setup="MA20 > 50")], {}, frame)


def test_noncanonical_underscored_shorthand_is_rejected_like_python():
    strategies = [_strategy(setup_score="ma_020")]
    with pytest.raises(Exception, match="ma_020"):
        run_backtest(strategies, _frame(), 100_000, {})
    with pytest.raises(Exception, match="ma_020"):
        run_backtest(strategies, _frame(), 100_000, {"core": "rust"})


def test_same_clock_data_item_keeps_the_strict_producer_window():
    # Data preparation aliases min(BarNum, n) to the producer's fixed indicator.
    _match([_strategy(entry_setup="not IsNaN(W)")],
           {"data_definitions": {"W": {"expression": "Highest(H,min(BarNum,4))", "bar_size": "1d"}},
            "rt_use_available_bars": False, "rt_execution_warmup": False})


def test_strict_window_warmup_with_a_library_extern_stays_on_python():
    # Preparation replaces Library Extern with a generated matrix before run.py collects the warm-up.
    options = {"library": {"n": 20, "e": 'Extern("AAA", MA(C,n))'}, "rt_use_available_bars": False}
    with pytest.raises(RustUnsupported, match="Library Extern"):
        run([_strategy(entry_setup="e > 0")], _frame(), 100_000, options)
