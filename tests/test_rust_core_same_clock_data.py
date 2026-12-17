"""G7 safety stage: a Data item declared on the base clock (bar_size 1d on daily bars, 1h on hourly bars) on the Rust core.

[PY] prepares every Data item on its producer clock, also when it equals the base (expression_preparation.py
bind_contexts -> register(producer_clock)). Its producer bars are the base rows whose O, H, L, C and V are all finite
(strategy_clock.aggregate_daily_cache, _scheduled_period_aggregates); nothing is compacted: windows run over the
union rows with the producer's availability setting. A `Min(BarNum, n)` count reads the producer's fixed indicator
(tf_resolve._bind_available_bar_aliases), as on a clocked producer.

The Rust lowering follows [PY]'s producer plan (photontest/engine/rust/producer_plan.py): the item is lowered on the
producer with the producer's kernels (float64, a fifth series attribute; formula windows with available bars; Sum as
the producer evaluator's float32 roll_sum_2d; `*_avail` as the fixed indicator; BarNum NaN without a bar) and read
published (NaN where the symbol has no bar). Outside the plan (evalcheck's Library probes) the item is read raw and
its `*_avail` aliases stay refused.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.evalcheck import check_expressions
from photontest.engine.rust.lower import lower
from tests.rust_core_codex_g7_cases import exact

pytest.importorskip("photon_rust_core")

AVAILABILITY = [{"use_available_bars": False, "rt_library_use_available_bars": False},
                {"use_available_bars": False, "rt_library_use_available_bars": True},
                {"use_available_bars": True, "rt_library_use_available_bars": False},
                {"use_available_bars": True, "rt_library_use_available_bars": True}]


def gappy_panel(timeframe, rows=80):
    """AAA misses rows 15, 16 and 39; LATE lists at row 9 and misses row 29; GONE leaves for rows 30-41 and returns.
    Every row with a price is a full bar: a priced row without volume (not a producer bar) is invalid data that a
    Rust run refuses at its data boundary (spec._validate_source)."""
    dates = pd.date_range("2024-01-01", periods=rows, freq="h" if timeframe == "1h" else "D")
    frames = []
    for i, (symbol, start, missing) in enumerate([("AAA", 0, [15, 16, 39]), ("LATE", 9, [20]),
                                                   ("GONE", 0, list(range(30, 42)))]):
        k = np.arange(rows - start)
        c = 30 + .17 * k + 2.3 * np.sin(k * .71 + i)
        f = pd.DataFrame({"date": dates[start:], "symbol": symbol, "O": c + .13, "H": c + 1.1 + .2 * np.cos(k),
                          "L": c - .9, "C": c, "V": 1000. + k})
        f = f.drop(index=[m for m in missing if m < len(f)])
        frames.append(f)
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe=timeframe, bar_label="start")
    return frame


def bars_only(name):
    """The item on the rows with a producer bar, NaN elsewhere."""
    return f"If(IsNaN(C), NaN, {name})"


ALIAS = "window:same-clock Data available-bar alias needs producer gap alignment"  # outside the producer plan
LIBRARY_COUNT = "window:a Library count reads a Data item"

# A same-clock Data item read by a strategy field and what the lowering does with it: None runs on Rust.
EXPRESSIONS = {
    "Highest(H,Min(BarNum,Window))": None, "Lowest(L,Min(BarNum,Window))": None, "MA(C,Min(BarNum,Window))": None,
    "Highest(H,Min(BarNum,3))": None, "highest_h_3_avail": None, "ma_dollar_5_avail": None,
    "MA(C,5)": None, "MA(V*C,5)": None, "ROC(C,5)": None, "ATR(5)": None, "RSI(5)": None,
    "Sum(C,5)": None, "StdDev(C,5)": None, "EMA(C,5)": None, "ADX(5)": None, "CCI(5)": None,
    "Highest(C+1,5)": None, "rt_ma(C,5)": None, "rt_sum(C,5)": None, "PercentRank(C,5)": None,
    "PercentRank(C,4)": None, "Sum(C-O,3)": None, "MA(C/V,4)": None, "RSI(C-O,4)": None,
    "Highest(H,5)": None, "Lowest(L,5)": None, "Highest(H,Window)": None, "C": None, "H-L": None, "C[1]": None,
    "rt_stored_atr(C, 5, H, L, C, 1)": None, "rt_stored_rsi(C, 5, C, 0)": None, "Max(C,O)": None,
}
# Library probes (evalcheck: lower(producer_plan=False), the item read as a Library item without the field rewrite)
# keep the old same-clock path, where the alias forms stay refused
ALIAS_FORMS = ("Highest(H,Min(BarNum,Window))", "Lowest(L,Min(BarNum,Window))", "MA(C,Min(BarNum,Window))",
               "highest_h_3_avail", "ma_dollar_5_avail")


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
@pytest.mark.parametrize("text", list(EXPRESSIONS))
def test_same_clock_data_item_lowering(timeframe, text):
    definitions = {"Window": {"expression": "5", "bar_size": timeframe}, "X": {"expression": text, "bar_size": timeframe}}
    strategy = AdvancedStrategy(name="L", side="long", entry_setup="X > 0", exit_rule="bars_held >= 1")
    program = lower([strategy], {}, data_definitions=definitions, base_timeframe=timeframe)
    reason = EXPRESSIONS[text]
    if reason is None:
        assert not program.refusals, dict(program.refusals)
    else:
        assert any(reason in refusal for refusal in program.refusals), dict(program.refusals)


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
@pytest.mark.parametrize("availability", AVAILABILITY)
def test_same_clock_data_items_read_the_producer_bars(timeframe, availability):
    names = {f"X{i}": text for i, text in enumerate(text for text, reason in EXPRESSIONS.items()
                                                    if reason is None and text not in ALIAS_FORMS)}
    options = {"data_validation_mode": "off", "time_index_guard": "off", "use_library_data_block": True,
               **availability,
               "data_definitions": {"Window": {"expression": "5", "bar_size": timeframe},
                                    **{name: {"expression": text, "bar_size": timeframe} for name, text in names.items()}}}
    reports = check_expressions([bars_only(name) for name in names], gappy_panel(timeframe),
                                base_timeframe=timeframe, options=options, exact=True)
    assert all(report.passed and report.max_relative_difference == 0. for report in reports.values()), \
        {k: v for k, v in reports.items() if not v.passed}


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
def test_same_clock_data_bar_number_counts_producer_bars(timeframe):
    options = {"data_validation_mode": "off", "time_index_guard": "off",
               "data_definitions": {"Count": {"expression": "BarNum", "bar_size": timeframe},
                                    "Late": {"expression": "If(BarNum > 3, C, 0)", "bar_size": timeframe}}}
    reports = check_expressions([bars_only("Count"), bars_only("Late")], gappy_panel(timeframe),
                                base_timeframe=timeframe, options=options, rel=0.)
    assert all(report.passed for report in reports.values()), reports


RT = {"allocator_mode": "realtest", "liquidate_on_end": True, "rt_execution_warmup": False}


@pytest.mark.parametrize("alias", [True, False])
@pytest.mark.parametrize("availability", AVAILABILITY)
def test_same_clock_data_items_in_a_daily_backtest(alias, availability):
    # Indicator reads cross gaps with both a fixed lookback and an available-bar count.
    count = "Min(BarNum,Lookback)" if alias else "Lookback"
    definitions = {"Lookback": {"expression": "4", "bar_size": "1d"},
                   "Ratio": {"expression": "1.11", "bar_size": "1d"},
                   "Pump": {"expression": f"Highest(H,{count})/Lowest(L,{count}) > Ratio", "bar_size": "1d"},
                   "Top": {"expression": f"Highest(H,{count})", "bar_size": "1d"}}
    strategy = AdvancedStrategy(name="G7", side="long", entry_setup="Pump[1] == 0 and C > O - 1 and Top[1] > 0",
                                exit_rule="bars_held >= 2", setup_score="Top[1] - C",
                                qty_type="percent", quantity=0.3, max_positions=2)
    gap = AdvancedStrategy(name="G7gap", side="long", entry_setup="Top[1] > 0", exit_rule="bars_held >= 1",
                           qty_type="percent", quantity=0.1, max_positions=3)
    references = exact([strategy, gap], gappy_panel("1d"), {**RT, **availability, "data_definitions": definitions})
    assert all(reference["trades"] for reference in references)


@pytest.mark.parametrize("count", ["Min(BarNum,Window)", "Window"])
@pytest.mark.parametrize("setup", ["Top > 0", "DeclaredTop > 0", "C > 0"])
def test_library_counts_from_data_items_stay_on_python(count, setup):
    from photontest.expr_eval import ExpressionError

    library = {"Top": f"Highest(H,{count})"}
    definitions = {"Window": {"expression": "3", "bar_size": "1d"}, "DeclaredTop": {"expression": "Top", "bar_size": "1d"}}
    strategy = AdvancedStrategy(name="L", side="long", entry_setup=setup, exit_rule="bars_held >= 2")
    program = lower([strategy], library, data_definitions=definitions, base_timeframe="1d")
    assert any(LIBRARY_COUNT in refusal for refusal in program.refusals), program.refusals
    options = {"allocator_mode": "realtest", "library": library, "data_definitions": definitions}
    for core in ("python", "rust"):
        with pytest.raises(ExpressionError, match="count must be a constant"):
            run_backtest([strategy], gappy_panel("1d"), 100_000, {**options, "core": core})


# Available-bar counts in base-clock fields beside clock bindings.

@pytest.mark.parametrize("field,text", [
    ("setup_score", "ma_dollar_5_avail"),
    ("setup_score", "MA(V * C, Min(BarNum, 5))"),
    ("entry_setup", "100 * (C - Lowest(C, Min(BarNum, 12))) / C > 2"),
    ("entry_setup", "C > Highest(H, Min(BarNum, 6))[1] - 1"),
    ("entry_setup", "C > rt_ma(C, Min(BarNum, 5))"),
])
@pytest.mark.parametrize("availability", AVAILABILITY)
@pytest.mark.parametrize("binding", ["data", "extern", None])
def test_available_bar_counts_beside_clock_bindings(field, text, availability, binding):
    # With any expression clock binding [PY] evaluates a base-clock strategy's fields on a producer
    # (expression_preparation.py real_context_bindings -> _rewrite_clock_market_nodes), where an *_avail name is the
    # producer's fixed indicator; without one they are the base path's available-bar windows. Rust follows both;
    # an rt_ma count on the producer is [PY]'s post-process with available bars over the physical bars (row 9).
    fields = {"entry_setup": "C > 0", "setup_score": "C", field: text}
    strategy = AdvancedStrategy(name="F", side="short", exit_rule="bars_held >= 2", qty_type="percent",
                                quantity=0.2, max_positions=2, **fields)
    options = {**RT, **availability}
    if binding == "data":
        options["data_definitions"] = {"Unused": {"expression": "1", "bar_size": "1d"}}
    elif binding == "extern":
        options["library"] = {"Trigger": "Extern(~Daily,C)"}
    references = exact([strategy], gappy_panel("1d"), options)
    assert references[0]["trades"]
