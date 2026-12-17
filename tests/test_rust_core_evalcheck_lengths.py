"""Scalar Data aliases in available-bar window controls match preparation."""
import pytest

from photontest.engine.rust.evalcheck import check_expressions
from tests.test_rust_core_evalcheck import panel


@pytest.mark.parametrize("timeframe", ["1h", "1d"])
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("library_available", [False, True])
def test_scalar_data_aliases_in_available_bar_counts(timeframe, available, library_available):
    frame = panel(timeframe, rows=240)
    frame.attrs.update(timeframe=timeframe, bar_label="start")
    texts = ["WindowTop", "WindowBottom"]
    options = {
        "data_validation_mode": "off", "time_index_guard": "off", "use_library_data_block": True,
        "use_available_bars": available, "rt_library_use_available_bars": library_available,
        "data_definitions": {
            "Window": {"expression": "3", "bar_size": "1d"},
            "WindowTop": {"expression": "Highest(H,Min(BarNum,Window))", "bar_size": "1d"},
            "WindowBottom": {"expression": "Lowest(L,Min(BarNum,Window))", "bar_size": "1d"},
        },
    }
    if timeframe == "1d":
        # Preparation must succeed before the lowering refusal: this producer
        # compacts missing bars even when its declared clock equals the base.
        with pytest.raises(ValueError, match="Rust lowering refused:.*same-clock Data.*producer gap alignment"):
            check_expressions(texts, frame, base_timeframe=timeframe, options=options)
        return
    reports = check_expressions(texts, frame, base_timeframe=timeframe, options=options)
    assert all(report.passed for report in reports.values()), {k: v for k, v in reports.items() if not v.passed}


@pytest.mark.parametrize("availability", [{}, {"use_available_bars": False}, {"use_available_bars": True},
    {"use_available_bars": True, "rt_library_use_available_bars": False},
    {"use_available_bars": False, "rt_library_use_available_bars": True}])
def test_native_rt_windows_on_daily_clock(availability):
    frame = panel("1h", rows=240)
    frame.attrs.update(timeframe="1h", bar_label="start")
    reports = check_expressions(["rt_ma(V,3)", "Extern(~Daily,rt_ma(V,3))", "Extern(~Daily,rt_sum(V,3))"],
        frame, base_timeframe="1h", options={"data_validation_mode": "off", "time_index_guard": "off", **availability})
    assert all(report.passed for report in reports.values()), {k: v for k, v in reports.items() if not v.passed}
