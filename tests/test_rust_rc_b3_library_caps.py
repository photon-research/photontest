"""Row 54: the SetupSkip exposure guards `NetExp > maxlongnetexposure` / `NetExp < -maxshortnetexposure` over a cap
matrix, on the Rust core, exactly against the Python loop (bar_core="off").

[PY] compiler.py _canonical_exposure_cap_guard strips such an OR branch of the SetupSkip into the RealTest allocator
when the allocator enforces it (options.realtest_allocator_enforces_setup_skip_exposure_guards: the RealTest selector
with use_library_data_block, full_rt_compatibility or exposure_mode "weight") and the cap matrix is the same on every
symbol. The allocator then reads the cap's first column at the SetupSkip's formula row (driver.py
_rt_allocator_setup_skip_cap_ratios_for_bar); an invalid cell (NaN, negative) falls back to the scalar option
max_long_net_exposure / max_short_net_exposure with an "exposure_cap_value" warning per bar it is read on. Rust
evaluates the formula as written, which is the same test on valid cells; a symbol-variant matrix is not stripped and
both engines evaluate the formula, as they do for every strategy on a strategy clock (Python's clock preparation
rewrites its SetupSkip before the compiler, so nothing is stripped). At an invalid cell of a stripped guard's cap
column the core reads the same scalar (spec.py fills it in; Python's per-allocation-bar warnings are not mirrored),
unless another formula still reads that column; that and a Library formula cap (its cells are only known in the core)
refuse by name. The base core refused every use_library_data_block matrix cap by name and
ran the full_rt_compatibility case with invalid cells without the fallback (the red run).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

REFUSAL = "a stripped SetupSkip exposure guard over"


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _warnings(result):
    return [[json.dumps(item, sort_keys=True, default=str) for key in ("engine_warning_details", "warning_events")
             for item in row.get(key) or ()] for row in _rows(result)]


def _python(build, frame, options):
    return run_backtest(build(), frame.copy(), 100_000., {**options, "core": "python", "bar_core": "off"})


def _strict(build, frame, options, warnings=True):
    reference = _python(build, frame, options)
    candidate = run_backtest(build(), frame.copy(), 100_000., {**options, "core": "rust"})
    fallback = next((row["core_fallback"] for row in _rows(candidate) if row.get("core_fallback")), None)
    assert fallback is None, fallback
    assert all(row.get("core_path") == "rust" for row in _rows(candidate))
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text() + " | " + "; ".join(report.accounting_errors)
    if warnings:
        assert _warnings(reference) == _warnings(candidate)
    for expected, actual in zip(_rows(reference), _rows(candidate)):
        assert actual.get("refused_entries") == expected.get("refused_entries")
    return reference


def _refused(build, frame, options, text):
    candidate = run_backtest(build(), frame.copy(), 100_000., {**options, "core": "rust"})
    fallback = next((row["core_fallback"] for row in _rows(candidate) if row.get("core_fallback")), None)
    assert fallback is not None and text in fallback["reason"], fallback
    reference = _python(build, frame, options)
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    assert _warnings(reference) == _warnings(candidate)
    return reference


def _trades(result):
    return sorted((row["strategy_name"], t["symbol"], str(t["entry_date"]), float(t["shares"]))
                  for row in _rows(result) if row.get("strategy_name") != "PORTFOLIO" for t in row.get("trades") or ())


def _frame(periods=80, freq=None):
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2024-01-02", periods=periods) if freq is None else pd.date_range(
        "2024-01-01", periods=periods, freq=freq)
    symbols = [f"S{i}" for i in range(4)]
    close = (100 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(dates), len(symbols))), axis=0))).ravel()
    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    open_ = close * (1 + rng.normal(0, .003, close.size))
    high, low = (close * 1.01, close * 0.99) if freq is None else (np.maximum(open_, close) * 1.01,
                                                                    np.minimum(open_, close) * 0.99)
    frame = pd.DataFrame(dict(O=open_, H=high, L=low, C=close, V=1e6), index=index)
    frame.attrs.update(timeframe="1d" if freq is None else "1h")
    return frame


def _caps(frame, long_=None, short=None, variant=False, nan_rows=(), nan_symbol=None):
    """Per-row caps, the same on every symbol unless `variant`; NaN on `nan_rows` (of one symbol, or all)."""
    frame = frame.copy()
    rows = frame.index.get_level_values(0).factorize()[0]
    k = frame.index.get_level_values(1).str[1:].astype(int).to_numpy()
    long_ = np.where(rows % 7 < 3, 0.05, 0.6) if long_ is None else np.full(len(frame), long_)
    short = np.where(rows % 5 < 2, 0.05, 0.5) if short is None else np.full(len(frame), short)
    if variant:
        long_ = long_ * (1.0 + 0.1 * k)
    hole = np.isin(rows, nan_rows) & ((k == nan_symbol) if nan_symbol is not None else True)
    frame["maxlongnetexposure"] = np.where(hole, np.nan, long_)
    frame["maxshortnetexposure"] = short
    return frame


def _strategies(**over):
    common = dict(qty_type="percent", quantity=0.3, max_positions=4, exit_rule="BarsHeld >= 3") | over
    return [AdvancedStrategy(name="L", side="long", entry_setup="C > C[1]", setup_score="C / C[1]",
                             setup_skip="NetExp > maxlongnetexposure", **common),
            AdvancedStrategy(name="S", side="short", entry_setup="C < C[1]", setup_score="C[1] / C",
                             setup_skip="NetExp < -maxshortnetexposure", **common)]


def _options(**extra):
    return {"allocator_mode": "realtest", "selector_mode": "realtest", "liquidate_on_end": True, "qty_round_step": 0,
            "exposure_mode": "weight", "max_long_net_exposure": 1.0, "max_short_net_exposure": 1.0,
            "use_library_data_block": True, "library": {}, "include_refused_entries": True, **extra}


def _binds(frame, options, reference):
    # the guards bind: with caps that never block, the trades differ
    loose = _python(_strategies, _caps(frame, long_=10.0, short=10.0), options)
    assert _trades(loose) != _trades(reference)


def test_symbol_invariant_input_caps_run():
    # both guards stripped by [PY] (the caps are the same on every symbol, every cell valid): Rust's formula is the
    # allocator's test
    frame = _frame()
    reference = _strict(_strategies, _caps(frame), _options())
    _binds(frame, _options(), reference)


def test_symbol_variant_caps_with_an_invalid_cell_are_not_stripped():
    # the long cap differs by symbol, so [PY] keeps the clause in the SetupSkip: a NaN cell of the first symbol is
    # `NetExp > NaN` (false) in both engines, no scalar fallback and no warning
    frame = _frame()
    capped = _caps(frame, variant=True, nan_rows=range(0, 80, 11), nan_symbol=0)
    reference = _strict(_strategies, capped, _options())
    assert not any("exposure_cap_value" in item for row in _warnings(reference) for item in row)
    _binds(frame, _options(), reference)


def _fallback(build, frame, options):
    # [PY] reads the scalar option at an invalid cell and warns per allocation bar; the core reads the same scalar
    # there (spec.py _check_exposure_guard_caps), equal trades; only Python's exposure_cap_value warnings are its own
    reference = _strict(build, frame, options, warnings=False)
    assert any("exposure_cap_value" in item for row in _warnings(reference) for item in row)
    return reference


def test_invalid_cell_of_a_stripped_guard_reads_the_scalar_cap():
    # NaN on every symbol at some rows: [PY] reads the scalar 1.0 there and warns
    frame = _frame()
    reference = _fallback(_strategies, _caps(frame, nan_rows=range(0, 80, 11)), _options())
    messages = [item for row in _warnings(reference) for item in row if "exposure_cap_value" in item]
    assert messages and "resolved to invalid exposure cap (nan)" in messages[0]


@pytest.mark.parametrize("trigger", [{"exposure_mode": "weight"},
                                     {"exposure_mode": "absolute", "full_rt_compatibility": True}])
def test_guard_stripping_without_the_data_block_reads_the_scalar_cap_too(trigger):
    # the same stripping under exposure_mode "weight" or full_rt_compatibility: the base core ran these without
    # [PY]'s scalar fallback (red)
    frame = _frame()
    options = {**_options(), "use_library_data_block": False, **trigger}
    if trigger["exposure_mode"] == "absolute":
        options.pop("max_long_net_exposure"), options.pop("max_short_net_exposure")
    _fallback(_strategies, _caps(frame, nan_rows=range(0, 80, 11)), options)


def test_short_guard_alone_binds_on_a_short_book():
    frame = _frame()
    build = lambda: _strategies()[1:]  # noqa: E731
    reference = _strict(build, _caps(frame), _options())
    loose = _python(build, _caps(frame, short=10.0), _options())
    assert _trades(loose) != _trades(reference)


def test_daily_clock_over_hourly_bars_reads_each_symbols_source_row():
    # Daily decisions over hourly bars: the guard reads the cap at each symbol's source row; the caps change every
    # hour and are the same on every symbol
    frame = _frame(periods=24 * 30, freq="h")
    build = lambda: _strategies(decision_timeframe="1d")  # noqa: E731
    options = _options(timeframe="1h", bar_label="end")
    reference = _strict(build, _caps(frame), options)
    loose = _python(build, _caps(frame, long_=10.0, short=10.0), options)
    assert _trades(loose) != _trades(reference)


def test_invalid_cell_on_a_strategy_clock_stays_in_the_formula():
    # [PY] the clock preparation rewrites a clocked run's SetupSkips (clock items, a decision gate), so no guard is
    # stripped: a NaN cap cell is `NetExp > NaN` (missing, a skip) in both engines, no scalar fallback, no warning
    frame = _frame(periods=24 * 30, freq="h")
    build = lambda: _strategies(decision_timeframe="1d")  # noqa: E731
    options = _options(timeframe="1h", bar_label="end")
    reference = _strict(build, _caps(frame, nan_rows=range(0, 24 * 30, 7)), options)
    assert not any("exposure_cap_value" in item for row in _warnings(reference) for item in row)
    loose = _python(build, _caps(frame), options)
    assert _trades(loose) != _trades(reference)  # the missing cells skip


def _beside_strategies():
    # a second long strategy reads the long cap in an AND clause, which [PY] keeps in its SetupSkip
    return [*_strategies(), AdvancedStrategy(name="L2", side="long", entry_setup="C > C[2]", setup_score="C / C[2]",
                                             setup_skip="(V > 30000) & (NetExp > maxlongnetexposure)",
                                             qty_type="percent", quantity=0.3, max_positions=4,
                                             exit_rule="BarsHeld >= 3")]


def test_invalid_cell_beside_another_read_of_the_cap_refuses_by_name():
    # the stripped guard reads the scalar at a NaN cell, L2's clause reads NaN (a skip): the core has one column
    frame = _frame()
    _refused(_beside_strategies, _caps(frame, nan_rows=range(0, 80, 11)), _options(),
             f"{REFUSAL} an invalid maxlongnetexposure cell beside another formula that reads maxlongnetexposure")


def test_library_formula_cap_keeps_a_named_refusal():
    frame = _frame()
    options = _options(library={"maxlongnetexposure": "0.3 + 0 * C", "maxshortnetexposure": 0.3})
    _refused(_strategies, frame, options, f"{REFUSAL} the Library formula maxlongnetexposure")


ALIASES = {"LongHit": "NetExp > maxlongnetexposure", "ShortHit": "NetExp < -maxshortnetexposure"}


def _alias_strategies():
    # [PY] run.py inlines these runtime Library aliases into the SetupSkip before the compiler strips the guard
    return [AdvancedStrategy(name=st.name, side=st.side, entry_setup=st.entry_setup, setup_score=st.setup_score,
                             setup_skip="LongHit" if st.side == "long" else "ShortHit", qty_type="percent",
                             quantity=0.3, max_positions=4, exit_rule="BarsHeld >= 3") for st in _strategies()]


def test_guard_reached_through_a_runtime_library_alias_reads_the_scalar_cap():
    frame = _frame()
    _fallback(_alias_strategies, _caps(frame, nan_rows=range(0, 80, 11)), _options(library=dict(ALIASES)))


def test_library_formula_cap_reached_through_a_runtime_library_alias_refuses():
    options = _options(library={**ALIASES, "maxlongnetexposure": "0.3 + 0 * C", "maxshortnetexposure": 0.3})
    _refused(_alias_strategies, _frame(), options, f"{REFUSAL} the Library formula maxlongnetexposure")


@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_a_setup_skip_the_cap_check_cannot_read_refuses_by_name(monkeypatch, error):
    # REVIEW 12-17: every error the cap check catches ends in a named refusal (the run falls back to Python), never in
    # a Rust run that skipped the guard stripping. The compiler step raises only for the cap check here; the Python
    # compile reads the SetupSkip as usual (red: the base check counted it as a read and ran on Rust)
    import inspect

    import photontest.engine.compiler as compiler

    real = compiler._extract_canonical_setupskip

    def failing(*args, **kwargs):
        if any(frame.function == "_check_exposure_guard_caps" for frame in inspect.stack()[1:3]):
            raise error("unreadable")
        return real(*args, **kwargs)

    monkeypatch.setattr(compiler, "_extract_canonical_setupskip", failing)
    frame = _frame()
    _refused(_strategies, _caps(frame), _options(), "a SetupSkip the exposure-cap check cannot read")
