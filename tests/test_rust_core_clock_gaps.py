"""Three silent Rust core mismatches on clocks and data gaps: each case now equals Python by ==, or falls back to it.

1. A Weekly market entry carries past weeks without the symbol's bar ([PY] order_timing._missing_bar_source_rows).
2. [PY] applies "no bar means no setup" (compiler.py, P7-L M2) only without a clock plan, and a Weekly strategy gives
   every strategy of the run a plan. A test-clock setup true on a row without a bar then orders on the next bar. That
   breaks [PY]'s own rule, so the core does not copy it: it decides on the symbol's own bars, as [PY] does when the setup
   asks for a price too. A setup that can be true before the symbol lists falls back.
3. In a static field Sum is roll_sum_2d's float32 result; NATR runs over the symbol's own bars and has no true range on
   the first of them, also for a late lister.
   Setups, scores, skips, exit rules and quantities follow [PY]'s float32 arithmetic on each evaluation path, and so do
   Library items and symbol Extern formulas (lower.py begin_width, _body_width).
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.evalcheck import check_expressions

pytest.importorskip("photon_rust_core")

OPTIONS = {"data_validation_mode": "off", "time_index_guard": "off", "timeframe": "1d",
           "allocator_mode": "realtest", "liquidate_on_end": True}


def _frame(rows=320, late=True, gap=True, holes=True, seed=5):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=rows, freq="D")
    frames = []
    for symbol, start in [("AAA", 0), ("LATE", rows // 7 if late else 0), ("GAP", 0)]:
        n = rows - start
        c = 37 * np.exp(np.cumsum(rng.normal(0, .01, n)))
        o = c * (1 + rng.normal(0, .003, n))
        f = pd.DataFrame({"date": dates[start:], "symbol": symbol, "O": o,
                          "H": np.maximum(o, c) * (1 + abs(rng.normal(0, .004, n))),
                          "L": np.minimum(o, c) * (1 - abs(rng.normal(0, .004, n))), "C": c,
                          "V": rng.integers(1000, 9000, n).astype(float)})
        drop = set(rng.choice(n, n // 25, replace=False).tolist()) if holes else set()
        if symbol == "GAP" and gap:
            drop |= set(range(n // 3, n // 3 + n // 6))  # about seven weeks
        frames.append(f.drop(index=sorted(drop)))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d", bar_label="start")
    return frame


def _run(build, frame, capital=1e5):
    reference = run_backtest(build(), frame.copy(deep=True), capital, dict(OPTIONS))
    candidate = run_backtest(build(), frame.copy(deep=True), capital, {**OPTIONS, "core": "rust"})
    return reference, candidate, candidate[0] if isinstance(candidate, list) else candidate


def _exact_on_rust(build, frame, capital=1e5):
    reference, candidate, row = _run(build, frame, capital)
    assert row["core_path"] == "rust", row.get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    return row


def _falls_back(build, frame, reason):
    with warnings.catch_warnings():  # the fallback warns once per reason per process
        warnings.simplefilter("ignore")
        _, _, row = _run(build, frame)
    assert row["core_path"] == "python"
    assert reason in row["core_fallback"]["reason"]


def _weekly(**fields):
    base = dict(name="W", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 1", qty_type="percent",
                quantity=.1, max_positions=3, decision_timeframe="1w")
    return AdvancedStrategy(**{**base, **fields})


def _daily(setup):
    return AdvancedStrategy(name="T", side="long", entry_setup=setup, exit_rule="BarsHeld >= 2", qty_type="percent",
                            quantity=.1, max_positions=2)


@pytest.mark.parametrize("policy", [None, False])
def test_weekly_market_entry_across_a_multi_week_gap(policy):
    fields = {} if policy is None else {"allow_missing_bar": policy}
    result = _exact_on_rust(lambda: [_weekly(**fields)], _frame())
    assert any(t["symbol"] == "GAP" for t in result["trades"])


def test_weekly_entry_without_a_gap_stays_exact():
    _exact_on_rust(lambda: [_weekly()], _frame(gap=False, holes=False))


@pytest.mark.parametrize("setup", ["BarNum % 3 == 0", "MA(C,5) > 0"])
def test_daily_setup_true_on_a_row_without_a_bar_beside_weekly_orders_nothing_there(setup):
    build = lambda text: [_daily(text), _weekly(quantity=.05, max_positions=1)]
    reference = run_backtest(build(f"C > 0 and ({setup})"), _frame(late=False), 1e5, dict(OPTIONS))
    candidate = run_backtest(build(setup), _frame(late=False), 1e5, {**OPTIONS, "core": "rust"})
    assert candidate[0]["core_path"] == "rust", candidate[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


def test_daily_setup_true_before_a_listing_beside_weekly_falls_back():
    _falls_back(lambda: [_daily("1"), _weekly(quantity=.05, max_positions=1)], _frame(gap=False, holes=False),
                "before a symbol lists")


@pytest.mark.parametrize("setup", ["C > O", "C > MA(C,5)"])
def test_daily_setup_false_without_a_bar_beside_weekly_stays_on_rust(setup):
    _exact_on_rust(lambda: [_daily(setup), _weekly(quantity=.05, max_positions=1)], _frame())


@pytest.mark.parametrize("setup", ["BarNum % 3 == 0", "1"])
def test_the_same_daily_setup_without_a_weekly_strategy_stays_on_rust(setup):
    _exact_on_rust(lambda: [_daily(setup)], _frame())


@pytest.mark.parametrize("family", ["Sum(C,5)", "Sum(V*C,5)", "NATR(5)", "MA(C,5)", "ATR(5)"])
def test_quantity_formula_is_bit_exact(family):
    build = lambda: [AdvancedStrategy(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2",
                                      qty_type="shares", quantity=1, quantity_expr=f"1000 * ({family})",
                                      max_positions=3)]
    _exact_on_rust(build, _frame(), capital=1e7)


def _sized(quantity):
    return lambda: [AdvancedStrategy(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2",
                                     qty_type="shares", quantity=1, quantity_expr=quantity, max_positions=3)]


@pytest.mark.parametrize("quantity", ["C * O / 100", "V * C / 1e6", "ATR(5) * C / 10", "Sum(C,5) * C / 1000",
                                      "MA(C,5) / C * 10", "iif(C > O, C * O, 5)"])
def test_float32_arithmetic_in_a_quantity_formula_is_bit_exact(quantity):
    _exact_on_rust(_sized(quantity), _frame(), capital=1e7)


@pytest.mark.parametrize("quantity", ["MA(C-O,5) * 100", "C * MA(C-O,5) / 10", "1000 * NATR(5)"])
def test_quantity_forms_outside_the_dtype_rules_stay_on_rust_when_exact(quantity):
    _exact_on_rust(_sized(quantity), _frame(), capital=1e7)


def test_float32_arithmetic_in_a_per_bar_quantity_formula_is_bit_exact():
    _exact_on_rust(_sized("C * O + 0 * MA(C-O,5)"), _frame(), capital=1e7)


@pytest.mark.parametrize("field", ["entry_setup", "setup_score", "exit_rule", "setup_skip"])
def test_static_sum_reads_the_float32_value_in_each_field(field):
    bit = "(Sum(C,5) * 1000003) % 2 > 1"
    fields = dict(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2", qty_type="percent",
                  quantity=.1, max_positions=2)
    if field == "entry_setup":
        fields["entry_setup"] = bit
    elif field == "setup_score":
        fields.update(setup_score="(Sum(C,5) * 1000003) % 2", max_positions=1)
    elif field == "exit_rule":
        fields["exit_rule"] = bit
    else:
        fields["setup_skip"] = bit
    _exact_on_rust(lambda: [AdvancedStrategy(**fields)], _frame())


def _partial_bar_frame(column, value):
    frame = _frame(late=False, gap=False, holes=False)
    frame.loc[(frame.index.levels[0][60], "AAA"), column] = value
    return frame


@pytest.mark.parametrize("column,value", [("O", np.nan), ("H", np.nan)])
def test_a_partial_bar_beside_weekly_decides_from_its_close_but_never_fills(column, value):
    # data_validation_mode off: formulas read the supplied close, so the setup may order for the next bar, but the
    # malformed bar itself is never an execution price (C35).
    from photontest.engine.rust import spec

    frame = _partial_bar_frame(column, value)
    strategies = [_daily("BarNum >= 60 and BarNum <= 62"), _weekly(entry_setup="C > 1000000", quantity=.05, max_positions=1)]
    rows = spec.run(strategies, frame, 1e5, {**OPTIONS, "core": "rust_only"})
    bad = frame.index.levels[0][60]
    dates = frame.index.levels[0]
    fills = [(dates[t["entry_date"]], t["symbol"]) for row in rows if row.get("name") != "PORTFOLIO" for t in row["trades"]]
    assert fills and (bad, "AAA") not in fills


def test_a_zero_low_beside_weekly_fails_the_aggregated_clock_check():
    from photontest.engine.rust import spec
    from photontest.engine.rust.dispatch import RustUnsupported

    strategies = [_daily("BarNum >= 60 and BarNum <= 62"), _weekly(entry_setup="C > 1000000", quantity=.05, max_positions=1)]
    with pytest.raises(RustUnsupported, match="aggregated clock contains invalid OHLCV"):
        spec.run(strategies, _partial_bar_frame("L", 0.0), 1e5, {**OPTIONS, "core": "rust_only"})


BIT = "(C * O * 1000003) % 2"


@pytest.mark.parametrize("fields", [
    {"entry_setup": f"{BIT} > 1"}, {"setup_score": BIT, "max_positions": 1}, {"setup_skip": f"{BIT} > 1"},
    {"exit_rule": f"{BIT} > 1"}, {"entry_setup": "(ATR(5) * C * 1000003) % 2 > 1"},
    {"entry_setup": "(Sum(C,5) * C * 1000003) % 2 > 1"}, {"setup_score": "MA(C,5) / C", "max_positions": 1},
    {"entry_setup": f"{BIT} > 1 and DayOfWeek != 3"},
], ids=lambda fields: next(iter(fields)) + ":" + next(iter(fields.values()))[:18])
def test_float32_arithmetic_in_a_static_field_is_bit_exact(fields):
    base = dict(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2", qty_type="percent",
                quantity=.1, max_positions=2)
    _exact_on_rust(lambda: [AdvancedStrategy(**{**base, **fields})], _frame())


@pytest.mark.parametrize("fields", [
    {"exit_rule": f"BarsHeld >= 1 and {BIT} > 1"},  # FlatExpr rounds inside the comparison
    {"exit_rule": "BarsHeld >= 5 or ((C * O + BarsHeld) * 1000003) % 2 > 1"},
    {"qty_type": "shares", "quantity": 1, "quantity_expr": f"iif(S.Equity > 0 and {BIT} > 1, 2, 1)"},
    {"exit_rule": "BarsHeld >= 5 or C % O > 0.5"},  # FlatExpr's remainder is float64
    {"setup_skip": f"NetExp >= -1e12 and {BIT} > 1"},
    {"setup_skip": f"PositionSum(1) >= 0 and {BIT} > 1"},  # an aggregate keeps the skip on eval_scalar: float64
    {"setup_skip": f"OrderSum(1) >= 0 and {BIT} > 1"},
], ids=["exit_rule", "exit_rule_mixed", "quantity", "exit_rule_remainder", "skip", "skip_position_sum", "skip_order_sum"])
def test_float32_arithmetic_in_a_runtime_formula_is_bit_exact(fields):
    base = dict(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2", qty_type="percent",
                quantity=.1, max_positions=2)
    _exact_on_rust(lambda: [AdvancedStrategy(**{**base, **fields})], _frame(), capital=1e6)


def _boundary(frame):
    """A value X where float64 C * O is above X and float32 C * O equals it: `C * O > X` is false only in float32."""
    close, opened = (frame[column].to_numpy(dtype=np.float32) for column in "CO")
    wide, narrow = close.astype(float) * opened.astype(float), (close * opened).astype(float)
    rows = np.flatnonzero(np.isfinite(wide) & (wide > narrow))
    return float(narrow[rows[np.argmax(narrow[rows])]])


@pytest.mark.parametrize("field", ["entry_setup", "setup_skip", "exit_rule", "runtime_exit_rule"])
def test_a_plain_comparison_at_a_float32_boundary_is_exact(field):
    frame = _frame()
    rule = f"C * O > {_boundary(frame)!r}"
    fields = {"entry_setup": {"entry_setup": rule}, "setup_skip": {"setup_skip": rule}, "exit_rule": {"exit_rule": rule},
              "runtime_exit_rule": {"exit_rule": f"BarsHeld >= 50 or {rule}"}}[field]
    base = dict(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2", qty_type="percent",
                quantity=.1, max_positions=3)
    _exact_on_rust(lambda: [AdvancedStrategy(**{**base, **fields})], frame)


@pytest.mark.parametrize("fields,library,reason", [
    ({"entry_setup": "((C > O) + C) * 1000003 % 2 > 1"}, None, "of a comparison and float32"),
], ids=["bool_plus_float32"])
def test_a_width_the_lowering_cannot_prove_falls_back(fields, library, reason):
    from photontest.engine.rust.lower import lower

    strategy = AdvancedStrategy(**{**dict(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2"), **fields})
    refusals = lower([strategy], dict(library or {})).refusals
    assert any(reason in key and "unproven width" in key for key in refusals), dict(refusals)


@pytest.mark.parametrize("fields,library", [
    ({"entry_setup": "(R1 * R1 * 1000003) % 2 > 1"}, {"R1": "ROC(C,1)"}),  # a Library item is a float64 matrix
    ({"entry_setup": "((C > O) * C * 1000003) % 2 > 1"}, None),
    ({"entry_setup": "MA(C-O,5) > 0"}, None),
    ({"entry_setup": "(C[1] * O * 1000003) % 2 > 1"}, None),  # an offset is float64 on the vector path
    ({"entry_setup": "(Lim * 1000003) % 2 > 1"}, {"Lim": "C * O"}),  # a Library body rounds as [PY] does
    ({"entry_setup": "(Lim * C * 1000003) % 2 > 1"}, {"Lim": "(C - O) / H"}),
    ({"exit_rule": "(Lim * 1000003) % 2 > 1"}, {"Lim": "MA(C,5) / C"}),
    ({"setup_score": "#Rank(C * V)", "max_positions": 1}, None),
    ({"entry_setup": 'Extern("AAA", C * O) * 1000003 % 2 > 1'}, None),
    ({"entry_setup": "C % O > 0.5"}, None),  # np.mod in float32
    ({"entry_setup": f"{BIT} + 0 * MA(C-O,5) > 1"}, None),  # compile_static's per-bar loop
    ({"entry_setup": "(C[1] * O * 1000003) % 2 + 0 * MA(C-O,5) > 1"}, None),  # an offset keeps float32 there
], ids=["library_reads", "bool_times_float32", "per_bar_window", "offset", "library_product", "library_nested",
        "library_in_exit", "cross_rank", "extern_product", "float32_remainder", "per_bar_product", "per_bar_offset"])
def test_nearby_widths_stay_on_rust_and_exact(fields, library):
    base = dict(name="T", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2", qty_type="percent",
                quantity=.1, max_positions=2)
    build = lambda: [AdvancedStrategy(**{**base, **fields})]
    frame = _frame()
    options = {**OPTIONS, **({"library": library} if library else {})}
    reference = run_backtest(build(), frame.copy(deep=True), 1e5, dict(options))
    candidate = run_backtest(build(), frame.copy(deep=True), 1e5, {**options, "core": "rust"})
    row = candidate[0] if isinstance(candidate, list) else candidate
    assert row["core_path"] == "rust", row.get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


BODIES = ["Lib1", "Lib1 * C", "Lib1 / Lib2", "Lib3 + 0", "Seq * C", "C * O", "(C - O) / H", "MA(C,5) / C", "ATR(5) * C",
          "NATR(5) * C", "HVOL(10) / C", "MACDH(5,10,4) / C", "Sum(C,5) * C", "C[1] * O", "(C * O)[1]", "abs(C - O) * H",
          "iif(C > O, C * O, H * L)", "C % O", "C MOD O", "(C * O) % H", "(C > O) * C", "InSet(BarNum % 3, 0, 1) + C",
          "#avg(C) - C", "#sum(C * V) * 2", "#highest(C) - C", "#rank(C * V)", "(C - #avg(C)) / #std(C * 1)",
          "MA(C * V, 5) / C", "MA(C - O, 5) * C", 'Extern("AAA", C * O)', 'Extern("AAA", C * O) * C',
          'Extern("GAP", (C - O) / H)', 'Extern("AAA", C[1] * O)', 'Extern("AAA", Sum(C,5))', 'Extern("LATE", Sum(V * C,5))',
          'Extern("AAA", MA(C * V, 5))']


@pytest.mark.parametrize("settings", [{}, {"rt_use_available_bars": False, "rt_library_use_available_bars": False}],
                         ids=["available-bars", "strict"])
def test_library_and_extern_bodies_equal_python_by_value(settings):
    library = {"Lib1": "C * O", "Lib2": "(C - O) / H", "Lib3": "Lib1 + Lib2 * C",
               "Seq": "If(BarNum <= 1, C * O, Seq[1] * 0.5 + C * O)"}
    options = {"data_validation_mode": "off", "time_index_guard": "off", "library": library, **settings}
    reports = check_expressions(BODIES, _frame(), options=options, exact=True)
    assert all(report.passed for report in reports.values()), {k: v for k, v in reports.items() if not v.passed}


def test_a_refused_library_read_keeps_its_named_reason():
    # field_text restores one mark twice: a stale Library node id crashed the lowering, reported as a parse refusal
    from photontest.engine.rust.lower import lower

    strategy = AdvancedStrategy(name="T", side="long", entry_setup="#PctRank(Spread, C > 1) > 0.2", exit_rule="BarsHeld >= 1")
    refusals = lower([strategy], {"Spread": "H - L"}).refusals
    assert any(key.startswith("cross:pctrank") for key in refusals), dict(refusals)
    assert not any(key.startswith("parse:") for key in refusals), dict(refusals)

