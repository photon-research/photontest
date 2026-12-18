"""Gap follow-up batch A (GAP_FOLLOWUP_PLAN_2026-11-17): G8 float32 static prices, G9 feature providers on Rust,
early refusal of position reads Rust lacks. Each compared with the Python engine."""
import numpy as np
import pandas as pd
import pytest

from tests.rust_core_reference import python_carry_reference  # noqa: F401

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")


RT = {"allocator_mode": "realtest"}


def _match(strategies, frame, options=None):
    options = {**RT, **(options or {})}
    reference = run_backtest(strategies, frame, 100_000, dict(options))
    candidate = run_backtest(strategies, frame, 100_000, {**options, "core": "rust"})
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in rows), \
        [row.get("core_fallback") for row in rows]
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    return reference


# ---------------------------------------------------------------- G8: float32 static price expressions


def _near_tie_frame(rows=40, symbols=("AAA", "BBB", "CCC")):
    """Prices where the next bar's low equals the float32 limit `C * L / H` of the bar before, not its float64
    value: a float64 limit lands on the other side of the low (above or below), so fills differ."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    frames, ties = [], 0
    for symbol in symbols:
        c = np.float32(100.0) + np.cumsum(rng.normal(0, .5, rows)).astype(np.float32)
        h = (c + np.float32(1.0) + rng.random(rows).astype(np.float32)).astype(np.float32)
        lo = (c - np.float32(1.0) - rng.random(rows).astype(np.float32)).astype(np.float32)
        o = c.copy()
        for t in range(rows - 1):
            limit32 = np.float32(np.float32(c[t] * lo[t]) / h[t])
            limit64 = float(c[t]) * float(lo[t]) / float(h[t])
            if float(limit32) != limit64 and t % 3 == 1:
                lo[t + 1] = limit32  # the low touches the float32 limit only
                o[t + 1] = max(o[t + 1], np.float32(limit32 + np.float32(0.5)))
                h[t + 1] = max(h[t + 1], o[t + 1], c[t + 1])
                c[t + 1] = min(max(c[t + 1], lo[t + 1]), h[t + 1])
                ties += 1
        frames.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": o, "H": h, "L": lo, "C": c,
                                    "V": np.full(rows, 1000.0, dtype=np.float32)}))
    assert ties >= 3
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


@pytest.mark.parametrize("limit", ["C * L / H", "max(C * L / H, 0.75 * C)", "min(C * L / H, C)"])
def test_static_entry_limit_rounds_like_python_float32(limit):
    # G8: compile_static evaluates C * L / H in float32 (float32 cache); 0.75 * C is float64 and min/max keep the
    # operands' dtype. The near-tie lows decide limit fills, so a float64 limit differs from Python's fills.
    strategies = [AdvancedStrategy(name="Dip", side="long", entry_setup="C > 0", exit_rule="bars_held == 1",
                                   setup_score="C", qty_type="percent", quantity=0.2, max_positions=3,
                                   entry_limit=limit)]
    reference = _match(strategies, _near_tie_frame())
    assert len(reference["trades"]) >= 3


def test_static_exit_stop_rounds_like_python_float32():
    frame = _near_tie_frame()
    strategies = [AdvancedStrategy(name="Stop", side="long", entry_setup="C > 0", exit_rule="bars_held == 3",
                                   setup_score="C", qty_type="percent", quantity=0.2, max_positions=3,
                                   exit_stop="C * L / H")]
    _match(strategies, frame)


def test_float64_operands_are_not_rounded():
    # 0.75 * C is float64 in [PY] (the number is a float64 array), C[1] too: no rounding anywhere.
    from photontest.engine.rust.lower import lower

    strategy = AdvancedStrategy(name="S", side="long", entry_setup="C > 0", exit_rule="bars_held == 1",
                                entry_limit="max(C - ATR(3), 0.75 * C, C - C[1], (C - O)[1])")
    program = lower([strategy], {}, base_timeframe="1d")
    ops = [node.op for node in program.nodes]
    # C - ATR(3) and C - O (inside the offset) are float32; 0.75 * C and C - C[1] are not. Each node rounds:
    # (C + O) - C with float32 C = 16777216, O = 1 is 0 in [PY] (C + O rounds), which rounding the end cannot give.
    nested = lower([AdvancedStrategy(name="N", side="long", entry_setup="C > 0", exit_rule="bars_held == 1",
                                     entry_limit="(C + O) - C")], {}, base_timeframe="1d")
    assert [node.op for node in nested.nodes].count("round32") == 2
    assert ops.count("round32") == 2
    rounded = {program.nodes[node.args[0]].args for node in program.nodes if node.op == "round32"}
    names = {tuple(program.nodes[a].op for a in args) for args in rounded}
    assert names == {("field", "fn:atr"), ("field", "field")}


# ---------------------------------------------------------------- early refusal of position reads Rust lacks


def _small_frame(rows=30, symbols=("AAA", "BBB")):
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    frames = []
    for i, symbol in enumerate(symbols):
        k = np.arange(rows)
        close = 50 + 3 * np.sin(k * .4 * (i + 1)) + .1 * k
        frames.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": close, "H": close + 1, "L": close - 1,
                                    "C": close, "V": 1000. + k}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


# The since-entry watermarks and MAE/MFE run on Rust since R10 (ba70b14ff, a704162c5; strict cases in
# tests/test_rust_core_r10_excursions.py), so they are no longer refused here.
# PrevExitStop/Limit and the unrealized values run on Rust since E3b (tests/test_rust_core_e3b.py).
@pytest.mark.parametrize("field,formula,op", [
    ("exit_rule", "bars_held == 3 or T.ValueIn > 1e12", "position:t.valuein"),
])
def test_position_reads_rust_lacks_are_refused_before_the_run(monkeypatch, field, formula, op):
    import photon_rust_core
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.rust.spec import run

    def not_reached(*args, **kwargs):
        raise AssertionError("the Rust core was called")

    monkeypatch.setattr(photon_rust_core, "run_backtest", not_reached)
    strategy = AdvancedStrategy(**{"name": "Pos", "side": "long", "entry_setup": "C > 0", "exit_rule": "bars_held == 3",
                                   "setup_score": "C", "qty_type": "percent", "quantity": 0.2, "max_positions": 2,
                                   field: formula})
    with pytest.raises(RustUnsupported, match=f'Pos: {field}: op "{op}" is not supported yet'):
        run([strategy], _small_frame(), 100_000, RT)
    # The run itself still completes on the Python engine with the reason on the result.
    monkeypatch.undo()
    result = run_backtest([strategy], _small_frame(), 100_000, {**RT, "core": "rust"})
    assert result["core_path"] == "python" and op in result["core_fallback"]["reason"]


# ---------------------------------------------------------------- G9: feature providers on Rust


def build_mixed_provider(config=None):
    """float64, float32 and bool outputs from the base matrices (the provider's dtypes are kept)."""
    from photontest.feature_providers import FeatureProviderDefinition

    def compute(cache, matrices, context):
        close = np.asarray(matrices["C"], dtype=np.float64)
        third = close / 3.0  # float64 values, not exact in float32
        return {"level64": 1.0 - (third - np.floor(third)) / 50.0,
                "level32": (1.0 - (third - np.floor(third)) / 50.0).astype(np.float32),
                "gate": np.asarray(matrices["is_in_universe"], dtype=bool) & (matrices["BarNum"] > 3)}

    return FeatureProviderDefinition(name="mixed", outputs=("level64", "level32", "gate"),
                                     history_bars_required=int((config or {}).get("history_bars_required", 0)),
                                     compute=compute)


def build_indicator_reading_provider(config=None):
    from photontest.feature_providers import FeatureProviderDefinition

    def compute(cache, matrices, context):
        atr = matrices.get("atr_3")  # run.py's mats0 holds the prepared indicators; the Rust path does not
        return {"atr_gate": np.isfinite(np.asarray(matrices["C"])) if atr is None else np.asarray(atr) > 0}

    return FeatureProviderDefinition(name="atr_reader", outputs=("atr_gate",), compute=compute)


_MIXED = "tests.test_rust_core_gap_followup_a:build_mixed_provider"


def test_feature_provider_runs_on_rust_like_python():
    # G9: run.py computes providers before compiling; the Rust glue runs them the same way and reads the outputs
    # as input columns.
    strategies = [AdvancedStrategy(name="Q", side="long", entry_setup="quality_gate > 0 and gate",
                                   exit_rule="bars_held == 2", setup_score="quality_gate", qty_type="percent",
                                   quantity=0.2, max_positions=2)]
    options = {"feature_providers": ["tests.feature_provider_helpers:build_quality_provider", _MIXED]}
    reference = _match(strategies, _small_frame(), options)
    assert len(reference["trades"]) >= 3


@pytest.mark.parametrize("limit", ["C * level64", "C * level32", "max(C * level32, 0.9 * C)"])
def test_feature_provider_outputs_keep_their_dtype_in_price_fields(limit):
    # A float32 output is float32 arithmetic with C in [PY] (rounded), a float64 output is not.
    strategies = [AdvancedStrategy(name="L", side="long", entry_setup="gate", exit_rule="bars_held == 1",
                                   setup_score="C", qty_type="percent", quantity=0.2, max_positions=2,
                                   entry_limit=limit)]
    _match(strategies, _small_frame(), {"feature_providers": [_MIXED]})


@pytest.mark.parametrize("extra", [
    {"rt_use_available_bars": False},  # strict windows: max(MA lookback, provider history) delays the start
    {"rt_use_available_bars": False, "analysis_start": "2024-01-08"},  # the later of the two
    {"rt_use_available_bars": False, "analysis_start": "2024-01-20"},
    {"rt_use_available_bars": False, "rt_execution_warmup": False},  # no delay without execution warm-up
    {},  # available bars: no delay
    {"rt_use_available_bars": False, "start_idx": 5},  # an explicit start wins
])
def test_feature_provider_history_sets_the_executable_start_like_python(extra):
    # run.py ~3074: warm-up = max(indicator lookback, provider history bars), applied with strict windows and
    # rt_execution_warmup, combined with analysis_start by derive_start_idx; an explicit start_idx is kept.
    # The strategy enters on every bar it may, so equal trades mean an equal first executable row.
    strategies = [AdvancedStrategy(name="Q", side="long", entry_setup="C > MA(C, 3) or C <= MA(C, 3)",
                                   exit_rule="bars_held == 1", setup_score="C", qty_type="percent", quantity=0.2,
                                   max_positions=2)]
    options = {"feature_providers": [{"path": _MIXED, "config": {"history_bars_required": 12}}], **extra}
    reference = _match(strategies, _small_frame(), options)
    first = min(trade["entry_date"] for trade in reference["trades"])
    if extra == {"rt_use_available_bars": False}:
        assert first >= 12  # the provider's history, not the MA's 3 bars
    if extra.get("rt_execution_warmup") is False or not extra:
        assert first < 12


def test_feature_provider_reading_an_indicator_matrix_stays_on_python():
    strategy = AdvancedStrategy(name="A", side="long", entry_setup="atr_gate and ATR(3) > 0",
                                exit_rule="bars_held == 2", setup_score="C", qty_type="percent", quantity=0.2)
    options = {**RT, "feature_providers": ["tests.test_rust_core_gap_followup_a:build_indicator_reading_provider"]}
    result = run_backtest([strategy], _small_frame(), 100_000, {**options, "core": "rust"})
    assert result["core_path"] == "python"
    assert "atr_3" in result["core_fallback"]["reason"]


# ---------------------------------------------------------------- review fixes (independent review of feat/gap-a)


def _limit(limit, **fields):
    return [AdvancedStrategy(**{"name": "Dip", "side": "long", "entry_setup": "C > 0", "exit_rule": "bars_held == 1",
                                "setup_score": "C", "qty_type": "percent", "quantity": 0.2, "max_positions": 3,
                                "entry_limit": limit, **fields})]


def _python_with_reason(strategies, frame, options, reason):
    """The run falls back to Python (equal results) with the reason on the result."""
    options = {**RT, **options}
    reference = run_backtest(strategies, frame, 100_000, dict(options))
    candidate = run_backtest(strategies, frame, 100_000, {**options, "core": "rust"})
    row = candidate[0] if isinstance(candidate, list) else candidate
    assert row["core_path"] == "python", "ran on Rust"
    assert reason in row["core_fallback"]["reason"], row["core_fallback"]["reason"]
    assert compare_results(reference, candidate, kind="case").passed


@pytest.mark.parametrize("limit", ["C * L / H", "C - 1"])
def test_float64_cache_prices_are_not_rounded(limit):
    # Review 1: a prebuilt float64 cache makes [PY] compute in float64 (frame_input admits float32-exact values).
    from photontest.shared_cache import SharedDataCache

    cache = SharedDataCache.from_df(_near_tie_frame(), dtype="float64")
    _match(_limit(limit), cache)


def test_prepared_indicator_on_a_float64_cache_is_refused_in_a_price_field():
    from photontest.shared_cache import SharedDataCache

    cache = SharedDataCache.from_df(_near_tie_frame(), dtype="float64")
    _python_with_reason(_limit("C - ATR(3)"), cache, {}, "float64 price cache")


_WEEKLY = dict(name="W", side="long", entry_setup="C > 0", exit_rule="bars_held == 1", setup_score="C",
               qty_type="percent", quantity=0.1, max_positions=3, decision_timeframe="1w")


def test_test_clock_strategy_beside_a_weekly_one_rounds_like_python():
    # Review 2: the pass is per strategy; a weekly strategy elsewhere in the book does not turn it off.
    _match(_limit("C * L / H", quantity=0.1) + [AdvancedStrategy(**_WEEKLY)], _near_tie_frame(rows=80))


@pytest.mark.parametrize("limit", ["max(C - ATR(3), 0.75 * C)", "C - MA(C, 3) + L - L"])
def test_prepared_indicator_beside_a_weekly_strategy_is_float32_in_a_price_field(limit):
    # A daily strategy beside a weekly one stays on the base path ([PY] does not rewrite it): a float32 ma_3/atr_3.
    _match(_limit(limit, quantity=0.1) + [AdvancedStrategy(**_WEEKLY)], _near_tie_frame(rows=80))


@pytest.mark.parametrize("limit", ["nonan(C * L / H, C)", "clamp(C * L / H, 0, H)", "pow(C * L / H, 1)",
                                   "sqr(C * L / H) / C", "sqrt(H * L)", "min(C * L / H, H) + 0",
                                   "abs(C * L / H)", "iif(C > O, C * L / H, H * L / C)", "-(-(C * L / H))",
                                   "(C * L / H)[0]", "(C * L / H)[1] + C - C"])
def test_operations_around_float32_arithmetic_follow_python(limit):
    # Review 5: every operation visits its operands; nonan/sqrt/sqr widen to float64 first, min/max/abs/If/clamp
    # keep the operands' result type, a number is float64.
    _match(_limit(limit), _near_tie_frame())


def test_library_item_in_a_price_field_is_a_float64_matrix():
    # run.py stores a Library item as a float64 matrix: `Lim: C * L` rounds C * L to float32 and widens it, so
    # Lim / H is float64 there while the same formula inline is float32. The graph cannot tell the two apart:
    # a Library item holding a float32 result is refused, a float64 one runs.
    _python_with_reason(_limit("Lim / H"), _near_tie_frame(), {"library": {"Lim": "C * L"}},
                        "holding a float32 result")
    _match(_limit("Lim * L / H"), _near_tie_frame(), {"library": {"Lim": "C * 0.5"}})


@pytest.mark.parametrize("limit,reason", [
    ("C * L / H + (C > O)", "comparison value"),            # bool + float32 is float32, float64 + float32 is not
    ("iif(C > O, C * L / H, C > H)", "comparison value"),   # an If mixing a float32 and a bool branch
    ("pow(C * L / H, L / L)", "fn:pow"),                    # NumPy's float32 power
    ("exp(C * L / H / C)", "fn:exp"),
    ("Sum(C, 3) / 3", "fn:sum"),                            # review 7: not exact at float32 precision
    ("#avg(C)", "cross:avg"),
    ("C - C[BarNum - BarNum + 1]", "offset with a computed count"),
])
def test_unproven_dtypes_in_a_price_field_are_refused(limit, reason):
    _python_with_reason(_limit(limit), _near_tie_frame(), {}, reason)


def test_limit_extra_rounds_like_python_float32():
    # Review 6: limit_extra goes through compile_static too.
    _match(_limit("C", limit_extra="C - C * L / H"), _near_tie_frame())


def test_static_slippage_rounds_like_python_float32():
    _match(_limit("C * 0.9 + C * 0.1", slippage="O * O / O * 0.001"), _near_tie_frame())


def build_small_int_provider(config=None):
    from photontest.feature_providers import FeatureProviderDefinition

    def compute(cache, matrices, context):
        return {"tick8": np.ones(np.asarray(matrices["C"]).shape, dtype=np.int8)}

    return FeatureProviderDefinition(name="int8", outputs=("tick8",), compute=compute)


def test_int8_provider_output_in_a_price_field_is_refused():
    # int8 * float32 is float32 in NumPy; such outputs are refused in price fields
    _python_with_reason(_limit("C * L / H * tick8"), _near_tie_frame(),
                        {"feature_providers": ["tests.test_rust_core_gap_followup_a:build_small_int_provider"]},
                        "tick8 of dtype int8")


def build_listing_provider(config=None):
    from photontest.feature_providers import FeatureProviderDefinition

    how = (config or {}).get("how", "dict")

    def compute(cache, matrices, context):
        names = {"dict": lambda: dict(matrices), "splat": lambda: {**matrices},
                 "items": lambda: dict(matrices.items()), "keys": lambda: list(matrices.keys())}[how]()
        atr = names.get("atr_3") if isinstance(names, dict) else None
        gate = np.isfinite(np.asarray(matrices["C"])) if atr is None else np.asarray(atr) > 2.05
        return {"atr_gate": gate}

    return FeatureProviderDefinition(name="lister", outputs=("atr_gate",), compute=compute)


def build_cache_only_provider(config=None):
    from photontest.feature_providers import FeatureProviderDefinition

    def compute(cache):
        return {"one": np.ones((len(cache.all_dates), len(cache.symbols)))}

    return FeatureProviderDefinition(name="cache_only", outputs=("one",), compute=compute)


def build_cache_reading_provider(config=None):
    from photontest.feature_providers import FeatureProviderDefinition

    def compute(cache, matrices, context):
        extra = getattr(cache, "extra_matrices", None) or {}
        return {"one": np.full(np.asarray(matrices["C"]).shape, float(len(extra)))}

    return FeatureProviderDefinition(name="cache_reader", outputs=("one",), compute=compute)


def build_colliding_provider(config=None):
    from photontest.feature_providers import FeatureProviderDefinition

    name = (config or {}).get("name", "atr_3")

    def compute(cache, matrices, context):
        return {name: np.full(np.asarray(matrices["C"]).shape, 1.0)}

    return FeatureProviderDefinition(name="colliding", outputs=(name,), compute=compute)


_HERE = "tests.test_rust_core_gap_followup_a"


@pytest.mark.parametrize("how", ["dict", "splat", "items", "keys"])
def test_provider_listing_the_matrices_stays_on_python(how):
    # Review 3: run.py hands providers more matrices (prepared indicators); a listing would see a different set.
    strategy = AdvancedStrategy(name="A", side="long", entry_setup="atr_gate and ATR(3) > 0",
                                exit_rule="bars_held == 2", setup_score="C", qty_type="percent", quantity=0.2,
                                max_positions=2)
    _python_with_reason([strategy], _small_frame(),
                        {"feature_providers": [{"path": f"{_HERE}:build_listing_provider", "config": {"how": how}}]},
                        "listed the matrices")


@pytest.mark.parametrize("builder,reason", [("build_cache_only_provider", "does not take the matrices"),
                                            ("build_cache_reading_provider", "cache.extra_matrices")])
def test_provider_reading_the_cache_stays_on_python(builder, reason):
    strategy = AdvancedStrategy(name="A", side="long", entry_setup="one > 0", exit_rule="bars_held == 2",
                                setup_score="C", qty_type="percent", quantity=0.2, max_positions=2)
    _python_with_reason([strategy], _small_frame(), {"feature_providers": [f"{_HERE}:{builder}"]}, reason)


@pytest.mark.parametrize("name", ["atr_3", "BarDate", "ma_5", "Lim", "C", "ma_dollar_5_avail", "SessionOpen",
                                  "SessionVWAP"])  # 601 b1 fix round 2, item 5
def test_provider_output_colliding_with_a_run_matrix_is_refused(name):
    # Review 4: [PY] raises "collides with an existing matrix"; the Rust path refuses before lowering.
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.rust.spec import run

    strategy = AdvancedStrategy(name="A", side="long", entry_setup="C > 0", exit_rule="bars_held == 2",
                                setup_score="C", qty_type="percent", quantity=0.2, max_positions=2)
    options = {**RT, "library": {"Lim": "C * 2"},
               "feature_providers": [{"path": f"{_HERE}:build_colliding_provider", "config": {"name": name}}]}
    with pytest.raises(RustUnsupported, match="collide|collides"):
        run([strategy], _small_frame(), 100_000, options)


# ---------------------------------------------------------------- crypto research book constructs (lead, 2026-11-17)


def _hourly_book(field, formula, data_item=True):
    """An hourly test-clock strategy beside a daily-clock one (the native clock path, as the crypto Daily+1h book)."""
    frame = _near_tie_frame(rows=24 * 10)
    frame.index = frame.index.set_levels(pd.date_range("2024-01-01", periods=24 * 10, freq="h"), level=0)
    if data_item:
        frame.attrs.update(timeframe="1h", bar_label="start")
    hourly = AdvancedStrategy(**{"name": "Hr", "side": "long", "entry_setup": "C > 0", "exit_rule": "bars_held == 2",
                                 "setup_score": "C", "qty_type": "percent", "quantity": 0.1, "max_positions": 3,
                                 field: formula})
    daily = AdvancedStrategy(name="Day", side="long", entry_setup="C > MA(C, 3)", exit_rule="bars_held == 1",
                             setup_score="C", qty_type="percent", quantity=0.1, max_positions=2,
                             decision_timeframe="1d")
    # as the RTS import writes the book's `ATR24: ATR(24)` in its hourly Data section
    options = {"timeframe": "1h",
               "data_definitions": {"ATR24": {"expression": "rt_stored_atr(C, 24, H, L, C, 1)", "bar_size": "1h"}}}
    return [hourly, daily], frame, options if data_item else {}


@pytest.mark.parametrize("field,formula,data_item", [
    ("entry_limit", "L - 5 * ATR24", True), ("entry_limit", "H + 0.01 * ATR24", True),
    # without the declared hourly Data item: with it, Highest/Lowest windows differ on Rust before this branch too
    # (strict window on Rust, available bars in [PY]); reported, not a dtype question
    ("entry_stop", "Highest(H, 36)", False), ("entry_stop", "Lowest(L, 12) * 1.001", False)])
def test_crypto_hourly_price_forms_run_on_rust_like_python(field, formula, data_item):
    # A same-clock Data item (its width is the preparation's) times a number is float64 at either width; the
    # extreme of a raw price window on the native clock path is one of the prices at either width.
    strategies, frame, options = _hourly_book(field, formula, data_item)
    _match(strategies, frame, options)


@pytest.mark.parametrize("formula", ["L - ATR24", "ATR24 + ATR24 + L * 0", "Highest(H, 36) - L"])
def test_unknown_width_values_mixed_where_the_width_matters_run_on_the_producer(formula):
    # With the hourly Data item [PY] evaluates the hourly strategy's price field on its producer in float64
    # (producer plan, stage C): the width question of the base path does not arise, and the run is exact on Rust
    from photontest.engine.rust.compare import compare_results

    strategies, frame, options = _hourly_book("entry_limit", formula)
    options = {**RT, **options}
    reference = run_backtest(strategies, frame, 100_000, dict(options))
    candidate = run_backtest(strategies, frame, 100_000, {**options, "core": "rust"})
    row = candidate[0] if isinstance(candidate, list) else candidate
    assert row["core_path"] == "rust", row.get("core_fallback")
    assert compare_results(reference, candidate, kind="case", exact=True).passed


@pytest.mark.parametrize("stop", ["HHV(H, 100)", "LLV(L, 360) * 0.999", "HHV(H, 100) - L", "MA(C, 3) * 1.0"])
def test_native_clock_extremes_of_raw_prices_lower_without_refusal(stop):
    # Beside a daily strategy, the hourly stop reads a published float64 value from its producer.
    from photontest.engine.rust.lower import lower

    hourly = AdvancedStrategy(name="Hr", side="long", entry_setup="C > 0", exit_rule="bars_held == 2",
                              entry_stop=stop)
    daily = AdvancedStrategy(name="Day", side="long", entry_setup="C > 0", exit_rule="bars_held == 1",
                             decision_timeframe="1d")
    program = lower([hourly, daily], {}, base_timeframe="1h", scheduled=True)  # a mixed-clock run's clock context
    assert any("native_float64" in flags for flags in program.flags)
    assert not program.refusals, dict(program.refusals)
