"""Script columns (``photontest/columns.py``): the decorator, ``Column``, the Data-item parser, name rules, trust and
the provider adapter (label checks, the test-end cut, the warm-up mask, the look-ahead check hand-off)."""
from __future__ import annotations

import importlib
import sys
import types
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import photontest as pt
from photontest import causal_check, columns
from photontest.columns import (
    SCRIPT_COLUMN_BUILDER,
    TRUSTED_COLUMN_MODULES_ENV,
    Column,
    column,
    column_alias_problems,
    column_trust,
    is_script_column_spec,
    parse_column_item,
    script_column_aliases,
    script_column_provider,
)
from photontest.feature_providers import (
    FeatureProviderDefinition,
    FeatureProviderError,
    compute_feature_providers,
    load_feature_providers,
    normalize_feature_provider_specs,
)
from tests import columns_fixtures

FIXTURES = "tests.columns_fixtures"
HERE = "tests.test_columns"


@pytest.fixture(autouse=True)
def _trusted_test_modules(monkeypatch):
    """Trust the two test modules through the env var; no real entry points."""
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, f"{FIXTURES}, {HERE}")
    monkeypatch.setattr(columns, "_column_entry_points", lambda: ())


@pytest.fixture
def checks(monkeypatch):
    """Record each look-ahead check call instead of running it (the checks themselves are WP2's)."""
    calls: list[dict] = []

    def fake_check(alias, run, inputs, full, warmup, key, full_history=(), open_inputs=(), tests=()):
        if len(full) == 1:  # one output: unwrap the per-output mappings
            (name,) = full
            run, full, warmup = (lambda subset, rerun=run: rerun(subset)[name]), full[name], warmup[name]
        calls.append({"alias": alias, "run": run, "inputs": inputs, "full": full, "warmup": warmup, "key": key,
                      "full_history": full_history})

    monkeypatch.setattr(causal_check, "check_column", fake_check)
    return calls


# --- test-local column functions (this module is trusted too) ------------------------------------------------------

SEEN: list = []


@column("value")
def awkward(bars, mode="plain"):
    """The close, returned with awkward labels."""
    frame = bars.C * 1.0
    if mode == "plain":
        return frame
    if mode == "reversed":
        return frame.iloc[::-1, ::-1]
    if mode == "dropped_row":
        return frame.drop(index=frame.index[2])
    if mode == "dropped_symbol":
        return frame.drop(columns=frame.columns[0])
    if mode == "duplicate_date":
        return pd.concat([frame, frame.iloc[[1]]])
    if mode == "duplicate_symbol":
        return pd.concat([frame, frame.iloc[:, [0]]], axis=1)
    if mode == "extra_date":
        extra = frame.iloc[[-1]].set_axis([frame.index[-1] + pd.Timedelta(days=30)])
        return pd.concat([frame, extra])
    if mode == "extra_symbol":
        return frame.assign(ZZZ=1.0)
    if mode == "ndarray":
        return frame.to_numpy()
    if mode == "integer_rows":
        return frame.reset_index(drop=True)
    if mode == "text":
        return frame.astype(str).radd("x")
    if mode == "utc":
        return frame.tz_convert("UTC")
    if mode == "naive":
        return frame.tz_localize(None)
    if mode == "bool":
        return frame > frame.mean().mean()
    raise ValueError(f"unknown mode {mode}")


@column("value")
def recorder(bars):
    SEEN.append(bars)
    return bars.C


@column("value")
def volume_mean(bars):
    return bars.V.rolling(2).mean()


@column("value")
def broken(bars):
    raise RuntimeError("boom inside the column")


@column(["a", "b"])
def two_without_default(bars):
    return {"a": bars.C, "b": bars.C}


def not_marked(bars):
    return bars.C


@column("value", warmup=lambda slow=60: slow)
def two_lengths(bars, fast=2, slow=5):
    """The warm-up names only the parameter it needs; the function's default fills it."""
    return bars.C.rolling(fast).mean()


@column("value", warmup=lambda missing: missing)
def bad_warmup(bars, fast=2):
    return bars.C


@column("value")
def lead_close(bars, lead=0):
    """The close ``lead`` bars ahead (0: today's close)."""
    return bars.C.shift(-lead)


@column("value")
def gap_filled_mean_return(bars):
    """Each day's mean one-bar return over the symbols shown, a missing return counted as zero (one value per day,
    given to every symbol)."""
    returns = (bars.C / bars.C.shift(1) - 1).fillna(0.0)
    return pd.DataFrame({symbol: returns.mean(axis=1) for symbol in bars.C.columns})


CALLS: list[str] = []


@column("value")
def counted(bars, mode="fail"):
    """Records each call; fails, or peeks at tomorrow's close."""
    CALLS.append(mode)
    if mode == "fail":
        raise RuntimeError("boom inside the column")
    return bars.C.shift(-1)


def build_failing_provider(config):
    """A configured (not script) feature provider whose compute fails."""
    def compute(cache, matrices, context):
        raise RuntimeError("boom inside a config provider")

    return FeatureProviderDefinition(name="Fail", outputs=("Fail",), compute=compute)


# --- panels ---------------------------------------------------------------------------------------------------------


def _panel(n: int = 12, symbols=("AAA", "BBB", "CCC"), tz=None, seed: int = 7):
    dates = pd.date_range("2026-01-05", periods=n, freq="B", tz=tz)
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (n, len(symbols))), axis=0))
    mats = {
        "O": (close * 0.99).astype(np.float32),
        "H": (close * 1.01).astype(np.float32),
        "L": (close * 0.98).astype(np.float32),
        "C": close.astype(np.float32),
        "V": np.full((n, len(symbols)), 1000.0, dtype=np.float32),
    }
    cache = SimpleNamespace(all_dates=dates, symbols=list(symbols))
    return cache, mats


def _close_frame(cache, mats) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(mats["C"], dtype=np.float64), index=pd.DatetimeIndex(cache.all_dates),
                        columns=list(cache.symbols))


def _mask_own_bars(values: np.ndarray, close: np.ndarray, warmup: int) -> np.ndarray:
    out = np.array(values, dtype=np.float64)
    out[np.cumsum(np.isfinite(close), axis=0) <= warmup] = np.nan
    return out


def _compute(specs, cache, mats, options=None) -> dict[str, np.ndarray]:
    loaded = load_feature_providers(normalize_feature_provider_specs({"feature_providers": specs}),
                                    engine_mode="backtest")
    outputs, _ = compute_feature_providers(loaded, cache, mats, engine_mode="backtest", options=options or {})
    return outputs


def _awkward(mode: str, cache, mats, options=None) -> np.ndarray:
    return _compute([Column(f"{HERE}:awkward", alias="Odd", causal_check="off", mode=mode)], cache, mats,
                    options)["Odd"]


# --- @pt.column ----------------------------------------------------------------------------------------------------


def test_decorator_marks_and_returns_the_same_function() -> None:
    info = columns_fixtures.return_and_range.__photontest_column__
    assert info.outputs == ("ret", "range")
    assert not hasattr(info, "live_support")  # the provider, not the decorator, says a column is backtest-only
    assert columns_fixtures.rolling_mean.__photontest_column__.outputs == ("mean",)

    def plain(bars, k=1):
        return bars.C

    assert column("x", warmup=5)(plain) is plain
    assert plain.__photontest_column__.warmup == 5


def test_decorator_without_arguments_names_the_output_after_the_function() -> None:
    @column
    def momentum(bars):
        return bars.C

    assert momentum.__photontest_column__.outputs == ("momentum",)
    assert momentum.__photontest_column__.warmup == 0


@pytest.mark.parametrize("kwargs, message", [
    ({"outputs": ["a", "a"]}, "more than once"),
    ({"outputs": [""]}, "non-empty"),
    ({"outputs": [3]}, "text"),
    ({"outputs": "a", "warmup": -1}, "warmup"),
    ({"outputs": "a", "warmup": 2.5}, "warmup"),
    ({"outputs": "a", "warmup": True}, "warmup"),
])
def test_decorator_refuses_bad_declarations(kwargs, message) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        column(**kwargs)(lambda bars: bars.C)


def test_public_names_are_lazy_exports() -> None:
    assert pt.Column is Column
    assert pt.column is column
    assert {"Column", "column"} <= set(pt.__all__)


# --- pt.Column ----------------------------------------------------------------------------------------------------


def test_column_is_a_feature_provider_spec() -> None:
    spec = Column("lab.features:momentum", out="z", alias="MomZ", lookback=60, decay=0.5)
    assert spec == {
        "path": SCRIPT_COLUMN_BUILDER,
        "config": {"alias": "MomZ", "target": "lab.features:momentum", "out": "z",
                   "params": {"decay": 0.5, "lookback": 60}, "causal_check": None},
    }
    assert list(spec["config"]["params"]) == ["decay", "lookback"]
    normalized = normalize_feature_provider_specs({"feature_providers": [spec]})
    assert normalized[0].builder_path == SCRIPT_COLUMN_BUILDER
    assert normalized[0].config == spec["config"]
    assert is_script_column_spec(spec) and is_script_column_spec(normalized[0])
    assert script_column_aliases([spec, "tests.feature_provider_helpers:build_quality_provider"]) == ["MomZ"]


def test_column_alias_defaults_to_out_then_function_name() -> None:
    assert Column("lab.features:momentum", out="z")["config"]["alias"] == "z"
    assert Column("lab.features:momentum")["config"]["alias"] == "momentum"
    assert Column("lab.features:momentum", causal_check="on")["config"]["causal_check"] == "on"
    assert Column("lab.features:momentum", causal_check="off")["config"]["causal_check"] == "off"


@pytest.mark.parametrize("kwargs, message", [
    ({"target": "lab.features"}, "module:function"),
    ({"target": "lab features:momentum"}, "module:function"),
    ({"target": "lab.features:momentum", "out": ""}, "out"),
    ({"target": "lab.features:momentum", "causal_check": "maybe"}, "causal_check"),
    ({"target": "lab.features:momentum", "alias": "SDz"}, "'SDz'"),
    ({"target": "lab.features:momentum", "when": pd.Timestamp("2026-01-01")}, "JSON"),
])
def test_column_refuses_bad_arguments_naming_the_alias(kwargs, message) -> None:
    kwargs.setdefault("alias", "MomZ")
    with pytest.raises(FeatureProviderError, match=message) as excinfo:
        Column(**kwargs)
    assert f"'{kwargs['alias']}'" in str(excinfo.value)


# --- alias name rules ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("alias", ["SDz", "InfoX", "MA20", "C", "Close", "Day", "x_avail", "BarNum", "S.Equity",
                                   "T.Profit", "_rt_x", "rsi_14", "PrevExitStop", "PointValue", "1abc", "a-b", ""])
def test_alias_rules_refuse_reserved_and_shadowed_names(alias) -> None:
    problems = column_alias_problems(alias)
    assert problems, alias
    assert all(f"'{alias}'" in problem for problem in problems)


@pytest.mark.parametrize("alias", ["Score", "MomZ", "Pred", "NS.MomZ", "signal", "risk"])
def test_alias_rules_accept_ordinary_names(alias) -> None:
    assert column_alias_problems(alias) == []


def test_alias_rules_refuse_library_and_data_names_case_insensitively() -> None:
    assert column_alias_problems("Score", ["score", "Other"])
    assert column_alias_problems("Score", ["Other"]) == []


# --- parse_column_item ---------------------------------------------------------------------------------------------

CONTEXT = {"Lookback": 20, "Thresh": 0.5, "NS.Look": 5}


def test_parse_column_item_builds_the_same_spec_as_column() -> None:
    spec, errors = parse_column_item("MomZ", 'Column("lab.features:momentum", out = "z", lookback = 60)')
    assert errors == []
    assert spec == Column("lab.features:momentum", out="z", alias="MomZ", lookback=60)


def test_parse_column_item_reads_multi_line_items_and_literals() -> None:
    text = 'Column(\n    "lab.features:momentum",\n    out = "z",\n    causal_check = "off",\n' \
           '    lookback = -3, decay = 0.25, tag = "a", sizes = [1, 2], flag = True\n)'
    spec, errors = parse_column_item("MomZ", text)
    assert errors == []
    assert spec["config"]["causal_check"] == "off"
    assert spec["config"]["params"] == {"decay": 0.25, "flag": True, "lookback": -3, "sizes": [1, 2], "tag": "a"}


def test_parse_column_item_resolves_names_from_parameters_case_insensitively() -> None:
    spec, errors = parse_column_item("MomZ", 'Column("lab.features:momentum", lookback = lookback, '
                                             'cut = THRESH, short = NS.look)', CONTEXT)
    assert errors == []
    assert spec["config"]["params"] == {"cut": 0.5, "lookback": 20, "short": 5}


@pytest.mark.parametrize("text, message", [
    ('Column("lab.features:momentum", lookback = Unknown)', "Unknown"),
    ('Column("lab.features:momentum", lookback = Ensemble(20, 60))', "Ensemble"),
    ('Column("lab.features:momentum", lookback = 60 * 2)', "Parameters name"),
    ('Column("lab.features:momentum", lookback = MA(C, 20))', "Parameters name"),
    ('Column("lab.features:momentum", out = "z") * 2', "whole Data item"),
    ('2 * Column("lab.features:momentum")', "whole Data item"),
    ('Column("lab.features:momentum", lambda = 2)', "'lambda' is a Python keyword"),
    ('Column("lab.features:momentum", class = 2, out = "z")', "'class' is a Python keyword"),
    ('Column()', "one quoted 'module:function'"),
    ('Column("a:b", "c:d")', "one quoted 'module:function'"),
    ('Column(momentum)', "one quoted 'module:function'"),
    ('Column("lab.features")', "module:function"),
    ('Column("lab.features:momentum", out = z)', "out"),
    ('Column("lab.features:momentum", causal_check = off)', "causal_check"),
    ('Column("lab.features:momentum", causal_check = "never")', "causal_check"),
    ('Column("lab.features:momentum", alias = "X")', "alias"),
    ('Column("lab.features:momentum", **opts)', "keyword"),
    ('Column("lab.features:momentum", *args)', "one quoted 'module:function'"),
    ('Column("lab.features:momentum", n = 1, n = 2)', "more than once"),
    ('Column("lab.features:momentum", n = 1, "x")', "not valid"),
    ('MA(C, 20)', "Column("),
])
def test_parse_column_item_errors_name_the_alias(text, message) -> None:
    spec, errors = parse_column_item("MomZ", text, CONTEXT)
    assert spec is None
    assert errors and all("'MomZ'" in error for error in errors), errors
    assert any(message in error for error in errors), errors


def test_parse_column_item_never_imports_the_target(tmp_path, monkeypatch) -> None:
    name = "column_parse_never_imported"
    (tmp_path / f"{name}.py").write_text("raise RuntimeError('imported')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, name)
    spec, errors = parse_column_item("MomZ", f'Column("{name}:f")')
    assert errors == [] and spec is not None
    assert column_trust(f"{name}:f") is True
    assert name not in sys.modules


# --- trust -----------------------------------------------------------------------------------------------------------


class FakeEntryPoint:
    def __init__(self, value: str) -> None:
        self.value = value


def test_column_trust_reads_the_env_var_by_exact_module(monkeypatch) -> None:
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, " lab.features , other")
    assert column_trust("lab.features:momentum") is True
    assert column_trust("lab:momentum") is False
    assert column_trust("lab.features.sub:momentum") is False
    monkeypatch.delenv(TRUSTED_COLUMN_MODULES_ENV)
    assert column_trust("lab.features:momentum") is False


def test_column_trust_reads_entry_points_without_importing(monkeypatch) -> None:
    monkeypatch.delenv(TRUSTED_COLUMN_MODULES_ENV)
    monkeypatch.setattr(columns, "_column_entry_points", lambda: [FakeEntryPoint("lab.features:momentum")])
    assert column_trust("lab.features:other") is True
    assert column_trust("lab:momentum") is False
    assert "lab.features" not in sys.modules


def test_an_entry_point_module_resolves(monkeypatch) -> None:
    monkeypatch.delenv(TRUSTED_COLUMN_MODULES_ENV)
    monkeypatch.setattr(columns, "_column_entry_points",
                        lambda: [FakeEntryPoint(f"{FIXTURES}:rolling_mean")])
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:rolling_mean", alias="AvgC", causal_check="off")], cache, mats)
    assert np.isfinite(out["AvgC"][-1]).all()


def test_an_untrusted_module_is_refused_before_import(tmp_path, monkeypatch) -> None:
    name = "column_untrusted_never_imported"
    (tmp_path / f"{name}.py").write_text("raise RuntimeError('imported')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(FeatureProviderError, match=rf"'MomZ'.*{name}.*not trusted.*{TRUSTED_COLUMN_MODULES_ENV}"):
        script_column_provider(Column(f"{name}:f", alias="MomZ")["config"])
    cache, mats = _panel()
    with pytest.raises(FeatureProviderError, match="'MomZ'"):
        _compute([Column(f"{name}:f", alias="MomZ")], cache, mats)
    assert name not in sys.modules


def test_os_system_is_refused_trusted_or_not(monkeypatch) -> None:
    with pytest.raises(FeatureProviderError, match="'Sys'.*not trusted"):
        script_column_provider(Column("os:system", alias="Sys")["config"])
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, "os")
    with pytest.raises(FeatureProviderError, match=r"'Sys'.*@pt.column"):
        script_column_provider(Column("os:system", alias="Sys")["config"])


def test_a_function_without_the_decorator_is_refused() -> None:
    with pytest.raises(FeatureProviderError, match=r"'Plain'.*not_marked.*@pt.column"):
        script_column_provider(Column(f"{HERE}:not_marked", alias="Plain")["config"])


@pytest.mark.parametrize("kwargs, message", [
    ({"target": f"{HERE}:missing_function"}, "has no function 'missing_function'"),
    ({"target": "tests.no_such_module_here:f"}, "cannot import"),
    ({"target": f"{FIXTURES}:return_and_range", "out": "nope"}, "has no output 'nope'"),
    ({"target": f"{HERE}:two_without_default"}, "declares 2 outputs"),
    ({"target": f"{FIXTURES}:rolling_mean", "windw": 3}, "windw"),
])
def test_resolution_errors_name_the_alias(monkeypatch, kwargs, message) -> None:
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, f"{FIXTURES},{HERE},tests.no_such_module_here")
    with pytest.raises(FeatureProviderError, match=message) as excinfo:
        script_column_provider(Column(alias="MomZ", **kwargs)["config"])
    assert "'MomZ'" in str(excinfo.value)


def test_a_warmup_function_gets_the_parameters_it_names(checks) -> None:
    cache, mats = _panel()
    _compute([Column(f"{HERE}:two_lengths", alias="A", causal_check="on")], cache, mats)
    _compute([Column(f"{HERE}:two_lengths", alias="B", causal_check="on", slow=3, fast=4)], cache, mats)
    assert [call["warmup"] for call in checks] == [5, 3]
    with pytest.raises(FeatureProviderError, match="'W'.*warmup function"):
        script_column_provider(Column(f"{HERE}:bad_warmup", alias="W")["config"])


def test_provider_definition_is_live_capable_and_never_moves_the_start() -> None:
    # Phase 3: live and paper recompute a script column in every step like any feature provider.
    spec = Column(f"{FIXTURES}:return_and_range", out="range", alias="Rng", lookback=4)
    definition = script_column_provider(spec["config"])
    assert definition.name == "Rng"
    assert definition.outputs == ("Rng",)
    assert definition.live_support == "supported"
    assert definition.history_bars_required == 0
    (loaded,) = load_feature_providers(normalize_feature_provider_specs({"feature_providers": [spec]}),
                                       engine_mode="live")
    assert loaded.definition.outputs == ("Rng",)


# --- the adapter: values, labels, cut, warm-up -----------------------------------------------------------------------


def test_rolling_mean_matches_pandas_with_own_bar_warmup() -> None:
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:rolling_mean", alias="AvgC", causal_check="off", window=3)], cache, mats)
    expected = _mask_own_bars(_close_frame(cache, mats).rolling(3).mean().to_numpy(), mats["C"], 3)
    assert out["AvgC"].dtype == np.float64
    np.testing.assert_allclose(out["AvgC"], expected, rtol=0, atol=0, equal_nan=True)
    assert np.isnan(out["AvgC"][:3]).all() and np.isfinite(out["AvgC"][3:]).all()


def test_two_outputs_pick_out_and_warmup_follows_params() -> None:
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:return_and_range", out="ret", alias="Ret", causal_check="off", lookback=4),
                    Column(f"{FIXTURES}:return_and_range", out="range", alias="Rng", causal_check="off", lookback=4)],
                   cache, mats)
    close = _close_frame(cache, mats)
    np.testing.assert_allclose(out["Ret"], _mask_own_bars((close / close.shift(4) - 1).to_numpy(), mats["C"], 4),
                               equal_nan=True)
    assert np.isnan(out["Rng"][:4]).all() and np.isfinite(out["Rng"][4:]).all()


def test_reversed_returned_labels_are_aligned_by_label() -> None:
    cache, mats = _panel()
    np.testing.assert_array_equal(_awkward("reversed", cache, mats), _awkward("plain", cache, mats))
    np.testing.assert_allclose(_awkward("plain", cache, mats), np.asarray(mats["C"], dtype=np.float64))


def test_reversed_panel_symbol_order_follows_the_panel() -> None:
    cache, mats = _panel(symbols=("CCC", "BBB", "AAA"))
    out = _compute([Column(f"{FIXTURES}:rolling_mean", alias="AvgC", causal_check="off", window=2)], cache, mats)
    expected = _mask_own_bars(_close_frame(cache, mats).rolling(2).mean().to_numpy(), mats["C"], 2)
    np.testing.assert_allclose(out["AvgC"], expected, equal_nan=True)


def test_a_missing_bar_extends_the_own_bar_warmup() -> None:
    cache, mats = _panel()
    for key in ("O", "H", "L", "C", "V"):
        mats[key][1, 0] = np.nan
    out = _compute([Column(f"{FIXTURES}:rolling_mean", alias="AvgC", causal_check="off", window=2)], cache, mats)
    # AAA's first two own bars are rows 0 and 2, so rows 0-2 are warm-up; row 3 (rows 2 and 3) is valid again
    assert np.isnan(out["AvgC"][:3, 0]).all()
    assert np.isfinite(out["AvgC"][3:, 0]).all()
    assert np.isnan(out["AvgC"][:2, 1]).all() and np.isfinite(out["AvgC"][2:, 1]).all()


def test_a_symbol_starting_late_gets_its_own_warmup() -> None:
    cache, mats = _panel()
    for key in ("O", "H", "L", "C", "V"):
        mats[key][:5, 2] = np.nan
    out = _compute([Column(f"{FIXTURES}:rolling_mean", alias="AvgC", causal_check="off", window=3)], cache, mats)
    assert np.isnan(out["AvgC"][:8, 2]).all()  # rows 0-4 before the listing, rows 5-7 its first three own bars
    assert np.isfinite(out["AvgC"][8:, 2]).all()
    assert np.isfinite(out["AvgC"][3:, 0]).all()


def test_missing_returned_labels_become_missing_values() -> None:
    cache, mats = _panel()
    plain = _awkward("plain", cache, mats)
    dropped_row = _awkward("dropped_row", cache, mats)
    assert np.isnan(dropped_row[2]).all()
    np.testing.assert_array_equal(np.delete(dropped_row, 2, axis=0), np.delete(plain, 2, axis=0))
    dropped_symbol = _awkward("dropped_symbol", cache, mats)
    assert np.isnan(dropped_symbol[:, 0]).all()
    np.testing.assert_array_equal(dropped_symbol[:, 1:], plain[:, 1:])


def test_bool_output_becomes_float() -> None:
    cache, mats = _panel()
    values = _awkward("bool", cache, mats)
    assert values.dtype == np.float64 and set(np.unique(values)) <= {0.0, 1.0}


@pytest.mark.parametrize("mode, message", [
    ("duplicate_date", "more than once"),
    ("duplicate_symbol", "more than once"),
    ("extra_date", "not in the bars"),
    ("extra_symbol", "'ZZZ' that is not in the bars"),
    ("ndarray", "DataFrame"),
    ("integer_rows", "dates"),
    ("text", "numbers"),
])
def test_bad_returned_labels_or_values_are_refused_naming_the_alias(mode, message) -> None:
    cache, mats = _panel()
    with pytest.raises(FeatureProviderError, match=message) as excinfo:
        _awkward(mode, cache, mats)
    assert "'Odd'" in str(excinfo.value)


def test_labels_are_compared_in_the_panel_timezone() -> None:
    cache, mats = _panel(tz="America/New_York")
    plain = _awkward("plain", cache, mats)
    np.testing.assert_array_equal(_awkward("utc", cache, mats), plain)
    with pytest.raises(FeatureProviderError, match="'Odd'.*timezone"):
        _awkward("naive", cache, mats)


def test_values_after_the_test_end_are_missing_and_unseen() -> None:
    cache, mats = _panel()
    end = pd.DatetimeIndex(cache.all_dates)[7]
    out = _compute([Column(f"{FIXTURES}:peek_next_close", alias="Next", causal_check="off")], cache, mats,
                   {"analysis_end": end.strftime("%Y-%m-%d")})["Next"]
    assert np.isnan(out[8:]).all()
    # the column never saw the bar after the end: its peek on the last test row finds nothing
    assert np.isnan(out[7]).all()
    np.testing.assert_allclose(out[:7], np.asarray(mats["C"][1:8], dtype=np.float64))
    end_date_only = _compute([Column(f"{FIXTURES}:peek_next_close", alias="Next", causal_check="off")], cache, mats,
                             {"end_date": end.strftime("%Y-%m-%d")})["Next"]
    np.testing.assert_array_equal(end_date_only, out)


def test_bars_are_read_only_copies_of_the_panel() -> None:
    cache, mats = _panel()
    SEEN.clear()
    _compute([Column(f"{HERE}:recorder", alias="Seen", causal_check="off")], cache, mats)
    bars = SEEN[0]
    assert bars.C.dtypes.eq(np.float64).all() and bars.C.shape == mats["C"].shape
    assert list(bars.C.columns) == list(cache.symbols)
    assert not np.shares_memory(bars.C.to_numpy(), mats["C"])
    with pytest.raises(AttributeError):
        bars.C = None
    with pytest.raises(ValueError, match="read-only"):
        bars.C.iloc[0, 0] = 1.0


def test_reading_volume_without_volume_is_a_clear_error() -> None:
    cache, mats = _panel()
    ok = _compute([Column(f"{HERE}:volume_mean", alias="AvgV", causal_check="off")], cache, mats)["AvgV"]
    assert np.isfinite(ok[1:]).all()
    mats["V"] = np.zeros_like(mats["V"])
    with pytest.raises(FeatureProviderError, match="'AvgV'.*volume"):
        _compute([Column(f"{HERE}:volume_mean", alias="AvgV", causal_check="off")], cache, mats)
    del mats["V"]
    with pytest.raises(FeatureProviderError, match="'AvgV'.*volume"):
        _compute([Column(f"{HERE}:volume_mean", alias="AvgV", causal_check="off")], cache, mats)
    # a column that never reads V does not need it
    _compute([Column(f"{FIXTURES}:rolling_mean", alias="AvgC", causal_check="off")], cache, mats)


def test_a_failing_function_names_the_alias() -> None:
    cache, mats = _panel()
    with pytest.raises(FeatureProviderError, match="'Bad'.*boom inside the column"):
        _compute([Column(f"{HERE}:broken", alias="Bad", causal_check="off")], cache, mats)


def test_two_columns_from_one_function_use_their_aliases() -> None:
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:rolling_mean", alias="Fast", causal_check="off", window=2),
                    Column(f"{FIXTURES}:rolling_mean", alias="Slow", causal_check="off", window=4)], cache, mats)
    assert set(out) == {"Fast", "Slow"}
    assert np.isfinite(out["Fast"][2]).all() and np.isnan(out["Slow"][2]).all()


@pytest.mark.parametrize("causal", ["on", "off"])
def test_the_adapter_reads_only_what_the_rust_glue_allows(checks, causal) -> None:
    """On the Rust path a provider sees restricted views; probing a missing key or listing them refuses Rust."""
    from photontest.engine.rust.spec import _ProviderCache, _ProviderMatrices

    cache, mats = _panel()
    del mats["V"]
    refused: list[str] = []
    definition = script_column_provider(
        Column(f"{FIXTURES}:return_and_range", out="range", alias="Rng", causal_check=causal)["config"])
    out = definition.compute(_ProviderCache(cache, refused), _ProviderMatrices(mats, refused), {"options": {}})
    assert refused == []
    assert set(out) == {"Rng"} and out["Rng"].shape == mats["C"].shape


# --- look-ahead check hand-off ---------------------------------------------------------------------------------------


def test_the_check_gets_the_inputs_the_full_result_and_a_rerun(checks) -> None:
    cache, mats = _panel()
    out = _compute([Column(f"{FIXTURES}:rolling_mean", alias="AvgC", causal_check="on", window=3)], cache, mats)["AvgC"]
    assert len(checks) == 1
    call = checks[0]
    assert call["alias"] == "AvgC" and call["warmup"] == 3
    assert isinstance(call["key"], str) and call["key"]
    assert list(call["inputs"]) == ["O", "H", "L", "C"]  # V only when the column reads it
    for frame in call["inputs"].values():
        assert frame.shape == mats["C"].shape and frame.dtypes.eq(np.float64).all()
    np.testing.assert_array_equal(call["full"], out)
    rerun = call["run"](call["inputs"])
    np.testing.assert_array_equal(rerun, out)
    cut = call["run"]({key: frame.iloc[:6] for key, frame in call["inputs"].items()})
    assert cut.shape == (6, 3)
    np.testing.assert_array_equal(cut, out[:6])
    late = call["run"]({key: frame.iloc[4:] for key, frame in call["inputs"].items()})
    assert np.isnan(late[:3]).all()  # the rerun masks its own first warm-up bars
    np.testing.assert_allclose(late[3:], out[7:])


def test_the_check_sees_volume_when_read_and_only_up_to_the_test_end(checks) -> None:
    cache, mats = _panel()
    end = pd.DatetimeIndex(cache.all_dates)[9]
    _compute([Column(f"{HERE}:volume_mean", alias="AvgV", causal_check="on")], cache, mats,
             {"analysis_end": end.isoformat()})
    assert list(checks[0]["inputs"]) == ["O", "H", "L", "C", "V"]
    assert len(checks[0]["inputs"]["C"]) == 10 and checks[0]["full"].shape == (10, 3)


def test_the_check_key_follows_settings_and_data(checks) -> None:
    cache, mats = _panel()
    spec = Column(f"{FIXTURES}:rolling_mean", alias="AvgC", causal_check="on", window=3)
    _compute([spec], cache, mats)
    _compute([spec], cache, mats)
    _compute([Column(f"{FIXTURES}:rolling_mean", alias="AvgC", causal_check="on", window=4)], cache, mats)
    changed = {key: value.copy() for key, value in mats.items()}
    changed["C"][-1, 0] *= 1.01
    _compute([spec], cache, changed)
    keys = [call["key"] for call in checks]
    assert keys[0] == keys[1]
    assert len(set(keys)) == 3


def test_causal_check_off_skips_the_check(checks) -> None:
    cache, mats = _panel()
    _compute([Column(f"{FIXTURES}:peek_next_close", alias="Next")], cache, mats)
    _compute([Column(f"{FIXTURES}:peek_next_close", alias="Next", causal_check="off")], cache, mats)
    assert checks == []


def test_the_run_option_check_columns_turns_the_check_on_for_every_item_that_does_not_say(checks) -> None:
    from photontest.engine.options import validate_photon_options

    cache, mats = _panel()
    specs = [Column(f"{FIXTURES}:peek_next_close", alias="Next"),
             Column("tests.test_columns:awkward", alias="Off", causal_check="off")]
    for value, called in ((True, ["Next"]), (False, [])):
        checks.clear()
        options = {"feature_providers": specs, "check_columns": value}
        loaded = load_feature_providers(normalize_feature_provider_specs(options), engine_mode="backtest")
        compute_feature_providers(loaded, cache, mats, engine_mode="backtest", options=options)
        assert [call["alias"] for call in checks] == called
    with pytest.raises(ValueError, match="check_columns.*True or False"):
        validate_photon_options({"check_columns": "yes"})


def test_the_check_runs_through_the_causal_check_module(monkeypatch) -> None:
    """A failing check stops the column with the check's own error (WP2 raises CausalCheckError)."""
    def failing(alias, run, inputs, full, warmup, key, full_history=(), open_inputs=(), tests=()):
        raise causal_check.CausalCheckError(f"Column {alias!r}: cut test failed")

    monkeypatch.setattr(causal_check, "check_column", failing)
    cache, mats = _panel()
    with pytest.raises(FeatureProviderError, match="'Next': cut test failed"):
        _compute([Column(f"{FIXTURES}:peek_next_close", alias="Next", causal_check="on")], cache, mats)


# --- the remembered pass ---------------------------------------------------------------------------------------------

_HELPER_MODULE = '''import photontest as pt


@pt.column("v", warmup=1)
def ret(bars):
    return _ret(bars.C)


def _ret(close):
    return close / close.shift(SHIFT) - 1
'''


def test_a_remembered_pass_follows_the_column_module_file(tmp_path, monkeypatch) -> None:
    """A helper below the column in the same file now peeks; the column's own code is unchanged. After a reload (as a
    notebook's autoreload does) the checks run again and catch it."""
    name = "column_key_helper_edit"
    path = tmp_path / f"{name}.py"
    path.write_text(_HELPER_MODULE.replace("SHIFT", "1"))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, name)
    cache, mats = _panel(n=120)
    spec = Column(f"{name}:ret", alias="R", causal_check="on")
    try:
        _compute([spec], cache, mats)
        path.write_text(_HELPER_MODULE.replace("SHIFT", "-1"))
        importlib.invalidate_caches()
        importlib.reload(sys.modules[name])
        with pytest.raises(causal_check.CausalCheckError, match="'R'"):
            _compute([spec], cache, mats)
    finally:
        sys.modules.pop(name, None)


def test_a_remembered_pass_follows_the_resolved_parameters(checks, monkeypatch) -> None:
    cache, mats = _panel()
    _compute([Column(f"{HERE}:lead_close", alias="Lead", causal_check="on")], cache, mats)
    _compute([Column(f"{HERE}:lead_close", alias="Lead", causal_check="on", lead=0)], cache, mats)
    monkeypatch.setattr(lead_close, "__defaults__", (1,))  # same code and file, a new default
    _compute([Column(f"{HERE}:lead_close", alias="Lead", causal_check="on")], cache, mats)
    keys = [call["key"] for call in checks]
    assert keys[0] == keys[1] != keys[2]


def test_a_column_without_a_source_file_is_never_remembered(checks, monkeypatch) -> None:
    name = "column_key_no_source_file"
    module = types.ModuleType(name)
    code = "import photontest as pt\n\n@pt.column('v')\ndef close(bars):\n    return bars.C\n"
    exec(compile(code, "<generated>", "exec"), module.__dict__)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, name)
    cache, mats = _panel()
    _compute([Column(f"{name}:close", alias="Gen", causal_check="on")], cache, mats)
    assert len(checks) == 1 and checks[0]["key"] == ""


# --- which symbols the column sees -----------------------------------------------------------------------------------


def test_a_ticker_with_no_bar_up_to_the_end_is_not_shown(checks) -> None:
    """A daily average that fills gaps with zero does not change when a ticker listing after the end is in the data."""
    cache, mats = _panel(symbols=("AAA", "BBB", "CCC", "LATE"))
    for key in mats:
        mats[key][:9, 3] = np.nan  # LATE's first bar is row 9, after the end (row 7)
    three = SimpleNamespace(all_dates=cache.all_dates, symbols=["AAA", "BBB", "CCC"])
    three_mats = {key: value[:, :3].copy() for key, value in mats.items()}
    options = {"analysis_end": pd.DatetimeIndex(cache.all_dates)[7].strftime("%Y-%m-%d")}
    spec = Column(f"{HERE}:gap_filled_mean_return", alias="Avg", causal_check="on")
    with_late = _compute([spec], cache, mats, options)["Avg"]
    without = _compute([spec], three, three_mats, options)["Avg"]
    assert np.isfinite(without[:8]).all()
    np.testing.assert_array_equal(with_late[:, :3], without)
    assert np.isnan(with_late[:, 3]).all()
    assert list(checks[0]["inputs"]["C"].columns) == ["AAA", "BBB", "CCC"]
    assert checks[0]["full"].shape == (8, 3)


def test_a_rerun_shows_only_tickers_with_a_bar_in_its_rows(checks) -> None:
    cache, mats = _panel()
    for key in mats:
        mats[key][:6, 2] = np.nan  # CCC's first bar is row 6
    SEEN.clear()
    out = _compute([Column(f"{HERE}:recorder", alias="Seen", causal_check="on")], cache, mats)["Seen"]
    assert list(SEEN[-1].C.columns) == ["AAA", "BBB", "CCC"]
    cut = checks[0]["run"]({key: frame.iloc[:6] for key, frame in checks[0]["inputs"].items()})
    assert list(SEEN[-1].C.columns) == ["AAA", "BBB"]
    assert cut.shape == (6, 3) and np.isnan(cut[:, 2]).all()
    np.testing.assert_array_equal(cut[:, :2], out[:6, :2])


# --- end to end (Python core) ----------------------------------------------------------------------------------------


def _trending_frame(n: int = 12) -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-03-06", periods=n, freq="B")
    rows = []
    for symbol, start, step in (("ALPHA", 10.0, 0.5), ("BETA", 20.0, -0.4)):
        for index, day in enumerate(dates):
            close = start + step * index
            rows.append({"date": day, "symbol": symbol, "open": close * 0.99, "high": close * 1.01,
                         "low": close * 0.98, "close": close, "volume": 1_000_000.0})
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def test_run_backtest_reads_a_script_column_by_its_alias() -> None:
    from photontest.engine.run import run_backtest

    strategy = pt.AdvancedStrategy(name="AboveMean", side="long", entry_setup="C > AvgC",
                                   exit_rule="bars_held >= 2", setup_score="C", max_positions=1,
                                   qty_type="shares", quantity=1)
    result = run_backtest(strategy, _trending_frame(), options={
        "feature_providers": [Column(f"{FIXTURES}:rolling_mean", alias="AvgC", causal_check="off", window=3)]})
    assert result["trades"]
    assert {trade["symbol"] for trade in result["trades"]} == {"ALPHA"}


def _bars_frame(n: int = 40) -> pd.DataFrame:
    dates = pd.bdate_range(end="2024-03-28", periods=n)
    frames = []
    for i, symbol in enumerate(("AAA", "BBB", "CCC")):
        k = np.arange(n)
        close = 50 + 3 * np.sin(k * .4 * (i + 1)) + .1 * k
        frames.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": close, "H": close + 1, "L": close - 1,
                                    "C": close, "V": 1000. + k}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _hold() -> list:
    return [pt.AdvancedStrategy(name="Hold", side="long", entry_setup="C > 0", exit_rule="bars_held >= 2",
                                setup_score="C", qty_type="shares", quantity=1, max_positions=2)]


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_orders_mode_computes_a_column_only_up_to_the_last_real_bar(core) -> None:
    """Orders mode appends a made-up next bar. The column never sees it: a peek at the next close finds nothing on
    the last real bar, and every column is missing on the made-up bar."""
    if core == "rust_only":
        pytest.importorskip("photon_rust_core")
    from photontest.engine.orders_mode import emit_next_bar_orders

    frame = _bars_frame()
    providers = [Column(f"{FIXTURES}:peek_next_close", alias="Next", causal_check="off"),
                 Column(f"{FIXTURES}:rolling_mean", alias="AvgC", causal_check="off", window=3)]
    orders = emit_next_bar_orders(_hold(), frame, 100_000.0,
                                  {"allocator_mode": "realtest", "core": core, "feature_providers": providers})
    rows, symbols = orders.feature_values["rows"], orders.feature_values["symbols"]
    assert set(rows) == {orders.last_timestamp, orders.timestamp}
    last, made_up = rows[orders.last_timestamp], rows[orders.timestamp]
    assert np.isnan(last["next"]).all()
    expected = frame["C"].unstack("symbol").rolling(3).mean().iloc[-1][symbols].to_numpy()
    np.testing.assert_allclose(last["avgc"], expected)
    assert np.isnan(made_up["next"]).all() and np.isnan(made_up["avgc"]).all()


def _run_core(core: str, providers: list):
    from photontest.engine.run import run_backtest

    return run_backtest(_hold(), _bars_frame(120), 100_000.0,
                        {"allocator_mode": "realtest", "core": core, "feature_providers": providers})


@pytest.mark.parametrize("core", ["rust", "rust_only"])
def test_a_column_error_on_rust_is_the_column_error_and_runs_once(core) -> None:
    pytest.importorskip("photon_rust_core")
    CALLS.clear()
    with pytest.raises(FeatureProviderError, match=r"'Bad' \(tests.test_columns:counted\) failed: .*boom") as error:
        _run_core(core, [Column(f"{HERE}:counted", alias="Bad", causal_check="off")])
    assert "Rust" not in str(error.value)
    assert CALLS == ["fail"]  # no second run on the Python engine


@pytest.mark.parametrize("core", ["rust", "rust_only"])
def test_a_column_load_error_on_rust_is_the_column_error(core, monkeypatch) -> None:
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust import dispatch

    monkeypatch.setattr(dispatch, "_warned_reasons", set())
    monkeypatch.setenv(TRUSTED_COLUMN_MODULES_ENV, FIXTURES)  # this test module is not trusted here
    with warnings.catch_warnings():
        warnings.simplefilter("error", dispatch.CoreFallbackWarning)
        with pytest.raises(FeatureProviderError, match="'Bad'.*not trusted") as error:
            _run_core(core, [Column(f"{HERE}:counted", alias="Bad")])
    assert "Rust" not in str(error.value)


@pytest.mark.parametrize("core", ["rust", "rust_only"])
def test_a_failed_look_ahead_check_on_rust_is_the_check_error(core) -> None:
    pytest.importorskip("photon_rust_core")
    CALLS.clear()
    with pytest.raises(causal_check.CausalCheckError, match="'Peek'"):
        _run_core("python", [Column(f"{HERE}:counted", alias="Peek", causal_check="on", mode="peek")])
    on_python = len(CALLS)
    CALLS.clear()
    with pytest.raises(causal_check.CausalCheckError, match="'Peek'") as error:
        _run_core(core, [Column(f"{HERE}:counted", alias="Peek", causal_check="on", mode="peek")])
    assert "Rust" not in str(error.value)
    assert len(CALLS) == on_python  # the column and its checks ran once, on Rust only


def test_a_failing_config_provider_keeps_the_rust_refusal_and_fallback(monkeypatch) -> None:
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust import dispatch
    from photontest.engine.rust.dispatch import CoreFallbackWarning, RustFallbackRefused

    monkeypatch.setattr(dispatch, "_warned_reasons", set())
    provider = [f"{HERE}:build_failing_provider"]
    with pytest.raises(RustFallbackRefused, match="boom inside a config provider"):
        _run_core("rust_only", provider)
    with pytest.warns(CoreFallbackWarning), pytest.raises(FeatureProviderError, match="boom inside a config provider"):
        _run_core("rust", provider)


def test_a_warmup_zero_column_is_missing_before_a_late_symbols_first_bar_and_passes_the_checks():
    """Rows before a symbol's first bar are missing for every column (warm-up 0 too), so a ticker that starts
    after the middle of history does not make a plain per-symbol column fail the look-ahead checks."""
    cache, mats = _panel(n=120)
    late = 2
    for key in ("O", "H", "L", "C", "V"):
        mats[key] = mats[key].copy()
        mats[key][:90, late] = np.nan
    out = _compute([Column("tests.columns_fixtures:up_day", alias="Up", causal_check="on")], cache, mats)["Up"]
    assert np.isnan(out[:90, late]).all()
    assert np.isfinite(out[90:, late]).all()
    assert np.isfinite(out[:, 0]).all()


@column("value")
def held_size(bars):
    """10 wherever the close is positive: a gap day would read 0 (NaN > 0 is False) unless masked."""
    return 10.0 * (bars.C > 0)


def test_a_column_is_missing_on_a_gap_day_after_the_symbols_first_bar():
    """A row where the symbol has no bar is no decision (missing), not the function's value there: a target owner
    reading 10 * (C > 0) would otherwise sell on the gap day and buy back when trading resumes."""
    cache, mats = _panel(n=120)
    for key in ("O", "H", "L", "C", "V"):
        mats[key] = mats[key].copy()
        mats[key][50, 1] = np.nan  # BBB has no bar on row 50
    out = _compute([Column(f"{HERE}:held_size", alias="Size")], cache, mats)["Size"]
    assert np.isnan(out[50, 1])
    np.testing.assert_array_equal(np.delete(out[:, 1], 50), 10.0)
    np.testing.assert_array_equal(out[:, [0, 2]], 10.0)
