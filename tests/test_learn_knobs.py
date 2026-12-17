"""The manual Learn knobs: ``rows = <condition>`` (train and forecast only where it holds), ``recency = <half-life>``
and ``monotone = [...]`` in the spec, the pinned line, the walk-forward, RTS scripts and both cores.

Learn items here use ridge or logistic (no LightGBM), except where a test is about ``monotone``.
"""
from __future__ import annotations

import json
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import photontest as pt
import photontest.learn.prepass as prepass
from photontest.learn import fit as fit_module
from photontest.learn import learners
from photontest.learn.spec import learn_specs, parse_learn_item, pinned_line, resolve_settings
from photontest.learn.targets import Labels, labels, parse_target
from tests import learn_fixtures as lf

DAILY = {"intraday": False, "trading_days_per_year": 252, "bars_per_session": 1}


# --- the spec and the pinned line ------------------------------------------------------------------------------------


def test_new_settings_parse_and_the_pinned_line_reads_back():
    spec, problems = parse_learn_item("Pred", "Learn(target = FwdRet(5), features = [IBS, RSI(C, 2)], "
                                              "rows = C > MA(C,  200) and IBS < 0.5, model = trees, recency = HL, "
                                              "monotone = [+1, -1])", {"hl": 250})
    assert not problems
    assert (spec["rows"], spec["rows_text"], spec["recency"], spec["monotone"]) == (
        "C > MA(C, 200) and IBS < 0.5", "C > MA(C, 200) and IBS < 0.5", 250, [1, -1])
    line = pinned_line(resolve_settings(spec, **DAILY))
    assert line == ("Learn(target = FwdRet(5), features = [IBS, RSI(C, 2)], rows = C > MA(C, 200) and IBS < 0.5, "
                    "model = trees, retrain = Monthly, window = 2520, pool = all, seed = 1, recency = 250, "
                    "monotone = [1, -1])")
    again, problems = parse_learn_item("Pred", line)
    assert not problems and pinned_line(resolve_settings(again, **DAILY)) == line


def test_a_spec_without_the_new_settings_is_what_earlier_versions_made():
    spec = pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model="ridge")
    assert list(spec) == ["alias", "target", "target_text", "features", "feature_texts", "model", "retrain", "window",
                          "pool", "seed"]
    assert pinned_line(resolve_settings(spec, **DAILY)) == ("Learn(target = FwdRet(5), features = [IBS], model = "
                                                            "ridge, retrain = Monthly, window = 2520, pool = all, "
                                                            "seed = 1)")
    assert learn_specs({"learn": [spec]}) == [spec]


@pytest.mark.parametrize("settings, problem", [
    ({"rows": "FwdRet(2) > 0"}, "rows (FwdRet(2) > 0) reads FwdRet(...), which looks at future bars"),
    ({"rows": "  "}, "rows must be formula text"),
    ({"recency": 0}, "recency must be a half-life in bars, a number above 0"),
    ({"recency": True}, "recency must be a half-life in bars"),
    ({"recency": float("inf")}, "recency must be a half-life in bars"),
])
def test_bad_settings_are_refused_by_name(settings, problem):
    with pytest.raises(ValueError, match=problem.replace("(", r"\(").replace(")", r"\)")):
        pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model="ridge", **settings)


def test_a_feature_reading_barrier_is_refused():
    with pytest.raises(ValueError, match=r"reads Barrier\(...\), which looks at future bars"):
        pt.Learn("FwdRet(5)", ["Barrier(0.1, 0.1, 3)"], alias="Pred", model="ridge")


def test_learn_specs_keep_the_new_settings():
    spec = pt.Learn("Barrier(0.05, 0.03, 10)", ["IBS"], alias="Pred", model="logistic", rows="C > O", recency=100.5)
    assert learn_specs({"learn": [spec]}) == [spec]
    assert spec["rows"] == spec["rows_text"] == "C > O" and spec["recency"] == 100.5


# --- recency ---------------------------------------------------------------------------------------------------------


def test_recency_halves_a_date_weight_every_half_life_and_off_keeps_todays_weights():
    rows = np.array([0, 0, 0, 0, 10, 10, 20])
    plain = fit_module._weights(rows)
    np.testing.assert_array_equal(fit_module._weights(rows, 20, None), plain)
    w = fit_module._weights(rows, 20, 10)
    per_date = {row: w[rows == row].sum() for row in (0, 10, 20)}
    assert per_date[10] / per_date[0] == pytest.approx(2.0) and per_date[20] / per_date[10] == pytest.approx(2.0)
    assert w.mean() == pytest.approx(1.0)
    assert len(set(w[rows == 0])) == 1   # cells of one date still share its weight


def _spy_weights(monkeypatch):
    seen = []
    original = learners.fit

    def spy(model, X, y, w, **kwargs):
        seen.append(np.array(w))
        return original(model, X, y, w, **kwargs)

    monkeypatch.setattr(learners, "fit", spy)
    return seen


def _walk(panel, rows=None, **settings):
    label = labels(parse_target("FwdRet(3)"), panel.O, panel.C, panel.member, panel.dates, panel.symbols)
    base = {"target": "FwdRet(3)", "retrain": 40, "window": 150, "min_history_bars": 150, "pool": "all"}
    return fit_module.walk_forward({"f": panel.feature}, label, panel.member, panel.dates, {**base, **settings},
                                   model="ridge", seed=1, **({} if rows is None else {"rows": rows}))


def test_recency_reaches_the_fits_and_none_is_the_default(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=2, days=400, symbols=6)
    seen = _spy_weights(monkeypatch)
    plain = _walk(panel)
    plain_weights = list(seen)
    seen.clear()
    unset = _walk(panel, recency=None)
    np.testing.assert_array_equal(plain["pred"], unset["pred"])
    assert all(np.array_equal(a, b) for a, b in zip(plain_weights, seen))
    seen.clear()
    recent = _walk(panel, recency=20)
    w = seen[0]
    # The first fit's last training date (4 bars before its cutoff: FwdRet(3) completes then) against its first
    # (149 bars before it).
    assert w[-1] / w[0] == pytest.approx(0.5 ** (-145 / 20), rel=1e-9)
    assert not np.array_equal(plain["pred"], recent["pred"])


# --- rows ------------------------------------------------------------------------------------------------------------


def test_rows_train_and_forecast_only_where_the_condition_holds(monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=2, days=400, symbols=6)
    condition = np.random.default_rng(1).random(panel.C.shape) < 0.6
    out = _walk(panel, rows=condition, rows_text="random")
    # The same fits as labels that exist only where the condition holds.
    label = labels(parse_target("FwdRet(3)"), panel.O, panel.C, panel.member, panel.dates, panel.symbols)
    hidden = Labels(y=np.where(condition, label.y, np.nan), k=label.k, counts=label.counts)
    reference = fit_module.walk_forward({"f": panel.feature}, hidden, panel.member, panel.dates,
                                        {"target": "FwdRet(3)", "retrain": 40, "window": 150,
                                         "min_history_bars": 150, "pool": "all"}, model="ridge", seed=1)
    assert np.isnan(out["pred"][~condition]).all()
    np.testing.assert_array_equal(out["pred"][condition], reference["pred"][condition])
    assert out["rows_per_fit"] == reference["rows_per_fit"]


def test_a_rows_condition_changes_the_fit_store_key(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path / "store"))
    panel = lf.planted_edge(seed=2, days=300, symbols=6)
    every = np.ones(panel.C.shape, dtype=bool)
    _walk(panel)
    before = set((tmp_path / "store").iterdir())
    _walk(panel, rows=every, rows_text="1")       # the same training rows, another setting: new keys
    assert set((tmp_path / "store").iterdir()) > before


def test_rows_go_through_the_engine_with_the_feature_rules(monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=3, days=300, symbols=8)
    seen = []
    original = prepass.run_learn

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append(out)
        return out

    monkeypatch.setattr(prepass, "run_learn", spy)
    learn = pt.Learn("Barrier(0.01, 0.01, 3)", ["C / O - 1"], alias="Pred", model="logistic", retrain=20,
                     window=100, rows="C > MA(C, 5)")
    strategy = pt.AdvancedStrategy(name="Q", side="long", entry_setup="Pred > 0.5", exit_rule="bars_held >= 2",
                                   setup_score="Pred", qty_type="percent", quantity=0.1, max_positions=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pt.engine.run.run_backtest([strategy], panel.frame(), 100_000.0,
                                   {"learn": [learn], "core": "python", "allocator_mode": "realtest"})
    (outputs, block, _), = seen
    above = panel.C > pd.DataFrame(panel.C).rolling(5).mean().to_numpy()
    pred = outputs["Pred"]
    assert np.isnan(pred[~above]).all() and np.isfinite(pred[above][-200:]).all()
    assert block["items"][0]["rows_filter"] == "C > MA(C, 5)"
    bad = pt.Learn("FwdRet(5)", ["C / O - 1"], alias="Pred", model="ridge", rows="Pred > 0")
    with pytest.raises(ValueError, match=r"Learn 'Pred' rows \(Pred > 0\): reads Learn 'Pred'"):
        pt.engine.run.run_backtest([strategy], panel.frame(), 100_000.0, {"learn": [bad], "core": "python"})


# --- RTS scripts -----------------------------------------------------------------------------------------------------

HEAD = """Import:
    DataSource: CSV
    CSVFile: bars.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    BarSize: Daily
    SaveAs: bars.rtd

Settings:
    DataFile: bars.rtd
    StartDate: Earliest
    EndDate: Latest
"""

SCRIPT = HEAD + """
Library:
    Twice: Arg1 * 2

Data:
    IBS: (C - L) / (H - L)
    Win: Learn(target = Barrier(0.03, 0.02, 5),
               features = [IBS, RSI(C, 2), C / MA(C, 20) - 1],
               rows = C > MA(C, 20) and Twice(IBS) < 1.6,
               model = logistic, retrain = 20, window = 150)

Strategy: Odds
    Side: Long
    EntrySetup: Win > 0.4
    ExitRule: BarsHeld >= 5
    SetupScore: Win
    MaxPositions: 3
    QtyType: Percent
    Quantity: 30
"""


@pytest.fixture
def rts_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("PHOTONTEST_DEFAULT_DATA", raising=False)
    monkeypatch.setenv("PHOTONTEST_GUI_SETTINGS_PATH", str(tmp_path / "settings" / "settings.json"))
    panel = lf.planted_edge(seed=6, days=420, symbols=8)
    rows, cols = np.nonzero(np.isfinite(panel.C))
    pd.DataFrame({"Date": panel.dates[rows].strftime("%Y-%m-%d"), "Symbol": np.asarray(panel.symbols)[cols],
                  **{name: np.round(getattr(panel, key)[rows, cols], 4) for name, key in
                     (("Open", "O"), ("High", "H"), ("Low", "L"), ("Close", "C"), ("Volume", "V"))}}
                 ).to_csv(tmp_path / "bars.csv", index=False)
    return tmp_path


def _write(folder, text, name="case.rts"):
    path = folder / name
    path.write_text(text)
    return path


def test_an_rts_rows_condition_is_read_like_a_feature(rts_folder):
    from photontest.rts_import import import_rts

    config, notes = import_rts(_write(rts_folder, SCRIPT), read_bars=False)
    assert not [note for note in notes if note.level == "error"], notes
    (spec,) = config["engine_options"]["learn"]
    assert spec["target"] == "Barrier(0.03, 0.02, 5)"
    assert spec["rows_text"] == "C > MA(C, 20) and Twice(IBS) < 1.6"
    assert "twice" not in spec["rows"].casefold() and "* 2" in spec["rows"]   # the Library call expands
    assert "recency" not in spec and "monotone" not in spec


@pytest.mark.parametrize("change, problem", [
    ("rows = C > MA(C, 20) and Twice(IBS) < 1.6", None),
    ("rows = FwdRet(2) > 0", "rows (FwdRet(2) > 0) reads FwdRet(...)"),
    ("rows = Win > 0", "rows (Win > 0): reads Learn 'Win'"),
    ("rows = C > Extern($AAA, C)", "rows (C > Extern($AAA, C)): Extern(...) is not available"),
    ("rows = BarsHeld > 2", "rows (BarsHeld > 2): 'bars_held' needs the run's positions or trades"),
])
def test_check_refuses_a_rows_condition_the_run_refuses(rts_folder, change, problem):
    from photontest.rts_check import check_rts

    text = SCRIPT.replace("rows = C > MA(C, 20) and Twice(IBS) < 1.6", change)
    found = [item.message for item in check_rts(_write(rts_folder, text)) if item.severity == "error"]
    if problem is None:
        assert not found
    else:
        assert len(found) == 1 and problem in found[0], found


def test_barrier_outside_a_learn_target_is_refused(rts_folder):
    from photontest.rts_import import import_rts

    text = SCRIPT.replace("EntrySetup: Win > 0.4", "EntrySetup: Win > 0.4 and Barrier(0.1, 0.1, 3) > 0")
    _, notes = import_rts(_write(rts_folder, text), read_bars=False)
    assert any("Barrier(...) reads future bars; it is allowed only as the target of a Learn(...)" in note.message
               for note in notes if note.level == "error")


def test_check_and_expand_of_an_sk_script_never_import_scikit_learn(rts_folder):
    text = SCRIPT.replace("model = logistic", 'model = sk("sklearn.ensemble:RandomForestClassifier", '
                                              'n_estimators = 20, max_depth = 3)')
    path = _write(rts_folder, text)
    code = ("import sys\n"
            "from photontest.rts_check import check_rts\n"
            "from photontest.rts_expand import expand_rts\n"
            "from photontest_mcp.script_tools import script_tool\n"
            f"check_rts({str(path)!r})\n"
            f"expand_rts({str(path)!r})\n"
            f"assert script_tool('check_script', {{'path': {str(path)!r}}}, [{str(rts_folder)!r}])['ok'] is True\n"
            "print('sklearn' in sys.modules, 'lightgbm' in sys.modules)\n")
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True,
                         cwd=str(rts_folder)).stdout
    assert out.strip().splitlines()[-1] == "False False"


def test_expand_keeps_rows_and_sk_and_imports_the_same(rts_folder):
    from photontest.rts_expand import expand_rts
    from photontest.rts_import import import_rts

    text = SCRIPT.replace("model = logistic", 'model = sk("sklearn.linear_model:LogisticRegression", C = 0.5)')
    path = _write(rts_folder, text)
    expanded = expand_rts(path)
    assert "rows = C > MA(C, 20) and" in expanded and 'sk("sklearn.linear_model:LogisticRegression", C = 0.5)' \
        in expanded
    again = _write(rts_folder, expanded, "expanded.rts")
    (first,), (second,) = (import_rts(item, read_bars=False)[0]["engine_options"]["learn"] for item in (path, again))
    assert first["rows"] == second["rows"] and first["model"] == second["model"] == {
        "sk": "sklearn.linear_model:LogisticRegression", "params": {"C": 0.5}}


def test_rows_and_barrier_give_the_same_forecasts_on_both_cores(rts_folder, monkeypatch):
    pytest.importorskip("photon_rust_core")
    from photontest.realtest_execution import run_rts

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    seen = []
    original = prepass.run_learn

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append({alias: np.array(values) for alias, values in out[0].items()})
        return out

    monkeypatch.setattr(prepass, "run_learn", spy)
    path = _write(rts_folder, SCRIPT)
    python = run_rts(path, engine_options={"core": "python"})
    rust = run_rts(path, engine_options={"core": "rust_only"})
    assert rust.core_path == "rust", rust.core_fallback
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0]["Win"], seen[1]["Win"])
    assert np.isfinite(seen[0]["Win"]).sum() > 500 and np.isnan(seen[0]["Win"]).sum() > 500
    assert len(python.results[0]["trades"]) > 10
    pd.testing.assert_frame_equal(pd.DataFrame(python.results[0]["trades"]), pd.DataFrame(rust.results[0]["trades"]))
    assert json.dumps(rust.results[0]["learn"]) == json.dumps(python.results[0]["learn"])


def test_a_short_half_life_on_old_rows_keeps_finite_weights():
    rows = np.array([0, 0, 5, 9])
    w = fit_module._weights(rows, 3000, 1)   # the newest row is 2991 bars before the cutoff
    assert np.isfinite(w).all() and w.mean() == pytest.approx(1.0)
    np.testing.assert_allclose(w, fit_module._weights(rows, 9, 1))   # ages count from the newest row


# --- weights = unique (M3) -------------------------------------------------------------------------------------------


def test_weights_unique_parses_shows_in_the_pinned_line_and_reads_back():
    spec, problems = parse_learn_item("Pred", "Learn(target = Barrier(0.04, 0.03, 10), features = [IBS], "
                                              "rows = C > O, weights = Unique, recency = 500)")
    assert not problems and spec["weights"] == "unique"
    line = pinned_line(resolve_settings(spec, **DAILY))
    assert line.endswith("seed = 1, weights = unique, recency = 500)"), line
    again, problems = parse_learn_item("Pred", line)
    assert not problems and again["weights"] == "unique" and pinned_line(resolve_settings(again, **DAILY)) == line
    assert learn_specs({"learn": [spec]}) == [spec]


def test_weights_dates_is_the_default_and_leaves_the_spec_as_earlier_versions_made_it():
    plain = pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model="ridge")
    assert pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model="ridge", weights="dates") == plain
    spec, problems = parse_learn_item("Pred", "Learn(target = FwdRet(5), features = [IBS], model = ridge, "
                                              "weights = dates)")
    assert not problems and spec == plain and "weights" not in pinned_line(resolve_settings(spec, **DAILY))
    unique = pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model="ridge", weights="unique")
    assert unique == {**plain, "weights": "unique"} and learn_specs({"learn": [unique]}) == [unique]


@pytest.mark.parametrize("value", ["trades", "", 1])
def test_a_bad_weights_value_is_refused_by_name(value):
    with pytest.raises(ValueError, match="weights must be dates or unique"):
        pt.Learn("FwdRet(5)", ["IBS"], alias="Pred", model="ridge", weights=value)


def test_uniqueness_is_the_mean_of_one_over_the_concurrency_over_each_span():
    # k = 3: a cell on row t spans rows t + 1 to t + 3. Symbol 0 has two overlapping cells, symbol 1 two apart, symbol 2
    # three in a row. Cells are given out of order.
    rows = np.array([1, 0, 0, 0, 1, 2, 4])
    cols = np.array([0, 0, 1, 2, 2, 2, 1])
    u = fit_module._uniqueness(rows, cols, rows + 3)
    expected = [(1 / 2 + 1 / 2 + 1) / 3, (1 + 1 / 2 + 1 / 2) / 3, 1.0, (1 + 1 / 2 + 1 / 3) / 3,
                (1 / 2 + 1 / 3 + 1 / 2) / 3, (1 / 3 + 1 / 2 + 1) / 3, 1.0]
    np.testing.assert_allclose(u, expected, rtol=1e-12)
    assert fit_module._uniqueness(rows[:0], cols[:0], rows[:0]).shape == (0,)


def test_unique_weights_multiply_each_date_share_by_the_uniqueness():
    rows = np.array([0, 0, 1, 2])
    u = np.array([0.5, 1.0, 0.25, 1.0])
    w = fit_module._weights(rows, 2, None, u)
    raw = np.array([0.5 * 0.5, 0.5 * 1.0, 0.25, 1.0])
    np.testing.assert_allclose(w, raw * (4 / raw.sum()), rtol=1e-12)
    np.testing.assert_array_equal(fit_module._weights(rows, 2, 10, np.ones(4)), fit_module._weights(rows, 2, 10))


def _sparse(panel, share=0.3, seed=1):
    return np.random.default_rng(seed).random(panel.C.shape) < share


def test_unique_weights_reach_the_fits_and_change_them_on_overlapping_sparse_rows(monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=2, days=400, symbols=6)
    condition = _sparse(panel)
    seen = _spy_weights(monkeypatch)
    dates = _walk(panel, rows=condition, rows_text="random")
    dates_weights = list(seen)
    seen.clear()
    unique = _walk(panel, rows=condition, rows_text="random", weights="unique")
    assert len(seen) == len(dates_weights)
    assert not np.allclose(seen[0], dates_weights[0])
    assert not np.allclose(unique["pred"], dates["pred"], equal_nan=True)
    assert "mean_uniqueness" not in dates
    means = unique["mean_uniqueness"]
    assert len(means) == len(unique["cutoffs"]) and all(0 < value < 1 for value in means if value is not None)


def test_with_no_overlap_unique_gives_the_dates_weights(monkeypatch):
    # FwdRet(1, Close) completes one bar after its row: no two labels of a symbol share a bar.
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=2, days=300, symbols=6)
    label = labels(parse_target("FwdRet(1, Close)"), panel.O, panel.C, panel.member, panel.dates, panel.symbols)
    assert label.k == 1
    base = {"target": "FwdRet(1, Close)", "retrain": 40, "window": 150, "min_history_bars": 150, "pool": "all"}
    seen = _spy_weights(monkeypatch)
    out = {}
    for weights in ("dates", "unique"):
        seen.clear()
        out[weights] = (fit_module.walk_forward({"f": panel.feature}, label, panel.member, panel.dates,
                                                {**base, "weights": weights}, model="ridge", seed=1,
                                                rows=_sparse(panel)), list(seen))
    for a, b in zip(out["dates"][1], out["unique"][1], strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12)
    np.testing.assert_allclose(out["dates"][0]["pred"], out["unique"][0]["pred"], rtol=1e-12, equal_nan=True)
    assert set(out["unique"][0]["mean_uniqueness"]) == {1.0}


@pytest.mark.parametrize("shift", [0, 252])
def test_a_placebo_counts_overlap_over_its_shifted_outcome(monkeypatch, shift):
    # Codex M3 review: the placebo's labels lie `shift` bars after their row and complete k + shift bars after it.
    # Uniqueness counted the wait before the outcome as shared bars, so five one-bar labels that never overlap got
    # weights other than 1 and the placebo forecast moved. They span only their own outcome bars now.
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    n, cutoff = 302, 300
    dates = pd.bdate_range("2020-01-01", periods=n)
    price = 100.0 * np.cumprod(1.0 + np.random.default_rng(42).normal(0, 0.02, n))[:, None]
    member = np.ones_like(price, dtype=bool)
    rows = np.zeros_like(member)
    rows[[2, 3, 5, 15, 41, 301]] = True
    label = labels(parse_target("FwdRet(1, Close)"), price, price, member, dates, ["A"])
    settings = {"target": "FwdRet(1, Close)", "retrain": n, "window": n, "min_history_bars": cutoff, "pool": "all",
                "label_shift": shift}
    seen = _spy_weights(monkeypatch)
    out = {}
    for weights in ("dates", "unique"):
        seen.clear()
        out[weights] = fit_module.walk_forward({"f": np.cos(np.arange(n)[:, None] / 6)}, label, member, dates,
                                               {**settings, "weights": weights}, model="ridge", seed=1, rows=rows)
        (used,) = seen
        assert used.size == 5
        np.testing.assert_array_equal(used, np.ones(5))
    assert out["unique"]["pred"][-1, 0] == out["dates"]["pred"][-1, 0]
    assert out["unique"]["mean_uniqueness"] == [1.0]


def test_a_unique_placebo_has_its_own_store_keys(monkeypatch, tmp_path):
    # Placebo fits and searches with weights = unique, stored before the shifted spans, had other weights: their
    # headers name the shift now, so no stored one is reused. Other headers are as before.
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(tmp_path))
    extras = []
    original, original_search = fit_module._header, fit_module._search_header
    monkeypatch.setattr(fit_module, "_header", lambda *args: extras.append(args[-1]) or original(*args))
    monkeypatch.setattr(fit_module, "_search_header",
                        lambda *args: extras.append(args[-1]) or original_search(*args))
    panel = lf.planted_edge(seed=2, days=300, symbols=4)
    for weights, shift, budget in (("unique", 252, None), ("unique", 252, "normal"), ("dates", 252, None),
                                   ("unique", 0, None)):
        extras.clear()
        _walk(panel, weights=weights, label_shift=shift, window=30, min_history_bars=0, retrain=10,
              **({"budget": budget} if budget else {}))
        assert extras
        assert all(extra.get("span_shift") == (shift if weights == "unique" and shift else None)
                   for extra in extras), (weights, shift, extras)


def test_uniqueness_is_counted_a_block_of_symbols_at_a_time():
    # Codex M3 review: a sparse, wide fit (6002 bars, 800 symbols, 2400 labels) allocated several dense bars x symbols
    # matrices and ran out of memory where date weights did not. Each block of symbols is counted alone now, with the
    # same numbers.
    import tracemalloc

    width, n = 800, 6002
    symbols = np.arange(width)
    rows = np.concatenate([5 + symbols % 17, n - 22 - symbols % 29, n - 23 - symbols % 29])
    cols = np.tile(symbols, 3)
    done = rows + 6
    tracemalloc.start()
    try:
        u = fit_module._uniqueness(rows, cols, done)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 16 * 2**20, peak   # one dense matrix is 36.6 MiB
    expected = np.empty(rows.size)
    for i, (r, j, e) in enumerate(zip(rows, cols, done)):
        others = (cols == j)
        concurrency = [int(np.sum(others & (rows + 1 <= s) & (s <= done))) for s in range(r + 1, e + 1)]
        expected[i] = np.mean([1 / c for c in concurrency])
    np.testing.assert_allclose(u, expected, rtol=1e-12)


def test_blocks_give_the_same_uniqueness_as_one_dense_count(monkeypatch):
    rng = np.random.default_rng(3)
    rows = rng.integers(0, 400, 3000)
    cols = rng.integers(0, 50, 3000)
    done = rows + rng.integers(1, 12, 3000)
    whole = fit_module._uniqueness(rows, cols, done)
    monkeypatch.setattr(fit_module, "UNIQUE_BLOCK", 500)   # blocks of one symbol
    np.testing.assert_array_equal(fit_module._uniqueness(rows, cols, done), whole)
    monkeypatch.setattr(fit_module, "UNIQUE_BLOCK", 5000)   # several symbols per block
    np.testing.assert_array_equal(fit_module._uniqueness(rows, cols, done), whole)


def test_unique_weights_never_read_a_label_completing_after_the_cutoff(monkeypatch):
    # Labels of the rows a first fit cannot use (complete after its cutoff) are removed or changed: that fit's weights
    # and forecasts stay the same, because only its own training cells count in the concurrency.
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=2, days=400, symbols=6)
    condition = _sparse(panel, share=0.5)
    label = labels(parse_target("FwdRet(5)"), panel.O, panel.C, panel.member, panel.dates, panel.symbols)
    settings = {"target": "FwdRet(5)", "retrain": 40, "window": 150, "min_history_bars": 150, "pool": "all",
                "weights": "unique"}
    first = int(fit_module.refit_cutoffs(panel.dates, 40, min_history_bars=150)[0])
    changed = np.array(label.y)
    later = slice(first - label.k + 1, None)
    rng = np.random.default_rng(3)
    changed[later] = np.where(rng.random(changed[later].shape) < 0.5, np.nan, rng.normal(0, 0.1, changed[later].shape))
    seen = _spy_weights(monkeypatch)
    runs = []
    for y in (label.y, changed):
        seen.clear()
        out = fit_module.walk_forward({"f": panel.feature}, Labels(y=y, k=label.k), panel.member, panel.dates,
                                      settings, model="ridge", seed=1, rows=condition)
        runs.append((out, seen[0]))
    np.testing.assert_allclose(runs[0][1], runs[1][1], rtol=1e-12)
    block = slice(first + 1, int(runs[0][0]["cutoffs"][1]) + 1)
    np.testing.assert_allclose(runs[0][0]["pred"][block], runs[1][0]["pred"][block], rtol=1e-12, equal_nan=True)


def test_the_search_fits_its_candidates_with_the_unique_weights(monkeypatch):
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=2, days=400, symbols=6)
    calls = []
    original = fit_module._weights

    def spy(rows, cutoff=0, recency=None, unique=None):
        calls.append(unique)
        return original(rows, cutoff, recency, unique)

    monkeypatch.setattr(fit_module, "_weights", spy)
    out = _walk(panel, rows=_sparse(panel), rows_text="random", budget="normal", weights="unique")
    assert out["search"]["candidates"] and len(calls) > 2 * len(out["cutoffs"])   # candidates, picks and baselines
    assert all(unique is not None and (unique > 0).all() and (unique <= 1 + 1e-12).all() for unique in calls)
    assert any((unique < 1).any() for unique in calls)


def test_weights_unique_changes_the_fit_store_keys_and_dates_does_not(monkeypatch, tmp_path):
    store = tmp_path / "store"
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(store))
    panel = lf.planted_edge(seed=2, days=300, symbols=6)
    _walk(panel)
    plain = set(store.iterdir())
    _walk(panel, weights="dates")
    assert set(store.iterdir()) == plain
    _walk(panel, weights="unique")
    assert set(store.iterdir()) > plain and len(set(store.iterdir()) - plain) == len(plain)


def test_the_report_names_unique_weights_and_their_mean(monkeypatch):
    from photontest.learn.report import learn_lines

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=3, days=300, symbols=8)
    row = _engine_run(panel, weights="unique")
    (item,) = row["learn"]["items"]
    assert item["weights"]["rule"] == "unique" and 0 < item["weights"]["mean_uniqueness"] < 1
    line = next(line for line in learn_lines(row["learn"]) if line.startswith("  weights:"))
    assert line == f"  weights: unique (mean uniqueness {item['weights']['mean_uniqueness']:.2f})"
    assert "weights = unique" in item["pinned"]
    json.dumps(row["learn"], allow_nan=False)
    plain = _engine_run(panel)["learn"]
    assert "weights" not in plain["items"][0] and not any(line.startswith("  weights:") for line in learn_lines(plain))


def _engine_run(panel, audit=False, **settings):
    learn = pt.Learn("FwdRet(5)", ["C / O - 1", "C / C[1] - 1"], alias="Pred", model="ridge", retrain=20,
                     window=120, rows="C > C[3]", **settings)
    strategy = pt.AdvancedStrategy(name="Q", side="long", entry_setup="Pred > 0", exit_rule="bars_held >= 2",
                                   setup_score="Pred", qty_type="percent", quantity=0.2, max_positions=3)
    options = {"allocator_mode": "realtest", "core": "python", "learn": [learn],
               **({"learn_audit": {}} if audit else {})}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pt.engine.run.run_backtest([strategy], panel.frame(), 100_000.0, options)
    return result[0] if isinstance(result, list) else result


def test_the_audit_cut_test_passes_with_unique_weights_and_fails_a_one_row_peek(monkeypatch):
    from photontest.learn.report import audit_lines

    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    panel = lf.planted_edge(seed=5, days=420, symbols=6)
    row = _engine_run(panel, audit=True, weights="unique")
    assert row["learn"]["items"][0]["audit"]["cut"]["status"] == "pass", audit_lines(row["learn"])
    original = fit_module.walk_forward

    def peeking(features, labels, *args, **kwargs):
        from dataclasses import replace

        y = np.asarray(labels.y, dtype=np.float64)
        ahead = np.full(y.shape, np.nan)
        step = int(labels.k) + 1
        ahead[:-step] = y[step:]
        return original(features, replace(labels, y=ahead), *args, **kwargs)

    monkeypatch.setattr(fit_module, "walk_forward", peeking)
    row = _engine_run(panel, audit=True, weights="unique")
    assert row["learn"]["items"][0]["audit"]["cut"]["status"] == "fail", audit_lines(row["learn"])


def test_rts_weights_unique_imports_and_gives_the_same_forecasts_on_both_cores(rts_folder, monkeypatch):
    from photontest.realtest_execution import run_rts
    from photontest.rts_import import import_rts

    text = SCRIPT.replace("retrain = 20, window = 150)", "retrain = 20, window = 150, weights = unique)")
    path = _write(rts_folder, text)
    config, notes = import_rts(path, read_bars=False)
    assert not [note for note in notes if note.level == "error"], notes
    assert config["engine_options"]["learn"][0]["weights"] == "unique"
    pytest.importorskip("photon_rust_core")
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", "off")
    seen = []
    original = prepass.run_learn

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append(np.array(out[0]["Win"]))
        return out

    monkeypatch.setattr(prepass, "run_learn", spy)
    python = run_rts(path, engine_options={"core": "python"})
    rust = run_rts(path, engine_options={"core": "rust_only"})
    assert rust.core_path == "rust", rust.core_fallback
    np.testing.assert_allclose(seen[0], seen[1], rtol=1e-12, equal_nan=True)
    assert "weights = unique" in python.results[0]["learn"]["items"][0]["pinned"]
    trades = [[(t["symbol"], t["entry_date"], t["exit_date"]) for t in result.results[0]["trades"]]
              for result in (python, rust)]
    assert len(trades[0]) > 10 and trades[0] == trades[1]
