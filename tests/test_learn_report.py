"""The Learn report block (``photontest/learn/report.py``): scored rows, per-date rank correlation, the Newey-West
error, baselines, yes/no calibration, FwdVol error, notes, strict JSON, the printed lines and the table.

Inputs are built by hand in the ``fit.walk_forward`` dict shape, so every number is known in advance. One smoke test
runs the real walk-forward on a planted-edge panel.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from photontest import result_contract
from photontest.learn.fit import ROW_CAP, walk_forward
from photontest.learn.report import FILTER_SE_EXTRA_DATES, learn_block, learn_lines, learn_table
from photontest.learn.spec import Learn, pinned_line, resolve_settings
from photontest.learn.targets import Labels, labels, parse_target
from tests import learn_fixtures as lf

nan = np.nan
UP = [1.0, 2.0, 3.0, 4.0, 5.0]
TIED = 9.5 / math.sqrt(95.0)   # Spearman of 1..5 against labels whose two lowest values tie


def _settings(target: str, model: str = "ridge", **extra) -> dict:
    spec = Learn(target, ["C / O - 1"], alias=extra.pop("alias", "Pred"), model=model, **extra)
    return resolve_settings(spec, intraday=False, trading_days_per_year=252, bars_per_session=1)


def _fit(pred, *, baseline_feature=None, baseline_ridge=None, cutoffs=(1,), rows_per_fit=None,
         capped=False) -> dict:
    """A walk_forward result (fit.py docstring shape) around a hand-made forecast matrix."""
    pred = np.asarray(pred, dtype=np.float64)
    cutoffs = np.asarray(cutoffs, dtype=np.int64)
    forecast_rows = np.flatnonzero(np.isfinite(pred).any(axis=1))
    return {
        "pred": pred,
        "baseline_feature": np.full(pred.shape, nan) if baseline_feature is None else np.asarray(baseline_feature,
                                                                                                    dtype=float),
        "baseline_ridge": None if baseline_ridge is None else np.asarray(baseline_ridge, dtype=float),
        "cutoffs": cutoffs,
        "fit_of": np.searchsorted(cutoffs, np.arange(pred.shape[0]), side="left") - 1,
        "first_forecast_row": int(forecast_rows[0]) if forecast_rows.size else None,
        "rows_per_fit": [10] * cutoffs.size if rows_per_fit is None else list(rows_per_fit),
        "row_cap_applied": capped,
    }


def _item(target: str, pred, y, dates, *, model: str = "ridge", options=None, counts=None, **fit_kw) -> dict:
    y = np.asarray(y, dtype=np.float64)
    return {
        "settings": _settings(target, model),
        "fit": _fit(pred, **fit_kw),
        "labels": Labels(y=y, k=parse_target(target).k, counts=dict(counts or {})),
        "dates": pd.DatetimeIndex(pd.to_datetime(dates)),
        "options": dict(options or {}),
    }


def _one(item: dict) -> dict:
    block = learn_block([item])
    json.dumps(block, allow_nan=False)   # strict JSON, plain Python types only
    (out,) = block["items"]
    return out


def _nw_se(values: list[float], lag: int) -> float:
    """Newey-West standard error of the mean written out: Bartlett weights, 1/T autocovariances."""
    t = len(values)
    e = [v - sum(values) / t for v in values]
    total = sum(x * x for x in e)
    for j in range(1, min(lag, t - 1) + 1):
        total += 2.0 * (1.0 - j / (min(lag, t - 1) + 1)) * sum(e[i] * e[i - j] for i in range(j, t))
    return math.sqrt(total / t / t)


# --- fixture A: three scored dates across a year end ---------------------------------------------------------------
# FwdRet(1, Close): k = 1. Row 2 ranks perfectly (+1), row 3 backwards (-1), row 4 has a tie in its labels; row 5 has
# a forecast but its label is pending. The test window starts on row 2, the first forecast.

A_DATES = ["2020-12-29", "2020-12-30", "2020-12-31", "2021-01-04", "2021-01-05", "2021-01-06"]
A_OPTIONS = {"analysis_start": "2020-12-31", "analysis_end": "2021-01-06"}


def _a_arrays():
    pred = np.full((6, 5), nan)
    pred[2:6] = UP
    y = np.full((6, 5), nan)
    y[0] = y[1] = UP
    y[2] = [0.01, 0.02, 0.03, 0.04, 0.05]
    y[3] = [0.05, 0.04, 0.03, 0.02, 0.01]
    y[4] = [0.01, 0.01, 0.03, 0.04, 0.05]
    return pred, y


def _a_item(**kw) -> dict:
    pred, y = _a_arrays()
    return _item("FwdRet(1, Close)", pred, y, A_DATES, options=A_OPTIONS, baseline_feature=-pred, **kw)


def test_the_schema_version_is_in_the_result_contract():
    assert result_contract.LEARN_RESULT_SCHEMA_VERSION == "photontest.learn-result.v1"
    assert "LEARN_RESULT_SCHEMA_VERSION" in result_contract.__all__
    block = learn_block([])
    assert block == {"schema_version": "photontest.learn-result.v1", "items": []}
    assert learn_lines(block) == []
    assert list(learn_table(block).columns) == ["learn", "period", "metric", "dates", "value", "se", "baselines",
                                                "pinned"]


def test_spearman_and_newey_west_se_by_hand():
    out = _one(_a_item())
    skill = out["skill"]
    values = [1.0, -1.0, TIED]
    assert skill["metric"] == "rank_corr"
    assert skill["dates"] == 3
    assert skill["value"] == pytest.approx(sum(values) / 3)
    # lag k = 1 on three dates: e = values - mean, se = sqrt(e.e + (e1 e0 + e2 e1)) / 3
    e = [v - sum(values) / 3 for v in values]
    assert skill["se"] == pytest.approx(math.sqrt(sum(x * x for x in e) + e[1] * e[0] + e[2] * e[1]) / 3)
    assert skill["se"] == pytest.approx(_nw_se(values, 1))
    # by year: 2020 holds one date (no se), 2021 two dates with lag 1: se = |e| / 2
    y2020, y2021 = skill["by_year"]
    assert y2020 == {"year": 2020, "dates": 1, "value": pytest.approx(1.0), "se": None}
    assert y2021["year"] == 2021 and y2021["dates"] == 2
    assert y2021["value"] == pytest.approx((TIED - 1.0) / 2)
    assert y2021["se"] == pytest.approx((TIED + 1.0) / 2 / 2)


def test_newey_west_keeps_the_bar_spacing_across_a_date_without_a_score():
    # FwdRet(1, Close): k = 1, so rows 0 to 2 are scored. Per-date scores [1, missing, -1]: row 1 has 4 labels.
    # The two scores are two bars apart, so the lag 1 term pairs each with the missing date (deviation 0):
    # se = sqrt(1 + 1) / 2, not sqrt(1 + 1 - 1) / 2 as if they were adjacent.
    dates = pd.bdate_range("2021-03-01", periods=4)
    pred = np.tile(UP, (4, 1))
    y = np.full((4, 5), nan)
    y[0] = [0.01, 0.02, 0.03, 0.04, 0.05]
    y[1] = [0.01, 0.02, 0.03, 0.04, nan]
    y[2] = [0.05, 0.04, 0.03, 0.02, 0.01]
    skill = _one(_item("FwdRet(1, Close)", pred, y, dates))["skill"]
    assert (skill["dates"], skill["value"]) == (2, pytest.approx(0.0))
    assert skill["se"] == pytest.approx(math.sqrt(2.0) / 2)
    assert skill["by_year"][0]["se"] == pytest.approx(math.sqrt(2.0) / 2)


def test_the_baselines_are_scored_like_the_model():
    out = _one(_a_item())
    (feature,) = out["baselines"]
    assert feature["name"] == "best single feature"
    assert feature["dates"] == 3
    assert feature["value"] == pytest.approx(-(1.0 - 1.0 + TIED) / 3)
    assert feature["se"] == pytest.approx(_nw_se([-1.0, 1.0, -TIED], 1))
    # the feature has a forecast wherever the model does, so the model's score on the same rows is its skill
    assert feature["model_same_rows"] == {"dates": 3, "value": pytest.approx(out["skill"]["value"]),
                                          "se": pytest.approx(out["skill"]["se"])}


def test_each_baseline_is_compared_with_the_model_on_the_rows_where_both_have_a_forecast():
    # trees forecasts all 6 symbols; its ridge baseline has no forecast for symbol 0, where trees is wrong.
    # FwdRet(1, Close): k = 1, rows 0 and 1 are scored.
    dates = pd.bdate_range("2021-03-01", periods=3)
    pred = np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (3, 1))
    y = np.full((3, 6), nan)
    y[:2] = [0.07, 0.02, 0.03, 0.04, 0.05, 0.06]
    ridge = np.tile([nan, 5.0, 4.0, 3.0, 2.0, 1.0], (3, 1))
    out = _one(_item("FwdRet(1, Close)", pred, y, dates, model="trees", baseline_feature=pred, baseline_ridge=ridge))
    assert out["skill"]["value"] == pytest.approx(1 / 7)    # 1 - 6 * 30 / (6 * 35): symbol 0 ranks last, not first
    feature, linear = out["baselines"]
    assert (feature["name"], feature["value"]) == ("best single feature", pytest.approx(1 / 7))
    assert feature["model_same_rows"]["value"] == pytest.approx(1 / 7)
    assert (linear["name"], linear["dates"], linear["value"]) == ("ridge", 2, pytest.approx(-1.0))
    assert linear["model_same_rows"] == {"dates": 2, "value": pytest.approx(1.0), "se": 0.0}
    (line,) = [line for line in learn_lines(learn_block([_item("FwdRet(1, Close)", pred, y, dates, model="trees",
                                                               baseline_feature=pred, baseline_ridge=ridge)]))
               if line.startswith("  skill:")]
    assert line.endswith("; baselines: best single feature 0.1429 (model 0.1429 on the same rows); "
                         "ridge -1 (model 1 on the same rows)")


def test_ridge_or_logistic_is_a_baseline_only_when_given():
    pred, y = _a_arrays()
    trees = _one(_item("FwdRet(1, Close)", pred, y, A_DATES, model="trees", options=A_OPTIONS,
                       baseline_feature=pred, baseline_ridge=-pred))
    assert [(b["name"], b["value"]) for b in trees["baselines"]] == [
        ("best single feature", pytest.approx(TIED / 3)), ("ridge", pytest.approx(-TIED / 3))]
    yes_no = _one(_item("FwdRet(1, Close) > 0", pred, (y > 0.02).astype(float), A_DATES, model="trees",
                        options=A_OPTIONS, baseline_feature=pred, baseline_ridge=pred))
    assert [b["name"] for b in yes_no["baselines"]] == ["best single feature", "logistic"]
    assert [b["name"] for b in _one(_a_item())["baselines"]] == ["best single feature"]


def test_a_date_needs_five_cells_with_a_forecast_and_a_label():
    pred, y = _a_arrays()
    pred[3, 0] = nan          # row 3 keeps 4 forecast cells
    y[4, 1] = nan             # row 4 keeps 4 labels
    out = _one(_item("FwdRet(1, Close)", pred, y, A_DATES, options=A_OPTIONS))
    assert out["skill"]["dates"] == 1
    assert out["skill"]["value"] == pytest.approx(1.0)
    assert out["skill"]["se"] is None
    assert [year["dates"] for year in out["skill"]["by_year"]] == [1, 0]
    assert out["skill"]["by_year"][1] == {"year": 2021, "dates": 0, "value": None, "se": None}


def test_forecasts_outside_the_test_window_and_labels_completing_after_it_are_not_scored():
    # FwdRet(1): k = 2. The window is rows 3 to 7, so rows 3 to 5 complete by its last bar. Every other labelled row
    # ranks backwards: training history before the window, and rows 6 and 7 that complete after it.
    dates = pd.bdate_range("2021-03-01", periods=10)
    pred = np.tile(UP, (10, 1))
    y = np.tile([0.05, 0.04, 0.03, 0.02, 0.01], (10, 1))
    y[3:6] = [0.01, 0.02, 0.03, 0.04, 0.05]
    y[8:] = nan               # pending in a panel that ends on row 9
    options = {"analysis_start": dates[3], "analysis_end": dates[7]}
    out = _one(_item("FwdRet(1)", pred, y, dates, options=options, cutoffs=(1,), baseline_feature=pred))
    assert out["skill"]["dates"] == 3
    assert out["skill"]["value"] == pytest.approx(1.0)
    assert out["skill"]["by_year"] == [{"year": 2021, "dates": 3, "value": pytest.approx(1.0), "se": 0.0}]
    assert out["baselines"][0]["value"] == pytest.approx(1.0)
    # end_date bounds the window the same way when analysis_end is absent
    out = _one(_item("FwdRet(1)", pred, y, dates, options={"start_date": dates[3], "end_date": dates[7]}))
    assert (out["skill"]["dates"], out["skill"]["value"]) == (3, pytest.approx(1.0))


def test_a_horizon_longer_than_the_window_scores_nothing_and_says_so():
    dates = pd.bdate_range("2021-03-01", periods=8)
    pred = np.tile(UP, (8, 1))
    y = np.tile(UP, (8, 1))
    out = _one(_item("FwdRet(5)", pred, y, dates, options={"analysis_start": dates[3], "analysis_end": dates[7]},
                     cutoffs=(0,)))
    assert out["skill"] == {"metric": "rank_corr", "dates": 0, "value": None, "se": None,
                            "by_year": [{"year": 2021, "dates": 0, "value": None, "se": None}]}
    assert any("no forecast in the test window has a complete label" in note for note in out["warnings"])


# --- yes/no calibration ----------------------------------------------------------------------------------------------


def test_calibration_bins_by_hand():
    dates = pd.bdate_range("2022-01-03", periods=4)
    pred = np.full((4, 5), nan)
    pred[1] = [0.35, 0.32, 0.38, 0.5, 0.99]
    pred[2] = [0.05, 0.05, 0.15, 0.95, 1.0]
    pred[3] = [0.6, 0.6, 0.6, 0.6, 0.6]      # pending: not scored
    y = np.full((4, 5), nan)
    y[1] = [0, 1, 1, 0, 1]
    y[2] = [0, 1, 0, 1, 1]
    out = _one(_item("FwdRet(1, Close) > 0", pred, y, dates, model="logistic"))
    bins = out["calibration"]
    assert [(b["low"], b["high"]) for b in bins] == [(i / 10, (i + 1) / 10) for i in range(10)]
    filled = {round(b["low"] * 10): (b["predicted"], b["actual"], b["rows"]) for b in bins if b["rows"]}
    assert filled == {
        0: (pytest.approx(0.05), pytest.approx(0.5), 2),
        1: (pytest.approx(0.15), pytest.approx(0.0), 1),
        3: (pytest.approx((0.35 + 0.32 + 0.38) / 3), pytest.approx(2 / 3), 3),
        5: (pytest.approx(0.5), pytest.approx(0.0), 1),
        9: (pytest.approx((0.99 + 0.95 + 1.0) / 3), pytest.approx(1.0), 3),
    }
    assert all(b["predicted"] is None and b["actual"] is None for b in bins if not b["rows"])
    assert out["output"] == "probability" and out["error"] is None
    assert out["skill"]["metric"] == "rank_corr" and out["skill"]["dates"] == 2


def test_strict_json_with_an_empty_year_an_empty_bin_and_a_single_date():
    dates = ["2019-12-30", "2019-12-31", "2020-06-01", "2021-01-04", "2021-01-05"]
    pred = np.full((5, 5), nan)
    pred[3] = [0.1, 0.2, 0.3, 0.4, 0.45]
    y = np.full((5, 5), nan)
    y[:4] = [0, 0, 1, 1, 1]
    block = learn_block([_item("FwdRet(1, Close) > 0", pred, y, dates, model="logistic")])
    text = json.dumps(block, allow_nan=False)
    out = json.loads(text)["items"][0]
    assert out["skill"]["dates"] == 1 and out["skill"]["se"] is None
    assert [(year["year"], year["dates"], year["value"]) for year in out["skill"]["by_year"]] == [
        (2019, 0, None), (2020, 0, None), (2021, 1, pytest.approx(math.sqrt(0.75)))]
    assert out["calibration"][9] == {"low": 0.9, "high": 1.0, "predicted": None, "actual": None, "rows": 0}
    assert out["baselines"][0] == {"name": "best single feature", "dates": 0, "value": None, "se": None,
                                   "model_same_rows": {"dates": 0, "value": None, "se": None}}


# --- FwdVol ----------------------------------------------------------------------------------------------------------


def test_fwdvol_scores_qlike_and_rmse_by_hand():
    # FwdVol(2): k = 2; rows 1 and 2 are scored. Row 1 is perfect except a zero label against a floored forecast
    # (both floor at 1e-4, so no loss), row 2 has ratios r = 1, 4, 1, 0.25, 1.
    dates = pd.bdate_range("2023-01-02", periods=5)
    pred = np.full((5, 5), nan)
    pred[1] = [0.02, 0.02, 0.02, 0.02, 1e-4]
    pred[2] = [0.01] * 5
    y = np.full((5, 5), nan)
    y[0] = 0.02
    y[1] = [0.02, 0.02, 0.02, 0.02, 0.0]
    y[2] = [0.01, 0.02, 0.01, 0.005, 0.01]
    trailing = np.full((5, 5), 0.01)
    out = _one(_item("FwdVol(2)", pred, y, dates, baseline_feature=trailing))
    row2 = ((4 - math.log(4) - 1) + (0.25 - math.log(0.25) - 1)) / 5
    assert out["skill"]["metric"] == "qlike"
    assert out["skill"]["dates"] == 2
    assert out["skill"]["value"] == pytest.approx(row2 / 2)
    mse = [(1e-4) ** 2 / 5, (0.01 ** 2 + 0.005 ** 2) / 5]
    assert out["error"] == {"rmse": pytest.approx(math.sqrt(sum(mse) / 2)), "qlike": pytest.approx(row2 / 2)}
    assert out["calibration"] is None and out["output"] == "volatility"
    assert out["baselines"][0]["name"] == "trailing volatility"
    assert out["baselines"][0]["dates"] == 2


# --- the item fields -------------------------------------------------------------------------------------------------


def test_item_fields_pinned_line_learner_fits_dates_and_rows():
    dates = pd.bdate_range("2021-06-01", periods=12)
    pred = np.full((12, 5), nan)
    pred[5:] = UP
    y = np.tile(UP, (12, 1))
    y[6:] = nan
    item = _item("FwdRet(5)", pred, y, dates, cutoffs=(2, 4, 8), rows_per_fit=(0, 40, 60), capped=True,
                 counts={"pending": 30, "delisting_valued": 2, "labels": 30})
    out = _one(item)
    assert out["name"] == "Pred"
    assert out["pinned"] == pinned_line(item["settings"])
    assert out["pinned"].startswith("Learn(target = FwdRet(5), features = [C / O - 1], model = ridge")
    assert out["target"] == "FwdRet(5)" and out["output"] == "return"
    assert out["label_text"] == "O[t+6] / O[t+1] - 1, known at the open of bar t+6"
    assert out["learner"].startswith("ridge (numpy ")
    assert out["fits"] == 2                       # the first cutoff had no training rows
    assert out["first_forecast"] == "2021-06-08"
    assert out["last_cutoff"] == "2021-06-11"
    assert out["rows"] == {"row_cap": True, "pending": 30, "delisting_valued": 2}
    assert list(out) == ["name", "pinned", "target", "output", "label_text", "learner", "fits", "first_forecast",
                         "last_cutoff", "rows", "skill", "baselines", "calibration", "error", "warnings"]


@pytest.mark.parametrize("target, output, text", [
    ("FwdRet(5, Close)", "return", "C[t+5] / C[t] - 1, known at the close of bar t+5"),
    ("#PercentRank FwdRet(4)", "rank",
     "#PercentRank of O[t+5] / O[t+1] - 1 among members with a label (0 to 100), known at the open of bar t+5"),
    ("FwdVol(3)", "volatility", "standard deviation (ddof 1) of the 3 log returns log(C[t+1] / C[t]) to "
                                "log(C[t+3] / C[t+2]), known at the close of bar t+3"),
    ("FwdRet(5) > 0", "probability", "1 when FwdRet(5) > 0, else 0 (FwdRet(5) = O[t+6] / O[t+1] - 1), known at "
                                     "the open of bar t+6"),
    ("FwdRet(5) > 0 and FwdRet(6, Close) < 0.1", "probability",
     "1 when FwdRet(5) > 0 and FwdRet(6, Close) < 0.1, else 0 (FwdRet(5) = O[t+6] / O[t+1] - 1; FwdRet(6, Close) = "
     "C[t+6] / C[t] - 1), known at the close of bar t+6"),
])
def test_the_label_text_names_the_target_clock(target, output, text):
    model = "logistic" if parse_target(target).binary else "ridge"
    dates = pd.bdate_range("2021-06-01", periods=8)
    out = _one(_item(target, np.full((8, 5), nan), np.full((8, 5), nan), dates, model=model))
    assert (out["output"], out["label_text"]) == (output, text)


def test_intraday_dates_print_the_time():
    dates = pd.date_range("2021-01-04 09:30", periods=6, freq="30min")
    pred = np.full((6, 5), nan)
    pred[3:] = UP
    out = _one(_item("FwdRet(1, Close)", pred, np.tile(UP, (6, 1)), dates, cutoffs=(2,)))
    assert (out["first_forecast"], out["last_cutoff"]) == ("2021-01-04 11:00", "2021-01-04 10:30")


# --- notes -----------------------------------------------------------------------------------------------------------


def test_a_clean_item_has_no_notes_and_there_is_no_caller_notes_input():
    assert _one(_a_item())["warnings"] == []
    assert _one({**_a_item(), "warnings": ["causal_check is off"]})["warnings"] == []


def test_notes_for_the_row_cap_pending_labels_a_late_first_forecast_and_a_long_horizon():
    dates = pd.bdate_range("2021-06-01", periods=20)
    pred = np.full((20, 5), nan)
    pred[9:] = UP
    y = np.tile(UP, (20, 1))
    y[14:] = nan
    out = _one(_item("FwdRet(5)", pred, y, dates, options={"analysis_start": dates[4]}, cutoffs=(8, 12, 16),
                     capped=True, counts={"pending": 30}))
    notes = out["warnings"]
    assert notes == [
        f"a fit had more than {ROW_CAP:,} training rows; it kept the same share of every date, drawn with seed 1",
        "the first forecast is on 2021-06-14, after the test start 2021-06-07; earlier test dates have no forecast",
        "30 rows in the last 6 bars complete after the test end and are not scored",
        "the label completes 6 bars after the forecast, more than the 4 bars between refits, so a refit has no "
        "complete label from the dates since the refit before it",
    ]
    none = _one(_item("FwdRet(1, Close)", np.full((6, 5), nan), np.tile(UP, (6, 1)), A_DATES, cutoffs=(1,),
                      rows_per_fit=(0,)))
    assert none["warnings"][0] == "no forecast: no refit had training rows before the test end"
    assert none["fits"] == 0 and none["first_forecast"] is None and none["last_cutoff"] is None


def test_no_refit_because_the_data_is_shorter_than_the_first_refit_needs_says_so_with_the_numbers():
    panel = lf.planted_edge(days=100, symbols=10)
    settings = resolve_settings(Learn("FwdRet(5)", ["C / O - 1"], alias="Pred", model="ridge", window=250),
                                intraday=False, trading_days_per_year=252, bars_per_session=1)
    assert settings["min_history_bars"] == 250
    lab = labels(parse_target("FwdRet(5)"), panel.O, panel.C, panel.member, panel.dates, panel.symbols, panel.meta)
    fit = walk_forward({"__learn_feature__0_0": panel.feature}, lab, panel.member, panel.dates, settings,
                       model="ridge", seed=1)
    assert fit["cutoffs"].size == 0
    out = _one({"settings": settings, "fit": fit, "labels": lab, "dates": panel.dates, "options": {}})
    assert out["warnings"][0] == ("no forecast: the first refit needs 250 bars of history, and the data has 100 bars "
                                  "up to the test end; load earlier bars or set a smaller window")
    assert out["fits"] == 0 and out["first_forecast"] is None


# --- lines and table -------------------------------------------------------------------------------------------------


def _vol_item() -> dict:
    dates = pd.bdate_range("2021-12-29", periods=6)
    pred = np.full((6, 5), 0.01)
    y = np.full((6, 5), 0.01)
    y[4:] = nan
    return _item("FwdVol(2)", pred, y, dates, baseline_feature=pred)


def test_learn_lines_print_settings_skill_baselines_years_calibration_error_and_notes():
    lines = learn_lines(learn_block([_a_item()]))
    assert lines[0] == "Learn Pred: " + pinned_line(_settings("FwdRet(1, Close)"))
    assert lines[1] == "  label (return): C[t+1] / C[t] - 1, known at the close of bar t+1"
    assert lines[2].startswith("  learner ridge (numpy ") and lines[2].endswith(
        "; fits 1, first forecast 2020-12-31, last cutoff 2020-12-30")
    assert lines[3] == (f"  skill: rank correlation {TIED / 3:.4g} (se {_nw_se([1, -1, TIED], 1):.4g}) over 3 dates; "
                        f"baselines: best single feature {-TIED / 3:.4g} (model {TIED / 3:.4g} on the same rows)")
    assert lines[4] == f"  by year: 2020 1 (1 dates), 2021 {(TIED - 1) / 2:.4g} (2 dates)"
    assert lines[5] == "  rows: 0 pending, 0 valued at a delisting"
    assert len(lines) == 6
    dates = pd.bdate_range("2022-01-03", periods=3)
    pred = np.full((3, 5), nan)
    pred[1] = [0.05, 0.05, 0.15, 0.95, 1.0]
    yes_no = learn_lines(learn_block([_item("FwdRet(1, Close) > 0", pred, [[nan] * 5, [0, 1, 0, 1, 1], [nan] * 5],
                                            dates, model="logistic")]))
    assert ("  calibration (forecast range: mean forecast, share yes, rows): 0.0-0.1: 0.05, 0.5, 2; "
            "0.1-0.2: 0.15, 0, 1; 0.9-1.0: 0.975, 1, 2") in yes_no
    vol = learn_lines(learn_block([_vol_item()]))
    assert any(line.startswith("  skill: QLIKE (lower is better) 0 ") for line in vol)
    assert "  error: rmse 0, qlike 0" in vol
    capped = learn_lines(learn_block([_a_item(capped=True)]))
    assert capped[-2:] == ["  rows: 0 pending, 0 valued at a delisting, row cap applied",
                           f"  note: a fit had more than {ROW_CAP:,} training rows; it kept the same share of every "
                           "date, drawn with seed 1"]


def test_learn_table_has_one_all_row_per_item_plus_one_row_per_year():
    block = learn_block([_a_item(), {**_vol_item(), "settings": _settings("FwdVol(2)", alias="Risk")}])
    table = learn_table(block)
    assert list(table.columns) == ["learn", "period", "metric", "dates", "value", "se", "baselines", "pinned"]
    assert list(zip(table["learn"], table["period"])) == [
        ("Pred", "all"), ("Pred", "2020"), ("Pred", "2021"), ("Risk", "all"), ("Risk", "2021"), ("Risk", "2022")]
    assert list(table["metric"]) == ["rank_corr"] * 3 + ["qlike"] * 3
    assert list(table["dates"]) == [3, 1, 2, 4, 3, 1]
    all_rows = table["period"] == "all"
    assert list(table.loc[all_rows, "baselines"]) == [
        f"best single feature {-TIED / 3:.4g} (model {TIED / 3:.4g} on the same rows)",
        "trailing volatility 0 (model 0 on the same rows)"]
    assert list(table.loc[all_rows, "pinned"]) == [item["pinned"] for item in block["items"]]
    assert table.loc[~all_rows, ["baselines", "pinned"]].isna().all().all()
    assert table.loc[1, "value"] == pytest.approx(1.0) and math.isnan(table.loc[1, "se"])


# --- one real walk-forward -------------------------------------------------------------------------------------------


def test_a_real_walk_forward_on_a_planted_edge_reports_positive_skill():
    panel = lf.planted_edge(days=400, symbols=10)
    settings = resolve_settings(Learn("FwdRet(5)", ["C / O - 1"], alias="Pred", model="ridge", window=250),
                                intraday=False, trading_days_per_year=252, bars_per_session=1)
    settings["min_history_bars"] = 120
    lab = labels(parse_target("FwdRet(5)"), panel.O, panel.C, panel.member, panel.dates, panel.symbols, panel.meta)
    fit = walk_forward({"__learn_feature__0_0": panel.feature}, lab, panel.member, panel.dates, settings,
                       model="ridge", seed=1)
    block = learn_block([{"settings": settings, "fit": fit, "labels": lab, "dates": panel.dates,
                          "options": {"analysis_start": panel.dates[150]}}])
    json.dumps(block, allow_nan=False)
    (out,) = block["items"]
    assert out["skill"]["value"] > 2 * out["skill"]["se"] > 0
    assert out["skill"]["dates"] == 400 - 150 - 6
    assert out["rows"]["pending"] == lab.counts["pending"] > 0
    assert sum(year["dates"] for year in out["skill"]["by_year"]) == out["skill"]["dates"]


# --- review fixes: Newey-West lag in bars, the placebo's lag, a placebo with zero error ------------------------------


def test_newey_west_bounds_the_lag_by_bar_positions_not_by_the_count_of_scores():
    from photontest.learn.report import _newey_west

    scores = np.array([1.0, nan, -1.0])
    # e = [1, 0, -1] over 3 bars, 2 scores: lag 2 pairs the two scores (weight 1/3), lag 1 pairs each with the gap.
    assert _newey_west(scores, 2) == pytest.approx(math.sqrt(2.0 - 2.0 / 3.0) / 2)
    assert _newey_west(scores, 2) == pytest.approx(0.57735, abs=1e-5)
    assert _newey_west(scores, 1) == pytest.approx(math.sqrt(2.0) / 2)


def test_an_explicit_nw_lag_in_the_item_sets_the_newey_west_lag():
    # FwdRet(1, Close) labels shifted 2 bars, as the placebo builds them: k = 3 picks the scored rows, the lag is 1.
    dates = pd.bdate_range("2021-03-01", periods=7)
    pred = np.tile(UP, (7, 1))
    y = np.full((7, 5), nan)
    y[0] = y[1] = [0.01, 0.02, 0.03, 0.04, 0.05]
    y[2] = y[3] = [0.05, 0.04, 0.03, 0.02, 0.01]
    item = _item("FwdRet(1, Close)", pred, y, dates)
    item["labels"] = Labels(y=y, k=3, counts={})
    values = [1.0, 1.0, -1.0, -1.0]
    assert _nw_se(values, 1) != pytest.approx(_nw_se(values, 3))
    default = _one(item)["skill"]
    assert default["dates"] == 4 and default["se"] == pytest.approx(_nw_se(values, 3))
    lagged = _one({**item, "nw_lag": 1})["skill"]
    assert lagged["dates"] == 4 and lagged["value"] == default["value"]
    assert lagged["se"] == pytest.approx(_nw_se(values, 1))


def test_a_no_edge_placebo_with_the_label_lag_is_not_inflated():
    # Review repro r3b, seed 29: lag k + shift (258) shrinks the error and gives |z| > 4; the label's own lag k (6)
    # gives |z| < 3.
    from photontest.learn.fit import shift_labels
    from photontest.learn.report import placebo_skill

    shift = 252
    panel = lf.no_edge(seed=29, days=1300, symbols=20)
    settings = resolve_settings(Learn("FwdRet(5)", ["F"], alias="Pred", model="ridge", retrain=20, window=250),
                                intraday=False, trading_days_per_year=252, bars_per_session=1)
    lab = labels(parse_target("FwdRet(5)"), panel.O, panel.C, panel.member, panel.dates, panel.symbols, panel.meta)
    placebo = walk_forward({"__learn_feature__0_0": panel.feature}, lab, panel.member, panel.dates,
                           {**settings, "label_shift": shift, "window": int(settings["window"]) + shift,
                            "min_history_bars": int(settings.get("min_history_bars") or 0) + shift},
                           model="ridge", seed=settings["seed"])
    item = {"settings": settings, "fit": placebo, "labels": shift_labels(lab, shift), "dates": panel.dates,
            "options": {}}
    wide = placebo_skill(item)
    own = placebo_skill({**item, "nw_lag": lab.k})
    assert own["value"] == wide["value"] and own["dates"] == wide["dates"] > 100
    assert abs(wide["value"] / wide["se"]) > 3
    assert abs(own["value"] / own["se"]) < 3


def test_a_placebo_with_a_score_and_zero_error_still_warns():
    from photontest.learn.report import audit_lines, placebo_entry

    skill = {"metric": "rank_corr", "value": 0.05, "se": 0.0, "dates": 300}
    entry = placebo_entry(skill, 252, "fwdret_open")
    assert entry["flag"] == "warning" and entry["errors"] is None
    assert placebo_entry({**skill, "value": 0.0}, 252, "fwdret_open")["flag"] is None
    assert placebo_entry({**skill, "metric": "qlike"}, 252, "fwdvol")["flag"] == "note"
    block = {"items": [{"name": "Pred", "skill": skill,
                        "audit": {"placebo": entry, "cut": {"status": "pass", "dates": ["2018-01-02"],
                                                            "first_change": None, "reason": None}}}]}
    text = "\n".join(audit_lines(block))
    assert "error 0" in text
    assert "warning: the placebo is 0.05 with an error of 0" in text


# --- the take or skip table (``filter``, META_PLAN M2) ----------------------------------------------------------------
# Barrier(0.05, 0.03, 1): k = 1, five dates, three symbols, rows 0 to 3 scored. ``rows`` holds everywhere but date 3,
# symbol 2 (no forecast there, though the member has a label). Date 1 symbol 1 has no forecast, date 2 symbol 1 no
# label, date 4 is pending.

F_PRED = [[0.7, 0.4, 0.5], [0.6, nan, 0.3], [0.8, 0.2, 0.55], [0.9, 0.1, nan], [0.5, 0.5, 0.5]]
F_Y = [[1, 0, 1], [0, 1, 0], [1, nan, 0], [1, 0, 0], [nan, nan, nan]]
F_OUT = [[0.05, -0.03, 0.05], [-0.03, 0.05, -0.03], [0.05, nan, -0.03], [0.04, -0.01, -0.02], [nan, nan, nan]]
F_ROWS = [[True] * 3, [True] * 3, [True] * 3, [True, True, False], [True] * 3]
# The nine scored cells, date by date: (forecast, label, outcome).
F_CELLS = [[(0.7, 1, 0.05), (0.4, 0, -0.03), (0.5, 1, 0.05)], [(0.6, 0, -0.03), (0.3, 0, -0.03)],
           [(0.8, 1, 0.05), (0.55, 0, -0.03)], [(0.9, 1, 0.04), (0.1, 0, -0.01)], []]


def _filter_item(target="Barrier(0.05, 0.03, 1)", pred=F_PRED, y=F_Y, outcome=F_OUT, rows=F_ROWS, model="logistic",
                 **settings_extra) -> dict:
    y = np.asarray(y, dtype=np.float64)
    spec_rows = {"rows": "R"} if rows is not None else {}
    return {
        "settings": _settings(target, model, **spec_rows, **settings_extra),
        "fit": _fit(pred, cutoffs=(0,)),
        "labels": Labels(y=y, k=parse_target(target).k, counts={},
                         outcome=None if outcome is None else np.asarray(outcome, dtype=np.float64)),
        "dates": pd.bdate_range("2021-03-01", periods=y.shape[0]),
        "options": {},
        "member": np.ones(y.shape, dtype=bool),
        "rows": None if rows is None else np.asarray(rows, dtype=bool),
    }


def _mean_se(dates: list[list[float]], lag: int) -> tuple[float, float]:
    """Mean of every cell and its se written out: per-date sums of (outcome - mean), Bartlett lag, over the cells."""
    cells = [v for date in dates for v in date]
    n, mean = len(cells), sum(cells) / len(cells)
    s = [sum(v - mean for v in date) for date in dates]
    total = sum(x * x for x in s) + sum(2 * (1 - j / (lag + 1)) * s[i] * s[i - j]
                                        for j in range(1, lag + 1) for i in range(j, len(s)))
    return mean, math.sqrt(total) / n


def test_the_take_or_skip_table_by_hand():
    out = _one(_filter_item())
    table = out["filter"]
    assert list(table)[0] == "coverage"
    assert table["coverage"] == {"signals": 14, "forecasts": 13, "labels": 10, "scored": 9, "rows": True}
    assert (table["threshold"], table["rule"]) == (0.5, "forecast > 0.5")

    def check(group, keep):
        dates = [[o for p, _, o in date if keep(p)] for date in F_CELLS]
        labels_ = [y for date in F_CELLS for p, y, _ in date if keep(p)]
        mean, se = _mean_se(dates, 1)
        enough = sum(1 for date in dates if date) >= 1 + FILTER_SE_EXTRA_DATES   # lag 1
        assert group == {"cells": len(labels_), "hit_rate": pytest.approx(sum(labels_) / len(labels_)),
                         "mean": pytest.approx(mean), "se": pytest.approx(se) if enough else None}

    check(table["all"], lambda p: True)
    check(table["take"], lambda p: p > 0.5)
    check(table["skip"], lambda p: p <= 0.5)
    assert table["take"]["se"] is not None and table["skip"]["se"] is None   # skip has cells on 3 dates only
    assert table["all"]["cells"] == 9 and table["take"]["cells"] == 5 and table["skip"]["cells"] == 4
    assert table["all"]["mean"] == pytest.approx(0.06 / 9) and table["take"]["mean"] == pytest.approx(0.016)
    assert table["skip"]["hit_rate"] == pytest.approx(0.25)   # the tie at 0.5 (a yes label) is skipped

    # take minus all, paired: e = taken * (o - mean_take) / n_take - (o - mean_all) / n_all, summed per date
    m_take, m_all = 0.016, 0.06 / 9
    s = [sum((o - m_take) / 5 * (p > 0.5) - (o - m_all) / 9 for p, _, o in date) for date in F_CELLS]
    se = math.sqrt(sum(x * x for x in s) + sum(s[i] * s[i - 1] for i in range(1, len(s))))
    assert table["take_minus_all"] == {"value": pytest.approx(m_take - m_all), "se": pytest.approx(se)}

    # five equal-count buckets of the forecast: 2, 2, 2, 2 and 1 cells
    assert [(b["low"], b["high"], b["cells"]) for b in table["buckets"]] == [
        (0.1, 0.3, 2), (0.4, 0.5, 2), (0.55, 0.6, 2), (0.7, 0.8, 2), (0.9, 0.9, 1)]
    assert table["buckets"][1]["mean"] == pytest.approx(0.01) and table["buckets"][1]["hit_rate"] == 0.5
    assert table["buckets"][4]["se"] is None   # one cell


def test_a_forecast_at_the_threshold_is_skipped():
    pred = [[0.5, 0.5, 0.5]] * 4 + [[nan] * 3]
    table = _one(_filter_item(pred=pred))["filter"]
    assert table["take"]["cells"] == 0 and table["take"]["mean"] is None
    assert table["skip"]["cells"] == table["all"]["cells"] == 10
    assert table["take_minus_all"] == {"value": None, "se": None}


def test_take_minus_all_is_zero_with_zero_error_when_every_cell_is_taken():
    pred = [[0.9, 0.8, 0.7]] * 4 + [[nan] * 3]
    table = _one(_filter_item(pred=pred, rows=None))["filter"]
    assert table["coverage"] == {"signals": 15, "forecasts": 12, "labels": 11, "scored": 11, "rows": False}
    assert table["take"]["cells"] == table["all"]["cells"] == 11
    assert table["take_minus_all"] == {"value": 0.0, "se": 0.0}


def test_the_threshold_and_hit_rate_follow_the_output():
    # A return target takes forecasts above 0 and counts outcomes above 0 as hits; a rank target takes above 50.
    pred = [[0.02, -0.01, 0.0], [0.03, -0.02, 0.01], [nan] * 3]
    y = [[0.01, -0.02, 0.03], [0.02, 0.0, -0.01], [nan] * 3]
    ret = _one(_filter_item("FwdRet(1, Close)", pred=pred, y=y, outcome=y, rows=[[True] * 3] * 3,
                            model="ridge"))["filter"]
    assert (ret["threshold"], ret["rule"]) == (0.0, "forecast > 0")
    assert ret["take"]["cells"] == 3 and ret["skip"]["cells"] == 3   # the 0.0 forecast is skipped
    assert ret["all"]["hit_rate"] == pytest.approx(3 / 6)            # 0.0 is not above 0
    rank = _one(_filter_item("#PercentRank FwdRet(1)", pred=[[60, 40, 50], [70, 30, 55], [nan] * 3, [nan] * 3],
                             y=[[80, 20, 50], [90, 10, 40], [nan] * 3, [nan] * 3],
                             outcome=[[0.01, -0.01, 0.0], [0.02, -0.02, -0.01], [nan] * 3, [nan] * 3],
                             rows=[[True] * 3] * 4, model="ridge"))["filter"]
    assert (rank["threshold"], rank["rule"], rank["take"]["cells"]) == (50.0, "forecast > 50", 3)
    assert rank["take"]["hit_rate"] == pytest.approx(2 / 3)


def test_the_table_shows_only_for_rows_and_barrier_items_and_never_for_fwdvol():
    assert "filter" in _one(_filter_item(rows=None))                     # Barrier without rows
    pred = [[0.02, -0.01, 0.0], [0.03, -0.02, 0.01], [nan] * 3]
    y = [[0.01, -0.02, 0.03], [0.02, 0.0, -0.01], [nan] * 3]
    plain = _one(_filter_item("FwdRet(1, Close)", pred=pred, y=y, outcome=y, rows=None, model="ridge"))
    assert "filter" not in plain
    vol = [[0.02, 0.01, 0.03], [0.02, 0.02, 0.01], [nan] * 3]
    assert "filter" not in _one(_filter_item("FwdVol(2)", pred=vol, y=vol, outcome=None, rows=[[True] * 3] * 3,
                                             model="ridge"))


def test_one_date_of_signals_has_no_error_and_no_gain():
    # Codex M2 review 4: four signals on one date gave a 15pp take minus all with an error near zero. Cells on fewer
    # than lag + FILTER_SE_EXTRA_DATES distinct dates (lag 1 here) have no error, and take minus all no value.
    pred = [[0.7, 0.8, 0.2], [nan] * 3, [nan] * 3]
    out = [[0.10, 0.20, -0.10], [nan] * 3, [nan] * 3]
    item = _filter_item(pred=pred, y=[[1, 1, 0], [nan] * 3, [nan] * 3], outcome=out, rows=None)
    block = learn_block([item])
    table = block["items"][0]["filter"]
    assert table["all"]["cells"] == 3 and table["all"]["mean"] == pytest.approx(0.2 / 3)
    assert table["all"]["se"] is None and table["take"]["se"] is None
    assert table["take_minus_all"] == {"value": None, "se": None}
    lines = learn_lines(block)
    assert "  take minus all: mean outcome n/a (se n/a)" in lines


def test_take_minus_all_needs_the_take_cells_on_enough_dates_too():
    # Codex M2 fix check 4: 40 scored dates, trades taken on one date gave a 19.5pp gain with an error of 0.47pp while
    # the take row itself showed no error. Take minus all needs its take cells on lag + 3 dates as well.
    from photontest.learn.report import _filter
    from photontest.learn.targets import parse_target

    p = np.full((40, 4), 0.2)
    returns = np.zeros_like(p)
    p[20], returns[20] = 0.8, 0.20
    valid = np.ones_like(p, dtype=bool)
    table = _filter(p, (returns > 0).astype(float), returns, valid, valid, valid, True, "probability",
                    parse_target("Barrier(0.2, 0.03, 3)"), 3)
    assert table["all"]["se"] is not None and table["take"]["se"] is None
    assert table["take_minus_all"] == {"value": None, "se": None}
    # Take cells on exactly lag + 3 = 6 dates are enough.
    p[20:26], returns[20:26] = 0.8, 0.20
    table = _filter(p, (returns > 0).astype(float), returns, valid, valid, valid, True, "probability",
                    parse_target("Barrier(0.2, 0.03, 3)"), 3)
    assert table["take"]["se"] is not None and table["take_minus_all"]["se"] is not None


def test_the_error_needs_a_few_more_dates_than_the_lag():
    # F_CELLS: scored cells on dates 0 to 3, lag 1. Four dates (lag + 3) give errors; three do not.
    assert FILTER_SE_EXTRA_DATES == 3
    assert _one(_filter_item())["filter"]["all"]["se"] is not None
    pred = [row[:] for row in F_PRED]
    pred[3] = [nan] * 3
    table = _one(_filter_item(pred=pred))["filter"]
    assert table["all"]["cells"] == 7 and table["all"]["se"] is None and table["take"]["se"] is None
    assert table["take_minus_all"] == {"value": None, "se": None}


def test_the_take_or_skip_lines_come_under_the_calibration_line():
    block = learn_block([_filter_item()])
    json.dumps(block, allow_nan=False)
    lines = learn_lines(block)
    start = next(i for i, line in enumerate(lines) if line.startswith("  calibration"))
    assert lines[start + 1] == ("  take or skip: 14 setup signals in the test window (rows holds), 13 with a forecast, "
                                "10 with a completed label, 9 scored (both); the lines below use the scored cells")
    assert lines[start + 2].startswith("  outcome: the bracket order's return before costs, at the level")
    assert lines[start + 3].startswith("  all rows: 9 cells, hit rate 0.4444, mean outcome 0.006667 (se ")
    assert lines[start + 4].startswith("  take (forecast > 0.5): 5 cells, hit rate 0.6, mean outcome 0.016 (se ")
    assert lines[start + 5].startswith("  skip (forecast <= 0.5): 4 cells, hit rate 0.25, mean outcome -0.005 (se ")
    assert lines[start + 6].startswith("  take minus all: mean outcome 0.009333 (se ")
    assert lines[start + 7].startswith("  buckets (forecast range: cells, hit rate, mean outcome (se)): 0.1-0.3: 2, 0, ")
    assert lines[start + 8] == ("  note: the bucket edges come from the whole test window after the fact; they are "
                                "not a rule the strategy could have used")
    assert lines[start + 9].startswith("  rows: ")


def test_outcomes_of_return_rank_and_yes_no_targets():
    panel = lf.walk(seed=3, days=60, symbols=8)

    def lab(text):
        return labels(parse_target(text), panel.O, panel.C, panel.member, panel.dates, panel.symbols, panel.meta)

    plain = lab("FwdRet(3)")
    np.testing.assert_array_equal(plain.outcome, plain.y)
    rank, base = lab("#PercentRank FwdRet(3)"), lab("FwdRet(3)").y
    np.testing.assert_array_equal(rank.outcome, np.where(np.isfinite(rank.y), base, nan))
    yes_no, widest = lab("FwdRet(2) > 0 and FwdRet(4, Close) < 0.1"), lab("FwdRet(4, Close)").y
    np.testing.assert_array_equal(yes_no.outcome, np.where(np.isfinite(yes_no.y), widest, nan))
    assert np.isfinite(yes_no.outcome).sum() > 100
    assert lab("FwdVol(5)").outcome is None


def test_the_placebo_shifts_the_outcome_with_the_label():
    from photontest.learn.fit import shift_labels

    y = np.arange(12.0).reshape(4, 3)
    shifted = shift_labels(Labels(y=y, k=1, outcome=-y), 2)
    np.testing.assert_array_equal(shifted.outcome, -shifted.y)
