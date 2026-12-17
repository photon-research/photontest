"""Compatibility pins for the Learn meta-labeling work (``META_PLAN.md`` section 4): a Learn item that uses none of
the new forms keeps its fit store keys, forecasts, trades and report exactly.

Each case runs one Learn item and one strategy that reads it through the Python engine, on a fixed synthetic panel,
with the fit store in a temporary folder. The pins were taken on ``feat/learn-all`` at 6c540a819, before any
meta-labeling code. Learner versions are fixed to one text, so the pins do not depend on the installed numpy (the
fit store key and the report name the versions). Numbers are rounded to 10 significant digits before hashing, so a
last-bit difference between machines does not fail a pin; a changed label, fit or trade does.

M2 adds a take or skip table (``filter``) to the report of items with a row condition or a Barrier target, by design
(``META_PLAN.md`` section 5, phase 2). The report pins are taken with that one key and its lines left out, so they
still prove every other report line and field unchanged; the plain and search items must not have the table at all.
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings

import numpy as np
import pytest

import photontest as pt
import photontest.learn.prepass as prepass
from photontest.engine.run import run_backtest
from photontest.learn import learners
from photontest.learn.report import learn_lines
from tests import learn_fixtures

RT = {"allocator_mode": "realtest", "core": "python"}
FEATURES = ["C / O - 1", "C / C[1] - 1"]

CASES = {
    "plain": (pt.Learn("FwdRet(5)", FEATURES, alias="Pred", model="ridge", retrain=20, window=120), "Pred > 0"),
    "rows": (pt.Learn("FwdRet(5)", FEATURES, alias="Pred", model="ridge", retrain=20, window=120, rows="C > C[3]"),
             "Pred > 0"),
    "barrier": (pt.Learn("Barrier(0.02, 0.015, 5)", FEATURES, alias="Pred", model="logistic", retrain=20,
                         window=120, rows="C > C[3]"), "Pred > 0.5"),
    "search": (pt.Learn("FwdRet(5)", FEATURES, alias="Pred", model="ridge", budget="normal", retrain=20, window=120),
               "Pred > 0"),
}

#: case -> (fit store keys digest, forecasts digest, trades digest, report text digest, report JSON digest), from
#: 6c540a819.
PINS = {
    "plain": ("9562ae0f9ab25192", "366aae6abed9bba7", "cf9bd5b0c29fb533", "58adbdcd12b1f32e", "d348977f0971d8ab"),
    "rows": ("b733fee0d14144d6", "cabd35f981b6a35f", "c27815acd8ada67a", "60db5f34a7ce2a14", "ecff2ac52564dfc2"),
    # Re-pinned in M2: a bar touching both levels now follows the engine's same-bar rule (Barrier never reached main).
    "barrier": ("e94b21ea4b3731f3", "65e6ddf4646aeb3f", "1fead37a61ee1927", "9276d01cc26581a5", "88bcb097ce9e08c4"),
    "search": ("45d992ddb474a47b", "5130f15e516188b8", "917e15dabe7ffa8a", "d0278469ca01ac86", "6c99475f5efb9181"),
}


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def _rounded(value):
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(f"{value:.10g}")
    if isinstance(value, dict):
        return {str(key): _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    if isinstance(value, np.ndarray):
        return _rounded(value.tolist())
    if isinstance(value, np.generic):
        return _rounded(value.item())
    return value


def _digests(case, tmp_path, monkeypatch):
    spec, entry = CASES[case]
    store = tmp_path / "store"
    monkeypatch.setenv("PHOTONTEST_LEARN_STORE", str(store))
    monkeypatch.setattr(learners, "learner_versions", lambda model: {"numpy": "pinned"})
    seen = []
    original = prepass.run_learn

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append({alias: np.array(values) for alias, values in out[0].items()})
        return out

    monkeypatch.setattr(prepass, "run_learn", spy)
    frame = learn_fixtures.planted_edge(seed=11, days=320, symbols=6).frame()
    strategy = pt.AdvancedStrategy(name="Q", side="long", entry_setup=entry, exit_rule="bars_held >= 2",
                                   setup_score="Pred", qty_type="percent", quantity=0.2, max_positions=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest([strategy], frame, 100_000.0, {**RT, "learn": [dict(spec)]})
    (row,) = result if isinstance(result, list) else [result]
    keys = sorted(path.name for path in store.glob("*.json.gz"))
    trades = [(t["symbol"], int(t["entry_date"]), int(t["exit_date"]), t["pnl"], t.get("quantity"))
              for t in row["trades"]]
    assert keys and len(seen) == 1 and trades
    (item,) = row["learn"]["items"]
    assert ("filter" in item) == (case in ("rows", "barrier")), case
    report = {**row["learn"], "items": [{key: value for key, value in item.items() if key != "filter"}]}
    return (_sha(keys), _sha(_rounded(seen[0]["Pred"])), _sha(_rounded(trades)),
            _sha("\n".join(learn_lines(report))), _sha(_rounded(report)))


@pytest.mark.parametrize("case", list(CASES))
def test_a_learn_without_the_new_forms_keeps_its_keys_forecasts_trades_and_report(case, tmp_path, monkeypatch):
    got = _digests(case, tmp_path, monkeypatch)
    assert got == PINS[case], f"{case}: {got}"
