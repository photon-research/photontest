"""Pin, before script columns narrow it: the Rust core refuses a configured feature provider beside imported lists,
SymInfo, economics or a FlexData timeframe source, by name (photontest/engine/rust/spec.py, _feature_provider_outputs).
Python merges those sources into the cache and rewrites the options before the providers run; the Rust re-run does
not, so a configured provider could see different inputs. Script columns may lift the refusal only when every
provider is a script column; a configured provider keeps it. Each refusal has a twin that runs on Rust."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")

_PROVIDER = "tests.feature_provider_helpers:build_quality_provider"
_REFUSAL = ("core='rust_only': the Rust core cannot run this backtest: feature providers with imported lists, "
            "SymInfo or FlexData timeframe sources are not supported yet")


def _frame(rows=20, symbols=("AAA", "BBB")):
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    frames = []
    for i, symbol in enumerate(symbols):
        k = np.arange(rows)
        close = 50 + 3 * np.sin(k * .4 * (i + 1)) + .1 * k
        frames.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": close, "H": close + 1, "L": close - 1,
                                    "C": close, "V": 1000. + k}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _run(entry="quality_gate > 0", **options):
    strategy = AdvancedStrategy(name="Q", side="long", entry_setup=entry, exit_rule="bars_held == 2",
                                setup_score="C", qty_type="percent", quantity=0.2, max_positions=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest([strategy], _frame(), 100_000, {"allocator_mode": "realtest", "core": "rust_only",
                                                              **options})
    return result if isinstance(result, list) else [result]


_IMPORTED = {
    "inlist": {"realtest_data_bindings": {"lists": [{"column": "_rt_inlist_0", "reference": "Tech"}]}},
    "listnum": {"realtest_data_bindings": {"lists": [{"column": "list_num"}]}},
    "economics": {"realtest_data_bindings": {"economics": True}},
    "syminfo": {"realtest_data_bindings": {"metadata": [
        {"column": "_rt_pointvalue", "field": "point_value", "kind": "instrument"}]}},
    "flexdata": {"tf_data": {"1d": "flexdata"}},
}


@pytest.mark.parametrize("source", list(_IMPORTED))
def test_config_provider_beside_an_imported_source_is_refused_on_rust_by_name(source):
    from photontest.engine.rust.dispatch import RustFallbackRefused

    with pytest.raises(RustFallbackRefused, match=re.escape(_REFUSAL)):
        _run(feature_providers=[_PROVIDER], **_IMPORTED[source])


def test_twin_config_provider_alone_runs_on_rust():
    rows = _run(feature_providers=[_PROVIDER])
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in rows)
    assert sum(len(row["trades"]) for row in rows) >= 3


def test_twin_economics_without_a_provider_runs_on_rust():
    rows = _run(entry="C > 0", realtest_data_bindings={"economics": True},
                instrument_metadata_by_symbol={"AAA": {"point_value": 1}, "BBB": {"point_value": 1}})
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in rows)
    assert sum(len(row["trades"]) for row in rows) >= 3


def test_one_bare_strategy_with_a_config_provider_runs_on_rust():
    """A bare strategy (not in a list) with a config provider used to crash the Rust glue with a TypeError
    before any fallback; it now runs on Rust like a one-item list."""
    import photontest as pt
    from tests.test_rust_columns import _frame, _strategy

    strategy = _strategy("quality_gate > 0")[0]
    options = {"allocator_mode": "realtest", "feature_providers": [_PROVIDER]}
    rust = pt.run_backtest_advanced_fast(strategy, _frame(), initial_capital=100_000, options={**options, "core": "rust_only"})
    python = pt.run_backtest_advanced_fast(strategy, _frame(), initial_capital=100_000, options={**options, "core": "python"})
    assert rust["core_path"] == "rust"
    assert len(rust["trades"]) == len(python["trades"])
