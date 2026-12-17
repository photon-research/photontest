"""P4 (Part B): resolve_feature_tables + load_data feature-enrichment wiring.

Verifies the feature_tables config resolves offline (csv / inline / unknown-source), and that
load_data enriches the OHLCV frame when feature_tables is present and is byte-identical (no extra
columns) when absent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources.feature_provider import resolve_feature_tables


# ---- resolver (offline) --------------------------------------------------

def test_resolve_csv_source(tmp_path):
    p = tmp_path / "events.csv"
    pd.DataFrame({"earnings_date": ["2024-01-03"], "symbol": ["AAA"]}).to_csv(p, index=False)
    tables = resolve_feature_tables({"events": {"source": f"csv:{p}"}}, ["AAA"])
    assert "events" in tables and list(tables["events"]["symbol"]) == ["AAA"]


def test_resolve_inline_df():
    ev = pd.DataFrame({"earnings_date": ["2024-01-03"], "symbol": ["AAA"]})
    tables = resolve_feature_tables({"events": {"df": ev}}, ["AAA"])
    assert tables["events"] is ev
    # a bare DataFrame value also works
    tables2 = resolve_feature_tables({"events": ev}, ["AAA"])
    assert tables2["events"] is ev


def test_resolve_inline_data_list():
    tables = resolve_feature_tables(
        {"corporate_actions": {"source": "inline",
                               "data": [{"date": "2024-01-04", "symbol": "AAA",
                                         "action_type": "split", "value": 2.0}]}}, ["AAA"])
    assert "corporate_actions" in tables and len(tables["corporate_actions"]) == 1


def test_resolve_unknown_source_raises():
    # A declared feature table is a run input: it is never skipped silently.
    with pytest.raises(ValueError, match="unknown source"):
        resolve_feature_tables({"events": {"source": "magic"}}, ["AAA"])


def test_resolve_bad_csv_raises():
    with pytest.raises(FileNotFoundError):
        resolve_feature_tables({"events": {"source": "csv:/no/such/file.csv"}}, ["AAA"])


# ---- load_data wiring ----------------------------------------------------

def _ohlcv_csv(path):
    rows = []
    for d in pd.date_range("2024-01-01", periods=6, freq="D"):
        for s in ("AAA", "BBB"):
            rows.append({"date": d.strftime("%Y-%m-%d"), "symbol": s,
                         "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6})
    pd.DataFrame(rows).to_csv(path, index=False)


def _spec(csv_path, feature_tables=None):
    from photontest.app_services.domain.models import RunSpec
    opts = {"feature_tables": feature_tables} if feature_tables else {}
    return RunSpec(portfolio_name="t", data_source=str(csv_path), start_date="2024-01-01",
                   end_date="2024-01-31", engine_options=opts)


def test_load_data_no_feature_tables_is_unchanged(tmp_path):
    from photontest.app_services.adapters.photontest_adapter import load_data
    csv = tmp_path / "ohlcv.csv"; _ohlcv_csv(csv)
    base = load_data(_spec(csv))
    assert set(base.columns) == {"O", "H", "L", "C", "V"}   # no feature columns when absent


def test_load_data_enriches_when_feature_tables_present(tmp_path):
    from photontest.app_services.adapters.photontest_adapter import load_data
    csv = tmp_path / "ohlcv.csv"; _ohlcv_csv(csv)
    ev = pd.DataFrame({"earnings_date": ["2024-01-03"], "symbol": ["AAA"]})
    df = load_data(_spec(csv, feature_tables={"events": {"df": ev}}))
    assert "has_earnings_today" in df.columns
    # flag set on AAA's 2024-01-03 row, 0 elsewhere
    aaa = df.xs("AAA", level="symbol")
    assert float(aaa.loc[pd.Timestamp("2024-01-03"), "has_earnings_today"]) == 1.0
    assert float(aaa.loc[pd.Timestamp("2024-01-02"), "has_earnings_today"]) == 0.0


def test_managed_corporate_action_table_activates_explicit_engine_contract(tmp_path):
    from types import SimpleNamespace
    from photontest.app_services.adapters.photontest_adapter import _build_engine_call_options

    spec = _spec(
        tmp_path / "unused.csv",
        feature_tables={
            "corporate_actions": {
                "source": "inline",
                "data": [
                    {
                        "date": "2024-01-04",
                        "symbol": "AAA",
                        "action_type": "dividend",
                        "value": 1.0,
                    }
                ],
            }
        },
    )
    options = _build_engine_call_options(
        spec,
        portfolio_config=None,
        strategies=[SimpleNamespace(name="s")],
    )
    assert options["corporate_action_policy"] == "separate_actions"
