"""R10: the execution-assumption preview must match the executed run's manifest exactly.

Two stages because a preview can skip simulation but not data loading. Stage 1 is pure
configuration and labels every field with the stage that can answer it — a static preview
that guessed "1d" or "rth" would be the R14 overstatement one artifact earlier. Stage 2 is a
*projection* of the run input manifest, so preview == manifest holds by construction and is
pinned here against a real direct-engine run.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.services.run_preview import (
    build_data_bound_preview,
    build_static_preview,
)


def _run_result() -> dict:
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.engine.run import run_backtest

    rows = []
    for i in range(30):
        c = 100.0 + np.sin(i / 3.0) + i * 0.1
        rows.append(
            (pd.Timestamp("2024-01-01") + pd.Timedelta(days=i), "AAA",
             c - 0.5, c + 1.0, c - 1.0, c, 1_000.0)
        )
    frame = (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"]).sort_index()
    )
    strategy = AdvancedStrategy(
        name="s", side="long", entry_setup="C > C[1]", exit_rule="bars_held >= 2",
        max_positions=1, qty_type="percent", quantity=0.5,
    )
    result = run_backtest(
        [strategy], frame, initial_capital=100_000.0, options={"timezone": "UTC"}
    )
    return result[0] if isinstance(result, list) else result


def test_static_stage_labels_every_field_and_guesses_nothing() -> None:
    options = {"timezone": "UTC", "fee_model": "commission", "commission_fixed": 25.0}
    preview = build_static_preview(None, options)

    assert preview["stage"] == "static_configuration"
    semantics = preview["data_semantics"]
    assert semantics["timezone"] == {"value": "UTC", "stage": "configuration"}
    for field in ("timeframe", "calendar", "session"):
        assert semantics[field]["stage"] == "data_bound_pending", (
            f"{field} was answered statically without configuration backing it"
        )
        assert semantics[field]["value"] is None
    assert preview["costs"]["commission_fixed"]["value"] == 25.0
    assert preview["data_trust"]["stage"] == "data_bound_pending"


def test_static_stage_sees_the_nested_session_channel() -> None:
    preview = build_static_preview(None, {"flexdata_kwargs": {"session": "globex"}})
    assert preview["data_semantics"]["session"] == {
        "value": "globex",
        "stage": "configuration",
    }


def test_data_bound_stage_equals_the_executed_manifest_exactly() -> None:
    """The acceptance clause, pinned against a real run rather than a fixture manifest."""
    result = _run_result()
    manifest = result["input_manifest"]

    preview = build_data_bound_preview(manifest)

    assert preview["stage"] == "data_bound"
    assert preview["manifest_sha256"] == manifest["manifest_sha256"]
    for field, value in preview["fields"].items():
        assert value == manifest[field], (
            f"{field}: preview shows {value!r} but the executed manifest recorded "
            f"{manifest[field]!r} — the projection drifted"
        )
    assert preview["semantic_field_provenance"] == manifest["semantic_field_provenance"]
    assert preview["data_trust"] == manifest["data_trust"]
    assert preview["data_identity"]["content_sha256"] == (
        manifest["data_identity"]["content_sha256"]
    )


def test_static_and_data_bound_stages_agree_where_configuration_answered() -> None:
    """A configuration-backed static value must survive to the executed manifest unchanged."""
    result = _run_result()
    manifest = result["input_manifest"]
    static = build_static_preview(None, {"timezone": "UTC"})

    assert static["data_semantics"]["timezone"]["value"] == manifest["timezone"] == "UTC"
    assert manifest["semantic_field_provenance"]["timezone"] == "explicit_configuration"


def test_the_preview_is_attached_to_the_managed_run_before_simulation(monkeypatch) -> None:
    """Final review, finding 6: builders that only tests call are not a product capability.
    The managed adapter must attach the data-bound preview to the run record BEFORE the
    engine executes, so an operator surface can show it pre-run and the stored run proves
    what was previewable."""
    from types import SimpleNamespace

    from photontest.app_services.adapters import photontest_adapter as adapter
    from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
    from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
    from photontest.data import prepare_multiindex_data

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "O": [100.0, 101.0], "H": [101.0, 102.0], "L": [99.0, 100.0],
            "C": [100.5, 101.5], "V": [1000, 1000], "symbol": ["AAA", "AAA"],
        }
    ).set_index("date")
    data = prepare_multiindex_data([frame])
    data.attrs["instrument_metadata_by_symbol"] = {
        "AAA": {"price_currency": "USD", "point_value": 1}
    }

    portfolio = PortfolioConfig(
        name="Preview wiring", data_source="demo_etf",
        start_date="2024-01-01", end_date="2024-01-02",
        strategies=[StrategyConfig(name="s", entry_setup="1", exit_rule="0", max_positions=1)],
    )
    spec, _w, errors = build_run_spec_from_portfolio(portfolio, run_overrides={})
    assert errors == []

    monkeypatch.setattr(adapter, "load_data", lambda *_a, **_k: data)

    def stop_before_engine(*_a, **_k):
        raise RuntimeError("stop before engine")

    monkeypatch.setattr(adapter, "run_backtest", stop_before_engine)
    with pytest.raises(RuntimeError, match="stop before engine"):
        adapter.run_full_backtest("preview-wiring-test", spec)

    preview = spec.data_provenance.get("execution_preview")
    manifest = spec.data_provenance.get("input_manifest")
    assert preview is not None, "no preview was attached before the engine ran"
    assert preview["manifest_sha256"] == manifest["manifest_sha256"]
    assert preview["data_trust"] == manifest["data_trust"]
