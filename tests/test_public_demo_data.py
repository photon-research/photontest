from __future__ import annotations

import pandas as pd

from photontest.app_services.domain.models import RunSpec


def _spec(source: str, **engine_options) -> RunSpec:
    return RunSpec(
        portfolio_name="Public demo",
        data_source=source,
        start_date="2024-01-02",
        end_date="2024-01-05",
        engine_options=engine_options,
    )


def test_demo_etf_is_offline_multisymbol_and_deterministic(monkeypatch):
    from photontest.app_services.adapters.photontest_adapter import load_data

    monkeypatch.setattr(
        "photontest.load_yfinance_multiple",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network loader used")),
    )
    first = load_data(_spec("demo_etf"))
    second = load_data(_spec("demo_etf"))

    pd.testing.assert_frame_equal(first, second)
    assert set(first.index.get_level_values("symbol")) == {"SPY", "QQQ", "IWM"}
    assert first.attrs["data_identity"]["provider"] == "photontest_public_demo"
    assert first.attrs["data_identity"]["synthetic"] is True
    identity = first.attrs["data_identity"]
    assert identity["realtime_status"] == "not_realtime"
    assert identity["corporate_action_policy"] == "not_applicable_synthetic"
    assert identity["limitations"]


def test_demo_intraday_has_explicit_economic_sessions():
    from photontest.app_services.adapters.photontest_adapter import load_data

    data = load_data(_spec("demo_intraday", timeframe="5m"))

    dates = data.index.get_level_values("date")
    assert str(dates.tz) == "America/New_York"
    assert data.attrs["session_policy"] == {
        "kind": "equity_rth",
        "market": "us_equities",
        "timezone": "America/New_York",
        "boundary": "09:30",
    }
    labels = data.attrs["session_labels"]
    assert len(labels) == len(data)
    assert labels.nunique() == 4
    assert data.attrs["bar_completion_policy"] == "completed_bars_only"
