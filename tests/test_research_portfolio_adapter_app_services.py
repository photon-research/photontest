"""portfolio_adapter builds strategies through the canonical app_services adapter."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_make_build_fn_uses_app_services_adapter(monkeypatch):
    # Spy: make_build_fn must call the app_services adapter's builder, not the GUI one.
    import photontest.app_services.adapters.photontest_adapter as appsvc_adapter
    called = {}

    def _fake_build(pc):
        called["hit"] = True
        return [SimpleNamespace(name="S1")]

    monkeypatch.setattr(appsvc_adapter, "build_advanced_strategies_from_config", _fake_build)

    from photontest.research.portfolio_adapter import make_build_fn
    pc = SimpleNamespace(strategies=[{"id": "S1"}], engine_options={})
    build = make_build_fn(pc)
    strategies, opts = build({})  # empty engine-option overrides
    assert called.get("hit") is True
    assert strategies and isinstance(opts, dict)
