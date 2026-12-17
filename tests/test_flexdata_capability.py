import pytest

from photontest.data_sources.flexdata_capability import (
    FlexDataCapabilityError,
    _supports_contract_identity,
    probe_flexdata_capability,
    require_flexdata_capability,
)
import types


def test_core_environment_reports_actionable_optional_capability():
    capability = probe_flexdata_capability()
    assert capability.installation_mode in {
        "unavailable",
        "workspace_editable",
        "installed_distribution",
    }
    portable = capability.portable_dict()
    assert set(portable["capability_state"]) == {
        "installed", "licensed", "configured", "usable"
    }
    assert portable["capability_state"]["usable"] == (
        capability.available and capability.compatible
    )
    assert all("C:\\" not in str(value) for value in portable.values())
    if not capability.available:
        with pytest.raises(FlexDataCapabilityError, match="Use a CSV, Parquet, or Yahoo Finance data source"):
            require_flexdata_capability()


def test_probe_reports_absent_incompatible_and_malformed_states(monkeypatch):
    import photontest.data_sources.flexdata_capability as module

    monkeypatch.setattr(module.util, "find_spec", lambda _name: None)
    monkeypatch.delitem(module.sys.modules, "photondata", raising=False)
    absent = module.probe_flexdata_capability()
    assert absent.diagnostic_code == "not_installed"
    assert absent.compatible is False
    assert "Use a CSV, Parquet, or Yahoo Finance data source" in absent.guidance

    fake_spec = types.SimpleNamespace(origin="/installed/flexdata/__init__.py")
    monkeypatch.setattr(module.util, "find_spec", lambda _name: fake_spec)
    monkeypatch.setattr(module.metadata, "version", lambda _name: "1.0")
    monkeypatch.setattr(
        module,
        "import_module",
        lambda _name: types.SimpleNamespace(get=lambda symbols: None),
    )
    incompatible = module.probe_flexdata_capability()
    assert incompatible.available is True
    assert incompatible.compatible is False
    assert incompatible.diagnostic_code == "incompatible_surface"

    def fail_import(_name):
        raise RuntimeError("broken provider")

    monkeypatch.setattr(module, "import_module", fail_import)
    malformed = module.probe_flexdata_capability()
    assert malformed.available is False
    assert malformed.installation_mode == "broken_installation"
    assert malformed.diagnostic_code == "import_failed"


def test_contract_identity_capability_is_detected_from_public_get_surface():
    explicit = types.SimpleNamespace(
        get=lambda symbols, *, include_contract=False: None
    )
    kwargs = types.SimpleNamespace(get=lambda symbols, **kwargs: None)
    legacy = types.SimpleNamespace(get=lambda symbols, start=None: None)
    assert _supports_contract_identity(explicit)
    assert _supports_contract_identity(kwargs)
    assert not _supports_contract_identity(legacy)
