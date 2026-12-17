"""Install-without-GUI in-process smoke (Hardening spec WS5.3.b, fast gate).

Blocks the optional NiceGUI dependency via a real MetaPathFinder, then proves
MCP/app_services import clean. The authoritative gate is the clean-venv
test below; this is the fast pre-check.
"""
import importlib
import importlib.abc
import sys

import pytest

_BLOCKED = ("nicegui",)


class _BlockFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in _BLOCKED:
            raise ModuleNotFoundError(f"blocked for no-gui smoke: {fullname}")
        return None  # defer to the real finders


@pytest.fixture
def no_gui(monkeypatch):
    for mod in list(sys.modules):
        if mod.split(".")[0] in _BLOCKED:
            monkeypatch.delitem(sys.modules, mod, raising=False)
    finder = _BlockFinder()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    importlib.invalidate_caches()
    yield


def test_mcp_server_imports_without_gui(no_gui):
    assert importlib.import_module("photontest_mcp.server") is not None


def test_app_services_adapter_imports_without_gui(no_gui):
    assert importlib.import_module("photontest.app_services.adapters.photontest_adapter") is not None
