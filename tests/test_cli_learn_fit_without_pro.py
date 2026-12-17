"""`photontest learn fit` in the free PhotonTest, which has no live trading package."""

import importlib.abc
import sys

import pytest

from photontest import cli


class _Absent(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] == cli._LIVE_PACKAGE:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


def test_learn_fit_says_photonlive_pro_is_not_installed(monkeypatch, capsys):
    for name in list(sys.modules):
        if name.split(".")[0] == cli._LIVE_PACKAGE:
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_Absent(), *sys.meta_path])

    assert cli._learn_main(["fit", "--deployment", "demo"]) == 2
    assert "PhotonLive Pro is not installed" in capsys.readouterr().err


class _BrokenLive(importlib.abc.MetaPathFinder):
    """The live package is there, but a module it needs is not."""

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] == cli._LIVE_PACKAGE:
            raise ModuleNotFoundError("No module named 'needed_dependency'", name="needed_dependency")
        return None


def test_learn_fit_fails_loud_on_a_broken_live_install(monkeypatch):
    for name in list(sys.modules):
        if name.split(".")[0] == cli._LIVE_PACKAGE:
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_BrokenLive(), *sys.meta_path])

    with pytest.raises(ModuleNotFoundError) as err:
        cli._learn_main(["fit", "--deployment", "demo"])
    assert err.value.name == "needed_dependency"
