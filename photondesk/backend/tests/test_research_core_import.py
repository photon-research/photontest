import sys
import importlib
import importlib.util as iu

import pytest

from photondesk.services.research_core import import_research


def _research_core_present() -> bool:
    # True if the canonical research package is importable, without
    # importing it. The backend venv intentionally ships without photontest
    # (photondesk/CLAUDE.md: "photontest imports are optional"), so the real
    # end-to-end resolve is only assertable where the core is actually present.
    try:
        return iu.find_spec("photontest.research") is not None
    except ModuleNotFoundError:
        return False


def test_import_research_resolves_optimize_and_wfo():
    if not _research_core_present():
        pytest.skip("research core not importable in this env (photontest optional)")
    mod = import_research()
    # the resolver returns a namespace with the core callables PhotonDesk drives
    assert callable(mod.optimize)
    assert callable(mod.walk_forward_optimize)
    assert callable(mod.cross_validated_optimize)
    assert callable(mod.make_build_fn)
    assert callable(mod.validate_param_space)
    assert callable(mod.serialize_optimize_result)
    assert callable(mod.serialize_wfo_result)


def test_module_import_does_not_eagerly_import_photontest():
    # Real laziness check (not a repr string match): importing the resolver module
    # must NOT pull photontest into sys.modules at module scope.
    for name in list(sys.modules):
        if name == "photontest" or name.startswith("photontest."):
            del sys.modules[name]
    sys.modules.pop("photondesk.services.research_core", None)
    importlib.import_module("photondesk.services.research_core")
    assert "photontest" not in sys.modules
    assert not any(n.startswith("photontest.") for n in sys.modules)
