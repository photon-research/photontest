"""PhotonDesk resolver binds directly to photontest.research (shim retired 2026-08-20)."""
import importlib.util as iu

import pytest


def test_resolver_binds_canonical_research_package():
    if iu.find_spec("photondesk.services.research_core") is None:
        pytest.skip("research_core resolver not present")
    import photondesk.services.research_core as rc
    ns = rc.import_research()
    from photontest.research.optimizer import optimize as canon_optimize
    assert ns.optimize is canon_optimize
