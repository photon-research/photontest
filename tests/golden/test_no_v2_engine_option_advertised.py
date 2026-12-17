"""V2 must not be advertised as a selectable engine on any Python surface.

Asserts against the IMPORTED schema objects (the real values consumers read),
not source strings, so a renamed constant or a copy in another module is still
caught. The photondesk TS schema is covered by its own vitest in the frontend
step below.
"""
from __future__ import annotations


def test_gui_engine_options_schema_excludes_v2():
    from photontest.app_services.services.engine_options_schema import ENGINES
    assert "v2" not in tuple(ENGINES), f"GUI ENGINES still advertises v2: {ENGINES}"


def test_agent_context_pack_does_not_advertise_v2():
    # context_pack renders engine guidance; the rendered text must not list v2.
    import photontest_agent.context_pack as cp
    blob = "".join(
        str(getattr(cp, n)) for n in dir(cp)
        if isinstance(getattr(cp, n, None), str)
    )
    # Strip tokens that contain "v2" but are NOT the retired engine: the old
    # package path (engine_v2) and the legitimate RealTest option key
    # rt_maxsetups_model_v2 (a real engine-option name, intentionally retained).
    normalized = (
        blob.lower()
        .replace("engine_v2", "")
        .replace("maxsetups_model_v2", "")
    )
    assert "v2" not in normalized, \
        "agent context_pack still advertises engine v2 to agents"
