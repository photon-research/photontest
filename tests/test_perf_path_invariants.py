"""Task 0.2 — pin the perf path under test (real APIs).

`allocator_mode='realtest'` must normalize to `selector_mode='realtest'`
(options.py:224, via validate_photon_options), and tracing must be off by default so
profiles aren't polluted.
"""
from photontest.engine import options as eng_options


def test_realtest_allocator_maps_to_realtest_selector():
    norm = eng_options.validate_photon_options({"allocator_mode": "realtest"})
    assert norm.get("selector_mode") == "realtest"


def test_tracing_off_by_default():
    norm = eng_options.validate_photon_options({})
    assert not norm.get("trace_strategies")
    assert not norm.get("allocator_trace_path")
    assert not norm.get("include_allocator_debug", False)
