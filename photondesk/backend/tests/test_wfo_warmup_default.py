"""P2.4: the WFO request-model default carries a run-in, so an OOS window opens with its positions.

``WalkForwardOptimizeRequest.warmup_bars`` is what the optimize route passes to the research core
when a client omits it (routes/optimize.py: ``warmup_bars=body.warmup_bars``). With 0 each
OOS window opens flat; indicators read all earlier bars either way. The default must be > 0; it mirrors
the research core default, and the core clamps it to the bars there are.
"""

import pytest
from pydantic import ValidationError

from photondesk.models import WalkForwardOptimizeRequest


def test_wfo_request_default_warmup_bars_is_positive():
    default = WalkForwardOptimizeRequest.model_fields["warmup_bars"].default
    assert isinstance(default, int) and default > 0, (
        f"WalkForwardOptimizeRequest.warmup_bars default should be > 0, "
        f"got {default!r}"
    )


def test_wfo_request_omitted_warmup_bars_uses_the_default():
    # A client that omits warmup_bars still gets the default the route forwards to the core.
    req = WalkForwardOptimizeRequest(params=[])
    assert req.warmup_bars > 0


def test_wfo_request_explicit_warmup_bars_preserved():
    # An explicit value (incl. 0 for a window that opens flat) is still honored, not overridden.
    assert WalkForwardOptimizeRequest(params=[], warmup_bars=0).warmup_bars == 0
    assert WalkForwardOptimizeRequest(params=[], warmup_bars=120).warmup_bars == 120


def test_wfo_request_accepts_all_optimizer_methods():
    # The core WFO runner delegates to the same optimizer as plain optimize, so the PhotonDesk request
    # model must not silently lag behind the grid/random/genetic/bayesian method surface.
    for method in ("grid", "random", "genetic", "bayesian"):
        assert WalkForwardOptimizeRequest(params=[], method=method).method == method


def test_wfo_request_requires_unsuffixed_objective():
    with pytest.raises(ValidationError, match=r"cannot end in \*_oos"):
        WalkForwardOptimizeRequest(params=[], objective="sharpe_oos")
