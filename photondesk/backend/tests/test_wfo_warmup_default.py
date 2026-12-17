"""P2.4: the WFO request-model default carries warmup so OOS starts WARM, not cold.

``WalkForwardOptimizeRequest.warmup_bars`` is what the optimize route passes to the research core
when a client omits it (routes/optimize.py: ``warmup_bars=body.warmup_bars``). A default of 0 would
run each OOS window on cold indicators (no history -> NaN / no signal), biasing the OOS curve. The
default must be > 0; it mirrors the research core default and the core
clamps it to whatever pre-window history exists, so it never starves short series.
"""

import pytest
from pydantic import ValidationError

from photondesk.models import WalkForwardOptimizeRequest


def test_wfo_request_default_warmup_bars_is_positive():
    default = WalkForwardOptimizeRequest.model_fields["warmup_bars"].default
    assert isinstance(default, int) and default > 0, (
        f"WalkForwardOptimizeRequest.warmup_bars default should be > 0 to avoid cold-indicator "
        f"OOS bias, got {default!r}"
    )


def test_wfo_request_omitted_warmup_bars_defaults_warm():
    # A client that omits warmup_bars still gets the warm default the route forwards to the core.
    req = WalkForwardOptimizeRequest(params=[])
    assert req.warmup_bars > 0


def test_wfo_request_explicit_warmup_bars_preserved():
    # An explicit value (incl. 0 for a deliberate cold run) is still honored, not overridden.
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
