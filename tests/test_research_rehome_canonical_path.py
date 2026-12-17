"""After the rehome the canonical path photontest.research.* is the source for mcp/agent symbols."""


def test_canonical_paths_for_mcp_agent_symbols():
    from photontest.research.calibration import calibrate_slippage
    from photontest.research.portfolio_adapter import (
        optimize_portfolio, serialize_optimize_result, validate_param_space,
        serialize_wfo_result, walk_forward_optimize_portfolio,
    )
    assert callable(calibrate_slippage) and callable(optimize_portfolio)
    assert callable(serialize_wfo_result) and callable(walk_forward_optimize_portfolio)
