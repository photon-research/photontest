import pytest

from photontest.research.provenance import (
    build_research_provenance, finalize_research_provenance, identity,
)


def test_research_provenance_is_stable_and_complete():
    controls = {
        "method": "grid", "seed": 7, "objective": "Sharpe",
        "direction": "max", "search_space": {"lookback": [10, 20]},
        "constraints": {"max_trials": 10},
        "windows": {"train": ["2020-01-01", "2022-12-31"]},
        "cost_model_identity": "cost-hash",
    }
    candidates = [{"lookback": 10}, {"lookback": 20}]
    first = build_research_provenance(
        kind="optimization", source={"data": "x"}, controls=controls,
        candidates=candidates, selected=candidates[1], result={"objective": 1.2},
    )
    second = build_research_provenance(
        kind="optimization", source={"data": "x"}, controls=controls,
        candidates=candidates, selected=candidates[1], result={"objective": 1.2},
    )
    assert first == second
    assert first["candidate_count"] == 2
    assert first["selected"] == {"lookback": 20}
    assert first["provenance_sha256"] == identity(
        {k: v for k, v in first.items() if k != "provenance_sha256"}
    )


def test_research_provenance_rejects_incomplete_controls():
    with pytest.raises(ValueError, match="seed"):
        build_research_provenance(kind="optimization", source={}, controls={"method": "grid"})


def test_finalize_preserves_controls_and_adds_result_identity():
    pending = build_research_provenance(
        kind="monte_carlo", source={"run": "r"}, controls={"method": "shuffle", "seed": 1}
    )
    final = finalize_research_provenance(pending, {"p50": 1.0})
    assert final["controls"] == pending["controls"]
    assert final["result_identity_sha256"]
    assert final["provenance_sha256"] != pending["provenance_sha256"]
