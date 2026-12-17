"""Codex review of G7 (7586c7be5): one case per claim. The safety stage: Rust equals Python exactly (trade
identities, prices, shares and final equity by ==, not compare_results' 1e-6 tolerance), or the run refuses and
falls back with Python's result or error."""
import pytest

from tests.rust_core_codex_g7_cases import CASES, final_equity, run

pytest.importorskip("photon_rust_core")

# The cases Rust does not run, with their refusal. The others run on Rust through the producer plan
# (photontest/engine/rust/producer_plan.py); F3_roc/F3_macd refuse, and [PY] raises its own error. F1c (rt_ma with
# a Min(BarNum, n) count on a producer) runs on Rust since row 9 (P2-b2): [PY]'s post-process forces available bars.
# [PY] resolves every static Library item; whether a call with a Data request accepts it is [PY]'s to decide
LIBRARY_COUNT = "window:a Library count reads a Data item"
REFUSED = {
    "F3_sum": LIBRARY_COUNT, "F3_avg": LIBRARY_COUNT,
}


@pytest.mark.parametrize("name", [name for name in CASES if name != "F2_score_scalar"])
def test_codex_g7_case_matches_python_exactly(name):
    result = run(name)
    python, rust = result["python"], result["rust"]
    if python[0] == "ERR":
        assert rust[0] == "ERR" and rust[1] == python[1], (python, rust)
        return
    assert rust[2] == python[2], (python[1], rust[0], rust[1], len(python[2]), None if rust[2] is None else len(rust[2]))
    assert python[3] == rust[3], (python[3], rust[3])
    if name in REFUSED:
        assert rust[0] == "python" and REFUSED[name] in rust[1], rust[:2]
    else:
        assert rust[0] == "rust", rust[:2]


@pytest.mark.parametrize("name", ["F3_roc", "F3_macd"])
def test_library_count_refusal_precedes_python_error(name):
    from photontest.engine.rust.lower import lower

    _frame, strategies, options = CASES[name]
    program = lower(strategies, options["library"], data_definitions=options["data_definitions"], base_timeframe="1d",
                    options=options)
    assert any(LIBRARY_COUNT in refusal for refusal in program.refusals), program.refusals
