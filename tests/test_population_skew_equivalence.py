"""Pin `population_skew` to SciPy's values, and keep SciPy off the import path.

`scipy.stats` cost about 3.07 s of the 8.94 s `import photontest`, for one `skew`
call. The local implementation must be numerically equivalent, not approximate, so
SciPy stays available as a test oracle while no longer being imported at module level
(PERF-B1/PERF-B2).
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from photontest.metrics.risk_metrics import population_skew

scipy_stats = pytest.importorskip("scipy.stats", reason="SciPy is the equivalence oracle")


@pytest.mark.parametrize(
    "values",
    [
        [0.01, -0.02, 0.03, 0.005, -0.001],
        [0.1, 0.1, 0.2, -0.5, 0.3, 0.05, -0.15],
        [-0.5, -0.4, -0.3, -0.2, -0.1],
        [1e-8, -1e-8, 2e-8, -3e-8],
        [100.0, -50.0, 25.0, 0.0, 7.5],
        list(np.linspace(-0.2, 0.4, 50)),
        [0.0, 0.0, 0.0, 1.0],
    ],
    ids=["mixed", "fat_tail", "all_negative", "tiny", "large", "linspace", "one_outlier"],
)
def test_matches_scipy_defaults(values: list[float]) -> None:
    assert population_skew(values) == pytest.approx(
        float(scipy_stats.skew(np.asarray(values, dtype=float))), rel=1e-12, abs=1e-15
    )


def test_constant_sample_matches_scipy() -> None:
    constant = [0.25, 0.25, 0.25, 0.25]
    ours = population_skew(constant)
    theirs = float(scipy_stats.skew(np.asarray(constant, dtype=float)))
    # SciPy may warn here; the contract is that we agree on the value.
    assert ours == pytest.approx(theirs, abs=1e-12) or (np.isnan(theirs) and ours == 0.0)


def test_empty_is_nan_not_an_exception() -> None:
    assert np.isnan(population_skew([]))


def test_random_samples_match_scipy() -> None:
    rng = np.random.default_rng(20260725)
    for _ in range(25):
        sample = rng.normal(0.001, 0.02, size=rng.integers(3, 400))
        assert population_skew(sample) == pytest.approx(
            float(scipy_stats.skew(sample)), rel=1e-11, abs=1e-14
        )


def test_importing_photontest_does_not_import_scipy_stats() -> None:
    """The regression guard. A future module-level `from scipy import stats` re-adds
    roughly 3 s to every import, so this asserts the absence directly."""
    code = (
        "import sys; import photontest; "
        "mods = [m for m in sys.modules if m.startswith('scipy.stats')]; "
        "print('LEAKED' if mods else 'CLEAN')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert completed.returncode == 0, completed.stderr
    assert "CLEAN" in completed.stdout, f"scipy.stats imported by photontest: {completed.stdout}"
