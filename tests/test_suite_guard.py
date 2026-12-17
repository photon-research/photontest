"""The bare-pytest guard in tests/conftest.py: a whole-suite run needs a test lane or an explicit opt-in."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import FULL_SUITE_LIMIT, full_suite_refusal

REPO = Path(__file__).resolve().parents[1]
SELFTEST = "PHOTONTEST_GUARD_SELFTEST"

if os.environ.get(SELFTEST) == "1":  # only inside the subprocess below: a fake collection bigger than the limit
    @pytest.mark.parametrize("index", range(FULL_SUITE_LIMIT + 1))
    def test_many(index: int) -> None:
        pass


def test_small_selection_lane_and_opt_in_are_untouched() -> None:
    assert full_suite_refusal(FULL_SUITE_LIMIT, {}) is None
    assert full_suite_refusal(30_000, {"PHOTONTEST_TEST_LANE": "full"}) is None
    assert full_suite_refusal(30_000, {"PHOTONTEST_ALLOW_FULL_PYTEST": "1"}) is None


def test_whole_suite_without_a_lane_is_refused() -> None:
    message = full_suite_refusal(FULL_SUITE_LIMIT + 1, {"PHOTONTEST_ALLOW_FULL_PYTEST": "0"})
    assert message is not None
    assert "photontest doctor" in message and "photontest reference check" in message
    assert "python tools/test_lane.py changed" in message and "do not override" in message


def _pytest(*args: str) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items()
           if key not in {"PHOTONTEST_TEST_LANE", "PHOTONTEST_ALLOW_FULL_PYTEST", "PYTEST_XDIST_WORKER"}}
    env[SELFTEST] = "1"
    return subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-o", "addopts=",
                           *args, "tests/test_suite_guard.py"], cwd=REPO, env=env, text=True,
                          capture_output=True, timeout=300)


def test_a_big_collection_stops_before_running_anything() -> None:
    result = _pytest()
    assert result.returncode == 4, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "tests collected: this is (nearly) the whole PhotonTest suite" in output
    assert "passed" not in output


def test_collect_only_is_not_stopped() -> None:
    result = _pytest("--collect-only")
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_big_parallel_run_stops_with_the_same_message() -> None:
    pytest.importorskip("xdist")
    result = _pytest("-n", "2")
    output = result.stdout + result.stderr
    assert result.returncode == 4, output
    assert "tests collected: this is (nearly) the whole PhotonTest suite" in output
    assert "INTERNALERROR" not in output and "passed" not in output
