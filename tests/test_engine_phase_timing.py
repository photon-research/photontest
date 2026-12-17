from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.phase_timing import PhaseTimingRecorder
import photontest.engine.phase_timing as phase_timing_module


def test_phase_timing_recorder_falls_back_when_atomic_replace_is_blocked(
    monkeypatch, tmp_path
):
    original_replace = Path.replace

    def blocked_replace(self, target):
        if str(self).endswith(".tmp"):
            raise PermissionError("simulated synced-folder replace lock")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", blocked_replace)

    timing_path = tmp_path / "phase_timing.json"
    recorder = PhaseTimingRecorder(timing_path)
    recorder.checkpoint("prepared")
    recorder.finish("completed")

    payload = json.loads(timing_path.read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert payload["records"][0]["phase"] == "prepared"
    assert not timing_path.with_name("phase_timing.json.tmp").exists()


def test_phase_timing_recorder_writes_aggregate_payload(tmp_path):
    timing_path = tmp_path / "phase_timing.json"
    recorder = PhaseTimingRecorder(timing_path)

    recorder.aggregate("sim.allocate", 0.25, bar_index=1)
    recorder.aggregate("sim.allocate", 0.50, bar_index=2)
    recorder.aggregate("sim.fill", 0.10)
    recorder.finish("completed")

    payload = json.loads(timing_path.read_text(encoding="utf-8"))
    assert payload["aggregates"]["sim.allocate"]["count"] == 2
    assert payload["aggregates"]["sim.allocate"]["elapsed_sec"] == 0.75
    assert payload["aggregates"]["sim.allocate"]["max_elapsed_sec"] == 0.5
    assert payload["aggregates"]["sim.allocate"]["metadata"] == {"bar_index": 2}
    assert payload["aggregates"]["sim.fill"]["count"] == 1


def test_phase_timing_recorder_final_flush_policy_defers_writes_until_finish(tmp_path):
    timing_path = tmp_path / "phase_timing.json"
    recorder = PhaseTimingRecorder(timing_path, flush_policy="final")

    assert not timing_path.exists()

    recorder.checkpoint("prepared")
    recorder.aggregate("sim.allocate", 0.25)

    assert not timing_path.exists()

    recorder.finish("completed")

    payload = json.loads(timing_path.read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert payload["records"][0]["phase"] == "prepared"
    assert payload["aggregates"]["sim.allocate"]["elapsed_sec"] == 0.25


def test_incremental_checkpoints_keep_progress_and_flush_terminal_result(monkeypatch, tmp_path):
    now = [0.0]
    monkeypatch.setattr(phase_timing_module.time, "perf_counter", lambda: now[0])
    timing_path = tmp_path / "phase_timing.json"
    recorder = PhaseTimingRecorder(timing_path)
    assert json.loads(timing_path.read_text())["status"] == "running"

    for index in range(100):
        now[0] = index / 100.0
        recorder.checkpoint("bar", bar_index=index)
    assert json.loads(timing_path.read_text())["records"] == []

    now[0] = 5.0
    recorder.checkpoint("bar", bar_index=100)
    progress = json.loads(timing_path.read_text())
    assert progress["status"] == "running"
    assert len(progress["records"]) == 101

    now[0] = 5.1
    recorder.checkpoint("bar", bar_index=101)
    recorder.finish("completed")
    final = json.loads(timing_path.read_text())
    assert final["status"] == "completed"
    assert len(final["records"]) == 102




def test_phase_timing_recorder_rolls_up_release_path_counters(tmp_path):
    timing_path = tmp_path / "phase_timing.json"
    recorder = PhaseTimingRecorder(timing_path)

    recorder.aggregate(
        "sim.allocate_entries_realtest",
        0.25,
        allocator_fallback_count=2,
        non_vectorized_path_count=1,
    )
    recorder.aggregate(
        "sim.allocator_materialization_retry",
        0.1,
        retry_pass=2,
        retry_pass_count=1,
    )
    recorder.finish()

    payload = json.loads(timing_path.read_text(encoding="utf-8"))
    allocate = payload["aggregates"]["sim.allocate_entries_realtest"]
    retry = payload["aggregates"]["sim.allocator_materialization_retry"]
    assert allocate["metadata_sums"]["allocator_fallback_count"] == 2.0
    assert allocate["metadata_sums"]["non_vectorized_path_count"] == 1.0
    assert retry["metadata_sums"]["retry_pass_count"] == 1.0




def test_phase_timing_recorder_disabled_aggregate_is_noop(tmp_path):
    recorder = PhaseTimingRecorder(None)

    recorder.aggregate("sim.allocate", 1.0)
    recorder.finish("completed")

    assert recorder.aggregates == {}


def test_run_simulation_writes_subphase_aggregates(tmp_path):
    d, n = 4, 1
    prices = np.full((d, n), 10.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool)
    entry[1, 0] = True
    mats = {
        "O": prices,
        "H": prices,
        "L": prices,
        "C": prices,
        "is_in_universe": np.ones((d, n), dtype=bool),
        "entry": entry,
    }

    class _S:
        name = "s"
        side = "long"
        max_positions = 1
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    recorder = PhaseTimingRecorder(tmp_path / "phase_timing.json")
    portfolio = compile_portfolio(
        [_S()],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100.0,
    )
    run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            "simulation_subphase_timing": True,
            "_phase_timing_aggregate": recorder.aggregate,
            "_phase_timing_checkpoint": recorder.checkpoint,
        },
    )
    recorder.finish("completed")

    payload = json.loads((tmp_path / "phase_timing.json").read_text(encoding="utf-8"))
    assert payload["aggregates"]["sim.bar_loop"]["count"] >= 1
    assert payload["aggregates"]["sim.bar_prelude"]["count"] >= 1
    assert payload["aggregates"]["sim.allocation_prepare"]["count"] >= 1
    assert payload["aggregates"]["sim.allocator_main"]["count"] >= 1
    assert payload["aggregates"]["sim.post_allocation_updates"]["count"] >= 1
    assert payload["aggregates"]["sim.end_of_bar_accounting"]["count"] >= 1
