from photontest.research.sensitivity import plateau_score, sensitivity_surface
from photontest.research.optimizer import OptimizeResult, Trial


def _result(grid):
    trials = [Trial(i, {"a": a, "b": b}, objective, {}, "ok")
              for i, ((a, b), objective) in enumerate(grid.items())]
    return OptimizeResult(best=max(trials, key=lambda t: t.objective),
                          trials=trials, n_trials=len(trials), direction="max",
                          method="grid", seed=0)


def _result1d(grid):
    trials = [Trial(i, {"a": a}, objective, {}, "ok")
              for i, ((a,), objective) in enumerate(grid.items())]
    return OptimizeResult(best=max(trials, key=lambda t: t.objective),
                          trials=trials, n_trials=len(trials), direction="max",
                          method="grid", seed=0)


def test_2d_heatmap_shape():
    grid = {(a, b): a + b for a in (1, 2, 3) for b in (10, 20)}
    surface = sensitivity_surface(_result(grid), objective_key="objective", params=["a", "b"])
    assert surface.axes["a"] == [1, 2, 3] and surface.axes["b"] == [10, 20]
    assert len(surface.grid) == 3 and len(surface.grid[0]) == 2


def test_plateau_high_on_flat_low_on_spike():
    flat = {(a,): 1.0 for a in range(11)}
    spike = {(a,): (100.0 if a == 5 else 0.0) for a in range(11)}
    flat_surface = sensitivity_surface(_result1d(flat), objective_key="objective", params=["a"])
    spike_surface = sensitivity_surface(_result1d(spike), objective_key="objective", params=["a"])
    assert plateau_score(flat_surface, best_config={"a": 5}, neighborhood=1) > 0.9
    assert plateau_score(spike_surface, best_config={"a": 5}, neighborhood=1) < 0.2
    assert spike_surface.fragile is True
