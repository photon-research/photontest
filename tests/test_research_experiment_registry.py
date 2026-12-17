from photontest.research.experiment_registry import (
    diff_experiments, experiment_hash, leaderboard, record_experiment,
)


class _DictStore:
    def __init__(self):
        self.rows = {}

    def upsert(self, key, row):
        self.rows[key] = {**row, "dedupe_key": key}

    def all(self):
        return list(self.rows.values())

    def get(self, experiment_id):
        return next((row for row in self.rows.values() if row["id"] == experiment_id), None)


def test_dedupe_idempotent():
    store = _DictStore()
    first = record_experiment(
        store, strategy_hash="h1", config={"x": 1},
        is_metrics={"sharpe": 1.0}, oos_metrics={"sharpe": 0.8},
        data_fingerprint="d1", dsr=0.9, pbo=0.1,
    )
    second = record_experiment(
        store, strategy_hash="h1", config={"x": 1},
        is_metrics={"sharpe": 1.0}, oos_metrics={"sharpe": 0.8},
        data_fingerprint="d1", dsr=0.9, pbo=0.1,
    )
    assert first == second and len(store.all()) == 1


def test_leaderboard_sort_by_dsr_with_is_oos_pairs():
    store = _DictStore()
    record_experiment(
        store, strategy_hash="h", config={"x": 1}, is_metrics={"sharpe": 1.2},
        oos_metrics={"sharpe": 0.9}, data_fingerprint="d", dsr=0.95, pbo=0.05,
    )
    record_experiment(
        store, strategy_hash="h", config={"x": 2}, is_metrics={"sharpe": 1.5},
        oos_metrics={"sharpe": 0.4}, data_fingerprint="d", dsr=0.40, pbo=0.55,
    )
    rows = leaderboard(store, sort_by="dsr")
    assert rows[0]["dsr"] == 0.95
    assert rows[0]["metrics"]["sharpe"] == {"full": None, "is": 1.2, "oos": 0.9}


def test_diff_reports_config_and_metric_deltas():
    store = _DictStore()
    first = record_experiment(
        store, strategy_hash="h", config={"x": 1}, is_metrics={"sharpe": 1.0},
        oos_metrics={"sharpe": 0.8}, data_fingerprint="d",
    )
    second = record_experiment(
        store, strategy_hash="h", config={"x": 2}, is_metrics={"sharpe": 1.4},
        oos_metrics={"sharpe": 0.6}, data_fingerprint="d",
    )
    result = diff_experiments(store, first, second)
    assert result["config"]["x"] == {"a": 1, "b": 2}
    assert round(result["metrics"]["sharpe_oos"]["delta"], 4) == -0.2
