"""Review P2-3b: preserve research annotations and honest MC presentation."""
import numpy as np
import pytest

from photondesk.db import get_connection, init_db
from photondesk.models import SessionCreate
from photondesk.services.comparison_store import ComparisonStore
from photondesk.services.monte_carlo import _core_result_to_schema, _original_rank
from photondesk.services.run_store import RunStore
from photondesk.services.session_store import SessionStore


@pytest.mark.parametrize('annotation', ['label', 'notes', 'tags', 'comparison'])
def test_reclaim_preserves_annotated_runs(tmp_path, annotation):
    db = tmp_path / 'runs.sqlite'
    init_db(db)
    conn = get_connection(db)
    try:
        session = SessionStore(conn).create(SessionCreate(name='research'))
        store = RunStore(conn)
        protected = store.create_run(session.id, {}, 'demo_etf')
        disposable = store.create_run(session.id, {}, 'demo_etf')
        store.complete_run(protected.id, {}, {'dates': []}, [], 1)
        store.complete_run(disposable.id, {}, {'dates': []}, [], 1)
        if annotation in {'label', 'notes'}:
            store.set_run_label(protected.id, label='baseline' if annotation == 'label' else None,
                                notes='keep this evidence' if annotation == 'notes' else None)
        elif annotation == 'tags':
            store.set_run_tags(protected.id, ['candidate'])
        else:
            ComparisonStore(conn).create('reference', {'runs': [{'runId': protected.id}]}, session.id)
        preview = store.reclaim_terminal_runs(keep_latest=0, dry_run=True)
        assert preview['reclaimable_runs'] == 1
        assert store.get(protected.id) is not None
        result = store.reclaim_terminal_runs(keep_latest=0)
        assert result['reclaimed_runs'] == 1
        assert store.get(protected.id) is not None
        assert store.get(disposable.id) is None
    finally:
        conn.close()


def test_local_run_error_keeps_path_but_redacts_secret():
    from photondesk.services.run_manager import _public_run_error
    code, message = _public_run_error(FileNotFoundError('/home/user/research/input.csv token=private123'), 'run1')
    assert code == 'PHOTONDESK_IO_ERROR'
    assert '/home/user/research/input.csv' in message
    assert 'private123' not in message
    assert '[redacted]' in message


def test_monte_carlo_ties_use_midrank():
    assert _original_rank(2.0, np.array([1., 2., 2., 3.]))['percentile'] == 50
    assert _original_rank(2.0, np.array([2., 2., 2.]))['percentile'] == 50


@pytest.mark.parametrize('method', ['shuffle', 'bootstrap'])
def test_shuffle_omits_invariant_final_return_rank(method):
    from photontest.research.monte_carlo import monte_carlo_trades
    result = monte_carlo_trades([0.1, -0.05, 0.03], method=method, n_sims=20, seed=0)
    schema = _core_result_to_schema(result, 100., [100., 110., 105., 108.])
    assert 'max_dd' in schema['original_rank']
    assert ('final_return' in schema['original_rank']) is (method != 'shuffle')
    assert 'final_return' in schema['summary_stats']
