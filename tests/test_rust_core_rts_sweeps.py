"""RTS core overrides and sweep data reuse stay on the ordinary execution path."""
import pytest

from photontest.realtest_execution import run_rts
from photontest.rts_variants import execute_plan, list_numbers, prepare_sweep, run_variant


@pytest.fixture
def rts_case(tmp_path, monkeypatch):
    monkeypatch.setenv('PHOTONTEST_TRIAL_REGISTRY_PATH', str(tmp_path / 'trials.db'))
    bars = tmp_path / 'bars.csv'
    bars.write_text('Date,Symbol,Open,High,Low,Close,Volume\n'
                    '2025-01-06,AAA,100,102,99,101,10000\n'
                    '2025-01-07,AAA,102,104,101,103,10000\n'
                    '2025-01-08,AAA,104,106,103,105,10000\n')
    path = tmp_path / 'case.rts'
    path.write_text(f'Import:\n    DataSource: CSV\n    CSVFile: {bars}\n'
                    'Settings:\n    StartDate: 2025-01-06\n    EndDate: Latest\n'
                    'Parameters:\n    size: 10, 20 {x}\n'
                    'Strategy: Hold\n    Side: Long\n    Quantity: size\n'
                    '    QtyType: Shares\n    EntrySetup: BarNum = 1\n    ExitRule: 0\n')
    return path


@pytest.mark.parametrize('mode', ['test', 'optimize'])
def test_rts_engine_override_reaches_dispatch(rts_case, monkeypatch, mode):
    from photontest.engine.rust import dispatch
    seen = []
    real = dispatch.run

    def record(*args, **kwargs):
        seen.append(dict(args[3]))
        return real(*args, **kwargs)

    monkeypatch.setattr(dispatch, 'run', record)
    run_rts(rts_case, mode=mode, engine_options={'core': 'rust'})
    assert seen and all(o['core'] == 'rust' for o in seen)


def test_rts_invalid_core_uses_existing_validation(rts_case):
    with pytest.raises(ValueError, match='core'):
        run_rts(rts_case, engine_options={'core': 'typo'})


@pytest.mark.parametrize('fallback', [False, True])
def test_optimize_retains_actual_core_and_fallback(rts_case, monkeypatch, fallback):
    from photontest.engine.rust import dispatch
    if fallback:
        def unsupported(*args, **kwargs):
            raise dispatch.RustUnsupported('sample fallback reason')
        monkeypatch.setattr(dispatch, '_run_rust', unsupported)
    result = run_rts(rts_case, mode='optimize', engine_options={'core': 'rust'})
    assert result.results == []  # Full trial results are still not retained.
    assert result.core_path == ('python' if fallback else 'rust')
    assert result.core_fallback == ({'requested': 'rust', 'reason': 'sample fallback reason'} if fallback else None)


def test_scan_reports_its_python_evaluator_for_requested_rust(rts_case):
    rts_case.write_text(rts_case.read_text() + '\nScan:\n    Value: C\n')
    result = run_rts(rts_case, mode='scan', engine_options={'core': 'rust'})
    assert result.core_path == 'python'
    assert result.core_fallback['requested'] == 'rust'
    assert 'Scan' in result.core_fallback['reason']


def test_sweep_jobs_carry_engine_override(rts_case):
    name = next(r['name'] for r in list_numbers(rts_case) if r['name'].startswith('size@'))
    options = {'core': 'rust'}
    plan = prepare_sweep(rts_case, [name], values=[10, 20], engine_options=options)
    assert all(j['engine_options'] == options for j in plan['jobs'])
    row = run_variant(plan['jobs'][0])
    assert row['status'] == 'completed', row
    assert row['core_path'] == 'rust'


@pytest.mark.parametrize('core', ['python', 'rust'])
def test_sweep_loads_unchanged_bindings_once_and_matches_individual_runs(rts_case, monkeypatch, core):
    from photontest.app_services.adapters import photontest_adapter as adapter
    name = next(r['name'] for r in list_numbers(rts_case) if r['name'].startswith('size@'))
    plan = prepare_sweep(rts_case, [name], values=[10, 20, 30], engine_options={'core': core})
    expected = [run_variant(job) for job in plan['jobs']]
    calls = []
    real = adapter.load_data

    def counted(spec, *args, **kwargs):
        calls.append(spec)
        return real(spec, *args, **kwargs)

    monkeypatch.setattr(adapter, 'load_data', counted)
    actual = execute_plan(plan)
    assert len(calls) == 1
    assert len(actual['variants']) == len(expected)
    assert all(
        {k: v for k, v in a.items() if k != 'duration_ms'} ==
        {k: v for k, v in b.items() if k not in {'duration_ms', 'result_model', 'refused_entries'}}
        for a, b in zip(actual['variants'], expected)
    )


def test_sweep_changing_load_inputs_keeps_per_variant_loading(rts_case, monkeypatch):
    from photontest.app_services.adapters import photontest_adapter as adapter
    name = next(r['name'] for r in list_numbers(rts_case) if r['name'].startswith('size@'))
    plan = prepare_sweep(rts_case, [name], values=[10, 20])
    plan['jobs'][1]['engine_options'] = {'symbols_include': ['OTHER']}
    calls = []
    real = adapter.load_data

    def counted(spec, *args, **kwargs):
        calls.append(spec)
        return real(spec, *args, **kwargs)

    monkeypatch.setattr(adapter, 'load_data', counted)
    rows = execute_plan(plan)['variants']
    assert len(calls) == 2
    assert rows[0]['status'] == 'completed'
    assert rows[1]['status'] == 'failed'


def test_shared_frame_reaches_spawned_workers(rts_case, monkeypatch):
    from photontest.app_services.adapters import photontest_adapter as adapter
    name = next(r['name'] for r in list_numbers(rts_case) if r['name'].startswith('size@'))
    plan = prepare_sweep(rts_case, [name], values=[10, 20, 30, 40], workers=2,
                         engine_options={'core': 'rust'})
    calls = []
    real = adapter.load_data

    def counted(spec, *args, **kwargs):
        calls.append(spec)
        return real(spec, *args, **kwargs)

    monkeypatch.setattr(adapter, 'load_data', counted)
    rows = execute_plan(plan)['variants']
    assert len(calls) == 1
    assert len(rows) == 4
    assert all(row['status'] == 'completed' and row['core_path'] == 'rust' for row in rows), rows
    assert [row['trades'][0]['shares'] for row in rows] == [10, 20, 30, 40]


def test_shared_data_funding_is_bound_independently_for_each_variant(rts_case):
    text = rts_case.read_text().replace('    EndDate: Latest', '    EndDate: Latest\n    Funding: size / 100')
    rts_case.write_text(text)
    name = next(r['name'] for r in list_numbers(rts_case) if r['name'].startswith('size@'))
    plan = prepare_sweep(rts_case, [name], values=[10, 20], engine_options={'core': 'rust'})
    expected = [run_variant(job) for job in plan['jobs']]
    rows = execute_plan(plan)['variants']
    assert [r['status'] for r in rows] == ['completed', 'completed'], rows
    assert [r['trades'] for r in rows] == [r['trades'] for r in expected]
    assert [r['equity'] for r in rows] == [r['equity'] for r in expected]


def test_cancelled_sweep_does_not_load_data(rts_case, monkeypatch):
    from photontest.app_services.adapters import photontest_adapter as adapter
    name = next(r['name'] for r in list_numbers(rts_case) if r['name'].startswith('size@'))
    plan = prepare_sweep(rts_case, [name], values=[10, 20])
    monkeypatch.setattr(adapter, 'load_data', lambda *_: pytest.fail('cancelled sweep loaded data'))
    assert execute_plan(plan, cancelled=lambda: True)['variants'] == []


def test_sweep_does_not_retain_consumed_full_models(rts_case, monkeypatch):
    import weakref
    import photontest.rts_variants as variants
    name = next(r['name'] for r in list_numbers(rts_case) if r['name'].startswith('size@'))
    plan = prepare_sweep(rts_case, [name], values=[10, 20, 30])
    models = []
    consumed = []

    class Model(dict):
        pass

    def variant(job, **kwargs):
        if len(models) >= 2:
            assert models[-2]() is None, 'consumed full model was retained'
        model = Model()
        models.append(weakref.ref(model))
        return {'variant_id': job['variant_id'], 'numbers': job['numbers'], 'status': 'completed',
                'metrics': {}, 'equity': {'dates': [], 'values': []}, 'result_model': model}

    monkeypatch.setattr(variants, '_shared_sweep_data', lambda jobs: None)
    monkeypatch.setattr(variants, 'register_trials', lambda *args: {})
    monkeypatch.setattr(variants, 'run_variant', variant)
    result = execute_plan(plan, on_result=lambda row: consumed.append('result_model' in row))
    assert consumed == [True] * 3
    assert all('result_model' not in row for row in result['variants'])


def test_rts_orders_requested_rust_reaches_fallback_dispatch(rts_case, tmp_path, monkeypatch):
    import photontest.realtest_execution as execution
    from photontest.engine.rust import dispatch
    seen = []

    class ReachedOrders(Exception):
        pass

    def probe(config, manifest, data, *, engine_option_overrides=None):
        seen.append(engine_option_overrides)
        assert 'orders' in dispatch._refusal([], engine_option_overrides or {})
        raise ReachedOrders

    monkeypatch.setattr(execution, '_run_photon', probe)
    with pytest.raises(ReachedOrders):
        run_rts(rts_case, mode='orders', output_dir=tmp_path / 'out', engine_options={'core': 'rust'})
    assert seen == [{'core': 'rust'}]
