"""RTS analyses persisted in the existing sweep and child-run tables."""
import asyncio
import json
import logging
import threading
import time

from photondesk.services.sweep_service import _publish_sweep_event


class ScriptSweepService:
    def __init__(self, sweeps, runs, run_manager):
        self.sweeps = sweeps
        self.runs = runs
        self.run_manager = run_manager

    def create(self, session_id, plan, request):
        # The written values of the swept numbers, so views can mark them later.
        written = {row['name']: row['value'] for row in plan.get('numbers', []) if row['name'] in plan.get('selected', [])}
        return self.sweeps.create(session_id, {"kind": plan['kind'], **request, **({'written': written} if written else {})},
                                  len(plan['jobs']))

    def detail(self, session_id, sweep_id):
        sweep = self.sweeps.get(sweep_id)
        if not sweep or sweep.session_id != session_id or sweep.sweep_spec.get('kind') not in {'script', 'alone'}:
            return None
        runs = self.runs.list_runs_for_sweep(sweep_id)
        return {'sweep': sweep.model_dump(), 'runs': [run.model_dump() for run in runs],
                'analysis': sweep.sweep_spec.get('analysis')}

    async def execute(self, sweep_id, session_id, plan, origin='gui'):
        from photontest.rts_variants import execute_plan

        if self.sweeps.start_running_cas(sweep_id) == 'cancelled':
            return
        loop = asyncio.get_running_loop()
        stopped = threading.Event()
        best = {'val': None, 'run_id': None}
        run_ids = {}
        _publish_sweep_event(sweep_id, {'type': 'sweep_started', 'sweep_id': sweep_id, 'total_runs': len(plan['jobs'])})
        for i, job in enumerate(plan['jobs']):
            run = self.runs.create_run(session_id, {'script_numbers': job.get('numbers', {}), 'unit': job.get('unit')},
                None, sweep_id=sweep_id,
                source={'source_text': job.get('source_text', job['execution_text']), 'source_format': 'rts', 'source_kind': 'agent' if origin == 'agent' else 'session'},
                kind='rts_test')
            run_ids[job['variant_id']] = (run.id, i)
            _publish_sweep_event(sweep_id, {'type': 'run_started', 'sweep_id': sweep_id,
                'run_id': run.id, 'run_index': i, 'total_runs': len(plan['jobs']), 'params': job.get('numbers', {})})

        async def record(row):
            sweep = self.sweeps.get(sweep_id)
            if sweep.status == 'cancelled':
                stopped.set()
                return
            run_id, index = run_ids[row['variant_id']]
            job = plan['jobs'][index]
            row['run_id'] = run_id
            if row['status'] == 'completed':
                from photontest.app_services.domain.models import ResultModel
                from photondesk.services.run_manager import RunLimitError
                try:
                    model = ResultModel.from_dict(row['result_model'])
                    model.run_id = run_id
                    self.run_manager._persist_result_model(run_id, None, None, model, [],
                        time.monotonic() - row['duration_ms'] / 1000, [],
                        rts={'kind': 'rts_test', 'files': [], 'data_used': row['data_used'],
                             'resolved_source_sha256': row['resolved_source_sha256'],
                             'engine_options': job.get('engine_options') or {},
                             **{key: row[key] for key in ('core_path', 'core_fallback') if key in row}})
                except RunLimitError as exc:
                    row.update(status='failed', error=str(exc))
            if row['status'] == 'completed':
                self.sweeps.increment_completed(sweep_id)
                value = row['metrics'].get('Sharpe')
                if isinstance(value, (int, float)) and (best['val'] is None or value > best['val']):
                    best.update(val=value, run_id=run_id)
            else:
                self.runs.fail_run(run_id, row['error'], duration_ms=row['duration_ms'], logs=[])
                self.sweeps.increment_failed(sweep_id)
            _publish_sweep_event(sweep_id, {'type': 'run_' + row['status'], 'sweep_id': sweep_id,
                'run_id': run_id, 'run_index': index, 'total_runs': len(plan['jobs']),
                'params': row.get('numbers', {}), 'metrics': row.get('metrics'), 'error': row.get('error')})

        def on_result(row):
            asyncio.run_coroutine_threadsafe(record(row), loop).result()

        try:
            result = await asyncio.to_thread(execute_plan, plan, on_result=on_result, cancelled=stopped.is_set)
            sweep = self.sweeps.get(sweep_id)
            spec = {**sweep.sweep_spec, 'analysis': result}
            self.run_manager._check_result_budget({'analysis': result})
            self.sweeps._conn.execute('UPDATE sweeps SET sweep_spec = ? WHERE id = ?', (json.dumps(spec), sweep_id))
            self.sweeps._conn.commit()
            status = 'partial' if sweep.failed_runs and sweep.completed_runs else 'failed' if sweep.failed_runs else 'completed'
            if result.get('error'):
                status = 'failed'
            if sweep.status == 'cancelled':
                status = 'cancelled'
            if best['run_id']:
                self.sweeps.set_best_run(sweep_id, best['run_id'])
            self.sweeps.update_status(sweep_id, status)
        except Exception as exc:
            logging.getLogger(__name__).exception('Script analysis %s failed', sweep_id)
            for run in self.runs.list_runs_for_sweep(sweep_id):
                if run.status in {'pending', 'queued', 'running'}:
                    self.runs.fail_run(run.id, str(exc), duration_ms=0, logs=[])
                    self.sweeps.increment_failed(sweep_id)
            status = self.sweeps.get(sweep_id).status
            if status != 'cancelled':
                status = 'failed'
                self.sweeps.update_status(sweep_id, status)
        _publish_sweep_event(sweep_id, {'type': 'sweep_completed', 'sweep_id': sweep_id,
            'status': status, 'best_run_id': best['run_id']})
