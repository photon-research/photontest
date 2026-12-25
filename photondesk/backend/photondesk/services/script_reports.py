"""The robustness and the signal report of one saved script run, as jobs in the sweep store.

A report belongs to a run: it reads the text, data, file bindings and engine options that run kept, never the text being
edited. The last job of a run and kind is that run's answer."""
import asyncio
import logging

from photondesk.services.bars_service import price_file_changed, same_prices, script_inputs
from photondesk.services.explain_service import _json_safe

ALIVE = {'pending', 'queued', 'running'}
_jobs: set[str] = set()  # the ones this process works on; a job of an earlier process is over


class ScriptReportService:
    def __init__(self, sweeps, runs):
        self.sweeps = sweeps
        self.runs = runs

    def latest(self, run_id, kind):
        """The run's last job of this kind as the routes answer it, or None."""
        job = self.sweeps.latest_report(run_id, kind)
        if job is None:
            return None
        spec = job.sweep_spec
        status = 'interrupted' if job.status in ALIVE and job.id not in _jobs else job.status
        return {'id': job.id, 'kind': kind, 'run_id': run_id, 'status': status, 'request': spec['request'],
                'message': spec.get('message'), 'report': spec.get('report'), 'differs': spec.get('differs', []),
                'error': spec.get('error'), 'created_at': job.created_at}

    def create(self, run, kind, request):
        job = self.sweeps.create(run.session_id, {'kind': kind, 'run_id': run.id, 'request': request}, 1)
        _jobs.add(job.id)
        return job.id

    async def execute(self, job_id, run_id, kind, request, source):
        loop = asyncio.get_running_loop()
        spec = dict(self.sweeps.get(job_id).sweep_spec)

        async def save(**fields):
            if fields:
                spec.update(_json_safe(fields))
                self.sweeps.save_spec(job_id, spec)
            return self.sweeps.get(job_id).status == 'cancelled'

        def tell(**fields):  # from the report's thread, as the store belongs to this loop; true once it is cancelled
            return asyncio.run_coroutine_threadsafe(save(**fields), loop).result()

        def make(run):
            from photontest.research.robust import conclusion, robust
            from photontest.research.signal_report import signal

            inputs = script_inputs(run, **source)
            used = run.rts['data_used']
            if price_file_changed(used):
                raise ValueError(f"The price file changed after this run: {used['source']}. Run the script again to use it.")
            if kind == 'signal':
                report = signal(source['origin_path'], **inputs, **request)
            else:
                ready = []
                report = robust(source['origin_path'], **inputs, **request, say=lambda line: tell(message=line),
                                on_answer=lambda answer: (ready.append(answer), tell(report={'answers': ready, 'conclusion': conclusion(ready)})),
                                cancelled=tell)
            if same_prices(used, report['data_used']):
                return report, []
            if not report['holdout_note']:
                raise ValueError('The prices changed after this run. Run the script again.')
            return report, [f"The run reads bars up to {used['last_bar'][:10]}; this report stops on "
                            f"{report['data_used']['last_bar'][:10]}, before the days set aside."]

        status = 'failed'
        try:
            if self.sweeps.start_running_cas(job_id) == 'cancelled':
                return
            while (run := self.runs.get(run_id)).status in ALIVE and not await save():
                await asyncio.sleep(.2)  # a report may be asked for before its run is over
            if run.status != 'completed':
                raise ValueError('The run did not finish, so there is nothing to report on.')
            report, differs = await asyncio.to_thread(make, run)
            await save(report=report, differs=differs, message=None)
            status = 'completed'
        except Exception as exc:
            if not isinstance(exc, (ValueError, OSError)):
                logging.getLogger(__name__).exception('Report %s failed', job_id)
            await save(error=str(exc), message=None)
        finally:
            if not await save():
                self.sweeps.update_status(job_id, status)
            _jobs.discard(job_id)
