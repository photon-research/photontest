"""MCP script analyses: use Desk when available, otherwise the same core API.

Answers stay small: one compact row per variant or unit (its metrics and a run_id),
paged with offset/limit. Full trades and equity live in each variant's stored run
(get_rts_run, get_run_trades, get_run_equity_series).
"""
from pathlib import Path
import contextlib
import time
from urllib.error import HTTPError
from urllib.parse import quote

from photontest_mcp.script_tools import check_script_names, script_path

SCRIPT_PATH_PROPERTY = {'type': 'string', 'description': 'An .rts script path inside the data roots, '
                        'e.g. /abs/root/trend.rts (with source_text it only anchors relative paths)'}
DATA_PROPERTY = {
    'type': ['string', 'object'],
    'description': 'Data for a script without its own DataFile or Import: a CSV or parquet path inside the data '
                   'roots (e.g. /abs/root/bars.csv with date,symbol,open,high,low,close,volume columns), '
                   'yahoo:SPY,QQQ for free daily prices (downloaded once and saved) or '
                   '{"kind": "csv"|"parquet"|"flexdata", "path": ..., "symbols": [...]}. Omit to use the '
                   "script's own data or the default data."}
PROPERTIES = {
    'path': SCRIPT_PATH_PROPERTY,
    'source_text': {'type': 'string', 'description': 'Optional script text to use instead of the file at path'},
    'data': DATA_PROPERTY,
    'session_id': {'type': 'string', 'description': 'A Desk RTS session id instead of path (needs Desk running)'},
    'workers': {'type': 'integer', 'minimum': 1, 'maximum': 4, 'default': 1,
                'description': 'Processes to run variants in parallel'},
    'engine_options': {'type': 'object', 'description': 'Engine option overrides, e.g. {"core": "python"}; '
                       'core is rust (default) or python'},
    'wait': {'type': 'boolean', 'default': True, 'description': 'Desk only: wait for the job to finish'},
    'wait_s': {'type': 'number', 'minimum': 0, 'maximum': 600, 'default': 600,
               'description': 'Desk only: longest wait in seconds'},
    'offset': {'type': 'integer', 'minimum': 0, 'default': 0, 'description': 'First row of the page'},
    'limit': {'type': 'integer', 'minimum': 1, 'maximum': 200, 'default': 50, 'description': 'Rows per page'},
}
_PAGED = {'offset', 'limit'}
DEFINITIONS = [
    {'name': 'list_numbers', 'description': 'List the numbers written in an RTS script, each with a stable name '
     '(like fast@9:11: item, line and column) to use in sweep_script.',
     'parameters': {'type': 'object', 'properties': {k: PROPERTIES[k] for k in ('path', 'source_text', 'session_id')}}},
    {'name': 'sweep_script', 'description': 'Run variants of the numbers in a script (up to four workers) and '
     'record the honest trial count. Returns one row per variant (numbers, status, key metrics, run_id), paged '
     'with offset/limit, the best variant by best_by (default Sharpe), plus number curves and a 2-D grid as '
     'variant ids. Read a variant\'s trades or equity '
     'with get_rts_run(run_id). Uses Desk when running.',
     'parameters': {'type': 'object', 'properties': {**PROPERTIES,
         'numbers': {'type': 'array', 'items': {'type': 'string'},
                     'description': 'Names from list_numbers to vary, e.g. ["fast@9:11"]; default all'},
         'mode': {'type': 'string', 'enum': ['list', 'pct', 'random'], 'default': 'list',
                  'description': 'list: every combination of values; pct: n evenly spaced values within +/-pct% '
                                 'of each number; random: n random draws'},
         'values': {'type': ['object', 'array'], 'description': 'list mode: {"fast@9:11": [10, 20, 30]}; '
                    'a bare list when one number is selected'},
         'pct': {'type': 'number', 'minimum': 0, 'default': 10, 'description': 'pct/random mode: range in percent'},
         'n': {'type': 'integer', 'minimum': 1, 'maximum': 10000, 'default': 5,
               'description': 'pct mode: values per number; random mode: number of draws'},
         'seed': {'type': 'integer', 'default': 0, 'description': 'random mode: seed'},
         'best_by': {'type': 'string', 'default': 'Sharpe',
                     'description': 'Metric that names the best variant, e.g. Sharpe (default, as Desk), CAGR '
                                    'or MaxDD; higher wins unless the metric is better lower (MaxDD)'}}}},
    {'name': 'alone_runs', 'description': 'Run each strategy and StatsGroup alone with its own caps and list the '
     'trades the full book missed (paged with offset/limit) and why. With one strategy and no StatsGroups there '
     'is nothing to compare: the answer says so. Uses Desk when running.',
     'parameters': {'type': 'object', 'properties': {**PROPERTIES,
         'portfolio_run_id': {'type': 'string', 'description': 'Desk only: an existing full-book run to compare'}}}},
]
_REPORT_PROPERTIES = {
    **{key: PROPERTIES[key] for key in ('path', 'source_text', 'data', 'engine_options', 'wait', 'wait_s')},
    'bindings': {'type': 'object', 'description': 'Files for names the script uses: {"source path": "local path inside the data roots"}'},
    'run_id': {'type': 'string', 'description': 'Desk only: a script Test instead of path; the report uses what that run kept. '
               'Also the way to ask for a report that was still running'}}
DEFINITIONS += [
    {'name': 'robustness_report', 'description': 'Questions about one result: nearby settings, its numbers chosen anew each year by the past, higher costs, '
     'another day of the month or week, without the best trades, the same holdings some days later, resampled days, market exposure, how much money fits. conclusion has one line per question: fine, look closer or no answer, and why. Each answer has numbers, how it was made and look_closer (the reasons or null); there is '
     'no grade. Up to about 60 short runs; nearby settings and other days count as tries. With Desk running, wait=false returns at once with run_id: '
     'call again with that run_id for the answers so far.',
     'parameters': {'type': 'object', 'properties': {**_REPORT_PROPERTIES, 'workers': {**PROPERTIES['workers'], 'default': 2},
         'benchmark': {'type': 'string', 'description': "A symbol of the script's data (default: the script's own Benchmark, else SPY)"},
         'vary': {'type': 'array', 'items': {'type': 'string'},
                  'description': 'Numbers to move (list_numbers or Parameter names) instead of the lengths and limits found'},
         'copies': {'type': 'integer', 'minimum': 1, 'maximum': 1000, 'default': 50, 'description': 'Nearby settings to run at most'}}}},
    {'name': 'signal_report', 'description': "What prices did after a script's formula: rank groups for a number (SetupScore), an event "
     'comparison for a condition (EntrySetup), with errors that allow for overlapping outcomes, the cost, each year and what was '
     'missing. Refuses a formula that reads later bars. With Desk running, wait=false returns at once with run_id.',
     'parameters': {'type': 'object', 'properties': {**_REPORT_PROPERTIES,
         'item': {'type': 'string', 'description': 'A Data or Library item, or STRATEGY.SetupScore or STRATEGY.EntrySetup (default: '
                  'the first SetupScore, else the first EntrySetup)'},
         'bars': {'type': 'array', 'items': {'type': 'integer', 'minimum': 1}, 'description': 'Bars ahead to measure (default: 1, 5, 20)'}}}},
]
# The few metrics each variant row carries; get_rts_run(run_id, part="metrics") has all of them.
ROW_METRICS = ('NetProfit', 'CAGR', 'MaxDD', 'Sharpe', 'MAR', 'Trades')
TESTLIST_NOTE = ('testlist is the RealTest results row: ROR, MaxDD, PctWins, Expectancy, AvgWin, AvgLoss, AvgExp and '
                 'MaxExp are fractions, and Periods counts bars from the first entry. metrics use PhotonTest units '
                 '(metric_units) and count every bar; the annual return is the same number (ROR = CAGR).')


def metric_units(keys):
    """The unit of each named metric (fraction, percent, ratio, count, currency) for the metrics it knows."""
    from photontest.app_services.services.metric_definitions import METRIC_DEFINITIONS
    known = {'NetProfit': 'currency', 'MAR': 'ratio', 'Interest': 'currency', 'SharpeAboveInterest': 'ratio'}
    units = {key: getattr(METRIC_DEFINITIONS.get(key), 'unit', None) or known.get(key) for key in keys}
    return {key: unit for key, unit in units.items() if unit}


def best_variant(rows, metric):
    """The completed variant with the best value of metric; a tie keeps the earliest variant (as Desk does)."""
    from photontest.app_services.services.metric_definitions import METRIC_DEFINITIONS
    lower = getattr(METRIC_DEFINITIONS.get(metric), 'good_direction', 'higher') == 'lower'
    best = None
    for row in rows:
        value = (row.get('metrics') or {}).get(metric) if row.get('status') == 'completed' else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
            continue
        if best is None or (value < best[0] if lower else value > best[0]):
            best = (value, row)
    rule = f"{'lowest' if lower else 'highest'} {metric} among completed variants; a tie keeps the earliest variant"
    if best is None:
        return {'metric': metric, 'rule': rule, 'variant_id': None}
    value, row = best
    return {'metric': metric, 'rule': rule, 'value': value, 'variant_id': row.get('variant_id'),
            'numbers': row.get('numbers'), 'run_id': row.get('run_id')}


def _page_bounds(args):
    offset = int(args.get('offset') or 0)
    limit = int(args.get('limit') or 50)
    if offset < 0 or not 1 <= limit <= 200:
        raise ValueError('offset must be >= 0 and limit between 1 and 200')
    return offset, limit


def _page(rows, offset, limit):
    page = rows[offset:offset + limit]
    end = offset + len(page)
    return {'total': len(rows), 'offset': offset, 'limit': limit,
            'next_offset': end if end < len(rows) else None, 'rows': page}


def _compact_row(row):
    compact = {key: row[key] for key in ('variant_id', 'unit', 'numbers', 'status', 'error', 'core_path',
                                         'core_fallback', 'duration_ms') if row.get(key) not in (None, {})}
    compact['metrics'] = {key: (row.get('metrics') or {}).get(key) for key in ROW_METRICS} if row.get('metrics') else None
    if row.get('run_id'):
        compact['run_id'] = row['run_id']
    return compact


def compact_analysis(analysis, offset, limit, best_by='Sharpe'):
    """A sweep or alone analysis without curves, trades or repeated metrics, one page of rows."""
    out = {key: value for key, value in analysis.items()
           if key not in {'variants', 'units', 'equity_fan', 'number_curves', 'grid', 'missed_trades'}}
    if 'variants' in analysis:
        out['best'] = best_variant(analysis['variants'], best_by)
        out['metric_units'] = metric_units(ROW_METRICS)
        variants = [_compact_row(row) for row in analysis['variants']]
        out['variants'] = _page(variants, offset, limit)
        out['number_curves'] = {name: [{'value': point['value'], 'variant_id': point['variant_id']}
                                       for point in points]
                                for name, points in (analysis.get('number_curves') or {}).items()}
        out['grid'] = [{'x': cell['x'], 'y': cell['y'], 'variant_id': cell['variant_id']}
                       for cell in analysis.get('grid') or []]
        fan = analysis.get('equity_fan') or {}
        if fan.get('dates'):
            out['equity_fan'] = _thin_fan(fan)
    if 'units' in analysis:
        out['metric_units'] = metric_units(ROW_METRICS)
        out['units'] = [_compact_row(row) for row in analysis['units']]
        missed = [{key: trade.get(key) for key in ('unit', 'symbol', 'side', 'entry_date', 'exit_date', 'pnl',
                                                   'reason', 'reason_code', 'cap_owner')}
                  for trade in analysis.get('missed_trades') or []]
        out['missed_trades'] = _page(missed, offset, limit)
    return out


def _thin_fan(fan, points=60):
    dates = fan['dates']
    step = max(1, -(-len(dates) // points))
    keep = list(range(0, len(dates), step))
    if keep[-1] != len(dates) - 1:
        keep.append(len(dates) - 1)
    return {'dates': [str(dates[i])[:10] for i in keep],
            'percentiles': {q: [values[i] for i in keep] for q, values in fan['percentiles'].items()}}


def report_tool(name, args, roots, agent_script=None):
    """``robustness_report`` and ``signal_report``: ``pt.robust`` or ``pt.signal`` as Python returns it, under ``report``. With Desk
    the report belongs to a run there (a new Test, or ``run_id``), so the owner sees both."""
    import photontest as pt
    from photontest.app_services.services.engine_options_schema import sanitize_engine_options
    from photontest.local_security import resolve_within_roots
    from photontest_mcp.desk_bridge import DeskBridge, refusal
    from photontest_mcp.script_tools import data_override
    from photontest_mcp.server import AGENT_RUN_LOCK

    kind = {'robustness_report': 'robust', 'signal_report': 'signal'}[name]
    own = next(tool for tool in DEFINITIONS if tool['name'] == name)['parameters']['properties'].keys()
    if unknown := sorted(set(args) - own):
        raise ValueError(f'{name} has no argument {", ".join(unknown)}')
    wait_s = float(args.get('wait_s', 600)) if args.get('wait', True) else 0
    if not 0 <= wait_s <= 600:
        raise ValueError('wait_s must be between 0 and 600')
    request = {key: args[key] for key in own - _REPORT_PROPERTIES.keys() if args.get(key) is not None}
    bridge, run_id = DeskBridge.discover(), args.get('run_id')

    def ask(method, route, payload=None, missing=False):
        try:
            return bridge.request(method, route, payload)
        except HTTPError as exc:
            if missing and exc.code == 404:
                return None
            raise refusal(name, exc) from exc

    if run_id:
        if bridge is None:
            raise ValueError('run_id requires a running Desk; give the script path instead')
        if given := sorted(set(args) & {'path', 'source_text', 'data', 'engine_options', 'bindings'}):
            raise ValueError(f'run_id already names the script and its inputs; leave out {", ".join(given)}')
        run = ask('GET', '/api/rts/runs/' + quote(str(run_id), safe=''))
    else:
        if not args.get('path') and args.get('source_text') is None:
            raise ValueError('Provide path, source_text or run_id')
        path, text = script_path(args.get('path') or Path(roots[0]) / 'agent.rts', roots), args.get('source_text')
        options, _, errors = sanitize_engine_options(args.get('engine_options') or {}, fill_defaults=False)
        if errors:
            raise ValueError(f'Invalid engine_options: {errors}')
        data = data_override(args.get('data'), roots)
        bindings = {str(source): str(resolve_within_roots(local, roots)) for source, local in (args.get('bindings') or {}).items()}
        agent = agent_script is not None and agent_script(path, text)
        if bridge is None or agent:
            with AGENT_RUN_LOCK if agent else contextlib.nullcontext():  # agent-module runs go one at a time
                if agent:
                    from photontest.columns import forget_agent_modules
                    forget_agent_modules()
                report = getattr(pt, kind)(path, source_text=text, data=data, engine_options=options or None,
                                           file_bindings=bindings or None, **request)
            return {'desk_running': bridge is not None, 'status': 'completed', 'report': report}
        run = ask('POST', '/api/rts/run', {
            'path': str(path), 'source_text': text, 'mode': 'test', 'data': data, 'bindings': bindings,
            'engine_options': options or None, 'origin': 'agent'})
    url = f"/api/sessions/{quote(run['session_id'], safe='')}/runs/{quote(run['id'], safe='')}/reports/{kind}"
    deadline = time.monotonic() + wait_s
    # Asking again with the run alone: the report there is, whatever its settings.
    job = (ask('GET', url, missing=True) if run_id and not request else None) or ask('POST', url, request)
    while job['status'] in {'pending', 'running'} and time.monotonic() < deadline:
        time.sleep(min(.5, max(0, deadline - time.monotonic())))
        job = ask('GET', url)
    return {'desk_running': True, 'run_id': run['id'], 'session_id': run['session_id'], 'desk_url': bridge.run_link(run),
            **{key: job[key] for key in ('status', 'message', 'differs', 'error', 'report')}}


def variant_tool(name, args, roots, session=None, agent_script=None):
    """``agent_script(path, text)`` True: the script (Includes expanded) names an agent column module
    (``--python-dir``), which runs only in this process, so the runs stay here even when Desk runs, a Desk session is
    refused, and each stored variant run keeps saved copies of the modules."""
    from photontest.rts_variants import list_numbers, prepare_sweep, prepare_alone, execute_plan
    from photontest_mcp.desk_bridge import DeskBridge

    wait_s = float(args.get('wait_s', 600))
    if not 0 <= wait_s <= 600:
        raise ValueError('wait_s must be between 0 and 600')
    offset, limit = _page_bounds(args)
    best_by = str(args.get('best_by') or 'Sharpe')
    bridge = DeskBridge.discover()
    session_id = args.get('session_id')
    if session_id:
        if bridge is None:
            raise ValueError('session_id requires a running Desk')
        session = bridge.request('GET', '/api/sessions/' + quote(session_id, safe=''))
        path = script_path(session.get('origin_path') or Path(roots[0]) / 'agent.rts', roots)
        text = session.get('source_text')
        if session.get('source_format') != 'rts':
            raise ValueError('An RTS session is required')
        check_script_names(path, text, roots)
    else:
        if not args.get('path') and args.get('source_text') is None:
            raise ValueError('Provide path, source_text or session_id')
        path = script_path(args.get('path') or Path(roots[0]) / 'agent.rts', roots)
        text = args.get('source_text')
    desk_running = bridge is not None
    agent = name != 'list_numbers' and agent_script is not None and agent_script(path, text)
    if agent:
        if session_id:
            raise ValueError('The script names an agent column module (agent_columns), which runs only in this '
                             'MCP server, not in a Desk session; call again with path instead of session_id')
        bridge = None
    options = {key: value for key, value in args.items()
               if key not in {'path', 'source_text', 'session_id', 'wait', 'wait_s', 'best_by'} | _PAGED}
    if name == 'list_numbers':
        if bridge and session_id:
            return bridge.request('GET', '/api/sessions/' + quote(session_id, safe='') + '/script-numbers')
        # The script is named once; a number keeps its file only when it sits in an Include.
        return {'file': str(path), 'numbers': [{key: value for key, value in row.items()
                                                if key != 'file' or value != str(path)}
                                               for row in list_numbers(path, source_text=text)]}
    # Only the documented arguments: prepare_alone also takes file bindings, whose paths nothing here checks.
    documented = next(tool for tool in DEFINITIONS if tool['name'] == name)['parameters']['properties']
    if unknown := sorted(set(options) - set(documented)):
        raise ValueError(f'{name} has no argument {", ".join(unknown)}')
    if options.get('engine_options') is not None:
        from photontest.app_services.services.engine_options_schema import sanitize_engine_options
        options['engine_options'], _, errors = sanitize_engine_options(options['engine_options'], fill_defaults=False)
        if errors:
            raise ValueError(f'Invalid engine_options: {errors}')
    if bridge:
        if not session_id:
            from photontest.rts_variants import _read
            session = bridge.request('POST', '/api/sessions', {
                'name': path.stem, 'source_text': text if text is not None else _read(path),
                'source_format': 'rts', 'source_origin': 'source', 'origin_path': str(path)})
            session_id = session['id']
        base = '/api/sessions/' + quote(session_id, safe='')
        suffix = '/script-sweeps' if name == 'sweep_script' else '/alone-runs'
        sweep = bridge.request('POST', base + suffix, {**options, 'origin': 'agent'})
        result = {'sweep_id': sweep['id'], 'session_id': session_id, 'status': sweep['status'], 'desk_running': True}
        if args.get('wait', True):
            deadline = time.monotonic() + wait_s
            while True:
                detail = bridge.request('GET', base + '/script-sweeps/' + sweep['id'])
                result['status'] = detail['sweep']['status']
                if result['status'] not in {'pending', 'running'} or time.monotonic() >= deadline:
                    break
                time.sleep(min(.2, max(0, deadline - time.monotonic())))
            # Desk rows carry their child run_id; read it with get_rts_run.
            result['analysis'] = compact_analysis(detail.get('analysis') or {}, offset, limit, best_by)
        return result
    if options.pop('portfolio_run_id', None):
        raise ValueError('portfolio_run_id requires Desk')
    if name == 'sweep_script':
        plan = prepare_sweep(path, source_text=text, **options)
    else:
        plan = prepare_alone(path, source_text=text, **options)
    batch = f'{name}:{path.name}:{time.time_ns()}'

    def store(row):
        # Every completed variant becomes a stored run, so its trades and equity stay readable.
        if session is None or row.get('status') != 'completed' or not row.get('result_model'):
            return
        from photontest.app_services.domain.models import ResultModel
        model = ResultModel.from_dict(row['result_model'])
        label = row.get('unit', {}).get('name') or f"variant {row.get('variant_id')}"
        row['run_id'] = session.store_result(model, name=f'{path.stem} {label}', source_path=str(path),
                                             notes=f'{name} {row.get("numbers") or ""}'.strip(), batch_id=batch)
        if agent:
            from photontest_mcp.server import save_agent_copy
            save_agent_copy(session, row['run_id'], desk_running)

    from photontest_mcp.server import AGENT_RUN_LOCK
    with AGENT_RUN_LOCK if agent else contextlib.nullcontext():  # agent-module runs go one at a time
        if agent:
            from photontest.columns import forget_agent_modules
            forget_agent_modules()  # the runs load exactly the agent modules they use
        analysis = execute_plan(plan, on_result=store)
    answer = {'desk_running': desk_running, **compact_analysis(analysis, offset, limit, best_by)}
    alone_units = [row for row in answer.get('units') or [] if row.get('unit', {}).get('kind') != 'portfolio']
    if name == 'alone_runs' and len(alone_units) <= 1:
        # One strategy and no StatsGroups: the unit is the book, so nothing can be missed.
        answer.pop('error', None)
        answer['note'] = ('The script has one strategy and no StatsGroups, so the strategy alone is the whole book; '
                          'there are no missed trades to compare.')
    return answer
