"""RTS files in the agent's existing configured data roots."""
from datetime import datetime
import json
import os
import shutil
import tempfile
from pathlib import Path
import re

from photontest.app_services.services.data_catalog import DataCatalog
from photontest.local_security import resolve_within_roots


def language_guide_path():
    """docs/RTS_LANGUAGE.md: the source tree's copy, else the one installed beside this package."""
    here = Path(__file__).resolve()
    source = here.parents[1] / 'docs/RTS_LANGUAGE.md'
    return source if source.is_file() else here.with_name('RTS_LANGUAGE.md')


def script_path(path, roots):
    candidate = resolve_within_roots(path, roots)
    if candidate.suffix.lower() != '.rts':
        raise ValueError('Script path must end in .rts')
    return candidate


def data_override(data, roots):
    """A tool's data override with its local path resolved inside the data roots, whether it is given as text, as an
    object or as that object in JSON text. ``yahoo:SPY`` names a provider, not a path."""
    from photontest.data import yahoo_symbols

    if isinstance(data, str) and data.strip().startswith('{'):
        data = json.loads(data)
    if isinstance(data, dict):
        return {**data, 'path': str(resolve_within_roots(data['path'], roots))} if data.get('path') else data
    if not data or yahoo_symbols(data):
        return data
    return str(resolve_within_roots(data, roots))


def check_named_paths(value, roots, key=''):
    """Refuse a file or folder outside ``roots`` anywhere inside engine options or a portfolio (``tf_data``, a
    ``..._path``, a data file). Provider names and formulas are no paths."""
    if isinstance(value, dict):
        for name, item in value.items():
            check_named_paths(item, roots, str(name).lower())
    elif isinstance(value, (list, tuple)):
        for item in value:
            check_named_paths(item, roots, key)
    elif isinstance(value, (str, Path)) and str(value).strip() and '\n' not in str(value):
        path = Path(str(value)).expanduser()
        if (key.endswith(('path', 'file')) or path.is_absolute() or '..' in path.parts
                or path.suffix.lower() in DataCatalog.SUPPORTED_FORMATS):
            resolve_within_roots(path, roots)


# Where a path may start inside a value: /x, ~/x, ../x or C:/x, also after a word like csv: or a list's name.
_ROOTED = re.compile(r'(?<![\w/)\].~])(?:~\w*|\.\.)?/(?=[^\s/])|(?<!\w)[A-Za-z]:/')


def _named(text, base):
    """The path ``text`` names from ``base``, or None for a formula or a plain word: it counts when it or its folder
    exists. What follows a path after a space (another file, a list's name) is not part of it."""
    words = text.split(' ')
    longest = len(words) if _ROOTED.match(text) or '/..' in text else 1
    for size in range(longest):
        try:
            path = base / Path(' '.join(words[:len(words) - size])).expanduser()
            if path.exists() or size == 0 and path.parent.exists() and path.parent != Path(path.anchor):
                return path
        except (OSError, RuntimeError, ValueError):  # no name of a file
            continue
    return None


def check_script_names(path, text, roots, bindings=(), output_dir=None):
    """The one check of the files a script uses: each file or folder it names, in its Includes too, to read or to write,
    lies in ``roots``. ``text`` is what runs under ``path``'s name; a name in ``bindings`` stands for its bound file."""
    from photontest.realtest_execution import _rts_output_path
    from photontest.rts_import import _expand_rts_path, _read_rts_text, _strip_comments

    waiting, seen, names = [(Path(path), text)], set(), []
    folders = {Path(output_dir)} if output_dir else set()
    while waiting:
        file, text = waiting.pop()
        seen.add(file)
        text = _read_rts_text(file)[0] if text is None else text
        for line in _strip_comments(text, notes_sections=True).splitlines():
            key, value = re.match(r'(?:\s*([\w.]+)\s*:)?(.*)', line).groups()
            if re.fullmatch(r'save\w+as|ordersfile', key or '', re.I):  # where the run writes it, there yet or not
                try:
                    written = _rts_output_path(value, Path(path), output_dir, dict(bindings))
                except ValueError:  # a Windows path without a binding: the run refuses it
                    continue
                _inside(written, file, roots)
                continue
            pieces = {piece.strip() for piece in re.split(r'[",\'{}()\[\]=]', value)} - {'/'}  # a / between two formulas
            pieces = (pieces | {value.strip().strip('"')}) - {'', *bindings}
            pieces = {_expand_rts_path(piece, file, datetime.now(), strict=False) for piece in pieces}
            pieces |= {piece[start.start():] for piece in pieces for start in _ROOTED.finditer(piece)}
            for piece in pieces:
                names.append((file, piece))
                found = _named(piece, file.parent)
                if found and found.is_dir():
                    folders.add(found)  # a DataPath, from which other names may count
                if found and found.is_file() and found not in seen and re.match(r'\s*\w*include\s*:', line, re.I):
                    _inside(found, file, roots)
                    waiting.append((found, None))
    for file, piece in names:
        for base in (file.parent, *folders):
            if found := _named(piece, base):
                _inside(found, file, roots)


def _inside(path, file, roots):
    try:
        resolve_within_roots(path, roots)
    except ValueError as exc:
        real = path.resolve()
        folder = str(real if real.is_dir() else real.parent)
        refusal = ValueError(f'{exc} ({file.name} names it). To allow it, start the server with --data-root {folder} too')
        refusal.folder = folder
        raise refusal from exc


SCAN_ROWS = 50


def run_facts(rts):
    """What an agent must know about a script run besides its numbers, from the run as the worker keeps it: the engine,
    the prices, notes, warnings, tries, an Optimize's ranked tests and the first matches of a Scan. PhotonDesk's runs
    and those of this server answer with it."""
    facts = {'core_path': rts.get('core_path'), 'core_fallback': rts.get('core_fallback'), 'data_used': rts.get('data_used')}
    facts.update((key, rts[key]) for key in ('notes', 'tries', 'holdout', 'optimize', 'currency') if rts.get(key))
    if rts.get('after_tax'):
        from photontest.cli_results import after_tax_numbers
        facts['after_tax'] = after_tax_numbers(rts['after_tax'])
    warnings = rts.get('warnings') or []
    # At most 20 distinct engine warnings, each cut to 300 characters.
    facts.update(warnings=[message[:300] for message in warnings[:20]], warnings_total=len(warnings))
    tables = rts.get('tables') or {}
    facts['tables'] = {name: len(table['rows']) for name, table in tables.items()}
    if scan := tables.get('scan'):
        rows = [dict(zip(scan['columns'], row)) for row in scan['rows'][:SCAN_ROWS]]
        facts['scan'] = {'rows': rows, 'total': len(scan['rows'])}
        if len(rows) < len(scan['rows']):
            facts['scan']['note'] = (f'The first {len(rows)} of {len(scan["rows"])} matches. For all of them add SaveScanAs: '
                                     'matches.csv to Settings and read that file, or narrow the dates or the Filter.')
    return facts


def script_tool(name, args, roots):
    from photontest.rts_check import check_rts, resolve_default_data
    from photontest.rts_import import _read_rts_text

    if name == 'list_scripts':
        scripts = set()
        for root in roots:
            for path in Path(root).expanduser().resolve().rglob('*'):
                if path.suffix.lower() != '.rts' or not path.is_file():
                    continue
                try:
                    scripts.add(str(script_path(path, roots)))
                except ValueError:
                    continue  # A symlink outside the roots is never listed.
        return {'scripts': sorted(scripts), 'roots': list(map(str, roots))}
    if name == 'default_data':
        return {'data': resolve_default_data() or 'none'}
    if name == 'language_guide':
        text = language_guide_path().read_text(encoding='utf-8')
        section = str(args.get('section') or '').strip().casefold()
        if section:
            headings = list(re.finditer(r'^(#{1,6})\s+(.+)$', text, re.M))
            for index, heading in enumerate(headings):
                title = heading.group(2).casefold()
                if section not in {title, re.sub(r'^\d+\.\s*|\s*\(photontest\)$', '', title)}:
                    continue
                end = next((h.start() for h in headings[index + 1:]
                            if len(h.group(1)) <= len(heading.group(1))), len(text))
                text = text[heading.start():end]
                break
            else:
                raise ValueError(f'Unknown language guide section: {args["section"]}. The sections: '
                                 + ', '.join(h.group(2) for h in headings if len(h.group(1)) in {2, 3}))
        return {'text': text}
    path = script_path(args['path'], roots)
    if name == 'read_script':
        return {'path': str(path), 'source_text': _read_rts_text(path)[0]}
    if name == 'write_script':
        text = args['source_text']
        try:  # Desk's script history, when the Desk backend is installed.
            from photondesk.services.script_history import record_quietly
        except ImportError:
            record_quietly = None
        if record_quietly:  # An outside edit about to be overwritten stays a version.
            record_quietly(path, 'outside edit', roots=roots)
        # Keep an existing Windows script's encoding, just as its reader does.
        encoding = 'utf-8'
        if path.exists():
            try:
                path.read_bytes().decode('utf-8-sig')
            except UnicodeDecodeError:
                encoding = 'cp1252'
        try:
            encoded = text.encode(encoding)
        except UnicodeEncodeError as exc:
            raise ValueError(f'{path.name} is a Windows (cp1252) script and cannot hold {exc.object[exc.start:exc.end]!r}; '
                             'remove the character or convert the file to UTF-8 first') from exc
        # Write beside the file and swap it in, so a failed write never leaves a truncated script.
        fd, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            if path.exists():
                shutil.copymode(path, temporary)
            else:  # mkstemp makes the file private (0600); a new script gets the usual mode.
                umask = os.umask(0)
                os.umask(umask)
                os.chmod(temporary, 0o666 & ~umask)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        if record_quietly:
            record_quietly(path, 'agent', roots=roots)
        return {'path': str(path), 'bytes_written': len(encoded)}
    if name == 'check_script':
        rows = check_rts(path, source_text=args.get('source_text'), mode=args.get('mode', 'test'),
                         data=args.get('data'))
        include_info = str(args.get('include_info', False)).strip().lower() in {'1', 'true', 'yes', 'on'}
        shown = [row for row in rows if include_info or row.severity != 'info']
        # The checked file is named once; a row keeps its file only when it points elsewhere (an Include).
        return {'ok': not any(row.severity == 'error' for row in rows), 'file': str(path),
                'counts': {level: sum(row.severity == level for row in rows) for level in ('error', 'warning', 'info')},
                'diagnostics': [{key: value for key, value in row.to_dict().items()
                                 if key != 'file' or value != str(path)} for row in shown]}
    raise ValueError(f'Unknown script tool: {name}')
