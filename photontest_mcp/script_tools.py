"""RTS files in the agent's existing configured data roots."""
import os
import shutil
import tempfile
from pathlib import Path
import re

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
                if section not in {title, re.sub(r'^\d+\.\s*', '', title)}:
                    continue
                end = next((h.start() for h in headings[index + 1:]
                            if len(h.group(1)) <= len(heading.group(1))), len(text))
                text = text[heading.start():end]
                break
            else:
                raise ValueError(f'Unknown language guide section: {args["section"]}')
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
        data = args.get('data')
        if isinstance(data, str):
            data = str(resolve_within_roots(data, roots))
        rows = check_rts(path, source_text=args.get('source_text'), mode=args.get('mode', 'test'), data=data)
        include_info = str(args.get('include_info', False)).strip().lower() in {'1', 'true', 'yes', 'on'}
        shown = [row for row in rows if include_info or row.severity != 'info']
        # The checked file is named once; a row keeps its file only when it points elsewhere (an Include).
        return {'ok': not any(row.severity == 'error' for row in rows), 'file': str(path),
                'counts': {level: sum(row.severity == level for row in rows) for level in ('error', 'warning', 'info')},
                'diagnostics': [{key: value for key, value in row.to_dict().items()
                                 if key != 'file' or value != str(path)} for row in shown]}
    raise ValueError(f'Unknown script tool: {name}')
