"""A saved run that a later version corrected: what concerns it. The run stays as it was."""
from __future__ import annotations

from functools import lru_cache
import json
import logging


@lru_cache(maxsize=256)
def _of_script(made_with, path, text, data, bindings, intraday, symbols) -> tuple[str, ...]:
    from photontest.corrections import of_script

    try:
        said = of_script(made_with, path, source_text=text, data=json.loads(data or "null"), file_bindings=json.loads(bindings or "null"),
                         intraday=intraday, symbols=symbols)
    except (OSError, ValueError):  # a file it includes is gone: nothing can be told
        return ()
    except Exception:
        logging.getLogger(__name__).exception("The corrections of %s could not be read", path)
        return ()
    return tuple(f"{item['version']}: {item['said']}" for item in said)


def corrected(path, text, kept) -> tuple[str, ...]:
    """What later versions corrected that a script run uses; ``kept`` is what the run saved about itself (``RunStore.made_with``)."""
    first, second = (str(kept.get(key) or "")[:10] for key in ("first", "second"))
    return _of_script(kept.get("version"), path, text, kept.get("data"), kept.get("bindings"), bool(kept.get("intraday")) or first == second != "",
                      kept.get("symbols"))


def concerned(store, session) -> dict[str, dict]:
    """{run id: {made_with, said}} of the session's finished runs that a later correction concerns."""
    from photontest.corrections import of_run

    found = {}
    for run in store.made_with(session.id):
        if run["source_format"] == "rts":
            said = corrected(session.origin_path, run["source_text"], run) if session.origin_path and run["source_text"] else ()
        else:
            first, second = (str(run[key] or "")[:10] for key in ("first", "second"))
            items = of_run(run["version"], json.loads(run["portfolio_config"] or "{}"), intraday=first == second != "")
            said = tuple(f"{item['version']}: {item['said']}" for item in items)
        if said:
            found[run["id"]] = {"made_with": run["version"], "said": list(said)}
    return found
