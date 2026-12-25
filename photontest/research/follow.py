"""``photontest follow``: a script frozen as it is today and tested again each evening, so that every new day is an unseen one.

One file per follow in ``default_folder()`` holds the script's text with its Includes, its settings and the return each day
showed. A day that shows another return later counts with the new one, and ``changed`` keeps every value it ever showed."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Mapping

import pandas as pd

LIMIT = 0.0005  # of the account: a dividend moves every older price and, through rounding, most days by less
KEPT_OPEN = {"liquidate_on_end": False}  # a Test sells all on its last day, and tomorrow that day is not the last one


def default_folder() -> Path:
    return Path.home() / "PhotonTest" / "evening" / "follow"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, follow: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".part").write_text(json.dumps(follow, indent=0), encoding="utf-8")
    path.with_suffix(".part").replace(path)


def identity(follow: Mapping[str, Any], text: str | None) -> tuple[str, dict[str, Any], str]:
    """The setup of ``text`` (None: the file as it is now) as one code, what a run of it tries, and its fixed EndDate or ""."""
    from photontest.realtest_execution import _rts_trial_start
    from photontest.rts_check import script_default_data
    from photontest.rts_variants import _snapshot, setup_hash

    path, authored, index, _ = _snapshot(follow["script"], text, follow["bindings"])
    if authored.offsets is not None:
        raise ValueError("A script with Offsets cannot be followed yet.")
    trial = _rts_trial_start(index, authored, path, data=script_default_data(authored, follow["data"]),
                             bindings=follow["bindings"], engine_options=follow["options"])
    ends = [index.value_text(entry).strip() for entry in index.entries if entry.key == "enddate"]
    return setup_hash(trial), trial, next((end for end in ends if end.casefold() not in {"", "latest"}), "")


def add(follow: dict[str, Any], **run: Any) -> Any:
    """Test the frozen text on today's prices, put its days into ``follow`` and return the run's result."""
    from photontest import __version__
    from photontest.cli_results import _book_row, _calculate
    from photontest.data import _utc_now
    from photontest.metrics.calculator import total_return
    from photontest.metrics.intraday_aggregation import _ReportSessionCache
    from photontest.orders.evening import unpriced, waiting
    from photontest.realtest_execution import run_rts
    from photontest.research.trial_registry import TrialRegistry
    from photontest.research.tries import registry_file

    notes, waits = [], []

    def complete(data, old_prices, due):
        """The bars without the last session while its prices are still coming in (the evening run's own rule)."""
        dates = pd.DatetimeIndex(data.index.get_level_values(0)).tz_localize(None).normalize()
        days, due = dates.unique(), pd.Timestamp(due).tz_localize(None).normalize()
        why = waiting(old_prices, {symbol: int((days > last).sum()) for symbol, last in old_prices.items()},
                      data.index.get_level_values(1).nunique(), last=days.max(), due=due, now=_utc_now())
        waits.append(bool(why))
        notes.extend([why.removesuffix(" Later:")] if why else [
            f"{unpriced(symbol, last)}. Its shares count at that price." for symbol, last in sorted(old_prices.items())])
        return data[dates < due] if why else data

    with tempfile.TemporaryDirectory() as place:
        result = run_rts(follow["script"], **{
            "source_text": follow["text"], "data": follow["data"], "file_bindings": follow["bindings"], "output_dir": place, **run,
            "engine_options": {**follow["options"], **KEPT_OPEN}, "trial_log": False, "_follow": complete})
    source = result.data_used["source"]
    if follow["source"] not in (None, source):
        raise ValueError("Its symbols are other ones now, which is a new follow: " + command(follow))
    book, _ = _calculate(_book_row(result.results), _ReportSessionCache())
    returns = book.table()["return"].fillna(0)
    now = {str(day.date()): round(total_return(part, book.compounded), 6)
           for day, part in returns.groupby(pd.DatetimeIndex(returns.index).normalize())}
    shown, last = follow["days"], max(now)
    new, news = [day for day in now if day > max(shown, default="")], follow["news"]
    if new or not news:
        news = {"from": min(new, default=None), "changed": [], "version": None}
    if follow["version"] not in (None, __version__):
        news["version"] = follow["version"]
    now = {**{day: 0.0 if day < last else value for day, value in shown.items()}, **now}  # a day the prices no longer have
    for day, value in shown.items():
        if abs(now[day] - value) > LIMIT:
            follow["changed"].setdefault(day, [value]).append(now[day])
            news["changed"] = sorted({*news["changed"], day})
        else:
            now[day] = value  # as it was shown, so that many small steps cannot pass unseen
    follow.update(days=dict(sorted(now.items())), news={**news, "notes": notes, "waits": any(waits)}, source=source, version=__version__,
                  compounded=book.compounded)
    try:
        if registry_file():  # the script's project has seen these days; no try of its own
            registry = TrialRegistry(registry_file(), quick=True)
            try:
                registry.saw(identity(follow, follow["text"])[1]["keys"], last)
            finally:
                registry.close()
    except (OSError, sqlite3.Error, RuntimeError) as problem:
        notes.append(f"That these days were seen could not be noted ({problem}).")
    return result


def moved(follow: Mapping[str, Any]) -> int:
    """How many days show something else than the first time, when that is more than one in ten; else 0."""
    count = sum(abs(values[0] - follow["days"][day]) > LIMIT for day, values in follow["changed"].items())
    return count if count > len(follow["days"]) / 10 else 0


def command(follow: Mapping[str, Any]) -> str:
    return f'photontest follow "{follow["script"]}"'


def unseen(follow: Mapping[str, Any]) -> str:
    """The unseen days in one phrase."""
    from photontest.metrics.calculator import total_return

    returns = pd.Series({day: value for day, value in follow["days"].items() if day >= follow["unseen"]}, dtype=float)
    if returns.empty:
        return f"every day from {_day(follow['unseen'])} on is unseen"
    money = pd.concat([pd.Series([1.0]), (1 + returns).cumprod() if follow["compounded"] else 1 + returns.cumsum()])
    return (f"{len(returns)} unseen day{'s' * (len(returns) != 1)}, {total_return(returns, follow['compounded']):+.1%}, "
            f"largest fall {(1 - money / money.cummax()).max():.1%}")


def _day(day: str) -> str:
    return f"{pd.Timestamp(day):%m/%d/%y}"


def say(follow: Mapping[str, Any]) -> list[str]:
    """What the last run brought, in lines: the result, then every shown day that changed."""
    from photontest.metrics.calculator import total_return

    days, news = follow["days"], follow["news"]
    new = [day for day in days if news["from"] and day >= news["from"]]
    span = _day(new[-1]) if len(new) == 1 else f"{len(new)} new days, {_day(new[0])} to {_day(new[-1])}," if new else ""
    head = f"{span} {total_return([days[day] for day in new], follow['compounded']):+.2%}" if new else "no new day"
    head += f". So far {unseen(follow)}."
    if count := moved(follow):
        head = (f"{count:,} of {len(days):,} days show something else than the first time, so this no longer continues what was "
                f"frozen. Start again: {command(follow)}")
    changes = sorted(((follow["changed"][day][-2:], day) for day in news["changed"]), key=lambda item: -abs(item[0][1] - item[0][0]))
    why = "a price was revised" + f", or PhotonTest changed from {news['version']} to {follow['version']}" * bool(news["version"])
    more = len(changes) - 3
    return [f"{Path(follow['script']).stem}, frozen {_day(follow['frozen'])}: {head}",
            *(f"  {_day(day)} was shown as {was:+.2%} and is now {now:+.2%}: {why}." for (was, now), day in changes[:3]),
            *[f"  and {more} more day{'s' * (more != 1)}"] * (more > 0), *(f"  {note}" for note in news["notes"])]


def freeze(folder: Path, script: str | Path, *, text: str | None = None, data: Any = None, bindings: Mapping[str, Any] | None = None,
           options: Mapping[str, Any] | None = None) -> tuple[Path, str]:
    """Start a follow of the script as it stands (``text``: as edited): (its file, what to say). The same script again
    gives the follow there is."""
    from photontest.research.holdout import project_holdout, record_opening
    from photontest.rts_variants import variant_source

    script, today = str(Path(script).expanduser().resolve()), str(date.today())
    follow = {"script": script, "text": None, "data": data, "bindings": {key: str(value) for key, value in (bindings or {}).items()},
              "options": dict(options or {}), "source": None, "version": None, "frozen": today, "unseen": None, "compounded": True,
              "days": {}, "changed": {}, "news": {}}
    code, trial, end = identity(follow, text)
    if end:
        raise ValueError(f"The script ends on {end}, so it has no new days. Set EndDate: Latest.")
    follow["text"] = variant_source(script, source_text=text, file_bindings=follow["bindings"])
    aside = project_holdout(trial["keys"], keep=False)
    add(follow)
    for path in sorted(folder.glob("*.json")):
        old = read(path)
        if (old["script"], old["source"]) == (script, follow["source"]) and not moved(old) and identity(old, old["text"])[0] == code:
            return path, f"{Path(script).name} is followed as it is since {_day(old['frozen'])}: {unseen(old)}."
    last, start = max(follow["days"]), aside["start"]
    follow["news"]["from"] = None
    follow["unseen"] = str(date.fromisoformat(last) + timedelta(days=1))
    if start and start <= last:
        if not aside["viewed"]:
            follow["unseen"] = start
        record_opening(aside["project"], start, last, code, f"followed since {today}", bool(aside["viewed"] or aside["opened"]))
    names = (f"{Path(script).stem}_{today}{more}.json" for more in ("", *(f"_{number}" for number in range(2, 1000))))
    path = next(folder / name for name in names if not (folder / name).exists() and not (folder / "ended" / name).exists())
    write(path, follow)
    opened = f" Its days set aside from {_day(start)} on are open now." if follow["unseen"] == start else ""
    return path, f"{Path(script).name} is frozen as it is now: {unseen(follow)}.{opened} photontest evening adds each new day."


def evening(folder: Path) -> tuple[str, bool]:
    """Add the new days to every follow: (the lines to show, whether all went well)."""
    def changed(follow):
        try:
            return identity(follow, None)[0] != identity(follow, follow["text"])[0]
        except Exception:  # in the middle of an edit
            return True

    follows, lines, good = {}, [], True
    for path in sorted(folder.glob("*.json")):
        try:
            follows[path] = read(path)
        except (OSError, ValueError) as problem:  # the order sheets above are still to be shown
            good = False
            lines.append(f"{path} cannot be read: {problem}")
    newest = {follow["script"]: path for path, follow in follows.items()}  # the names end with the day
    for path, follow in follows.items():
        try:
            add(follow)
            write(path, follow)
            lines += say(follow)
        except Exception as problem:  # one follow never stops the others, and the page says why it has no day
            good = False
            lines.append(f"{Path(follow['script']).stem}, frozen {_day(follow['frozen'])}: no day was added. "
                         f"{str(problem) or type(problem).__name__}")
        if Path(follow["script"]).is_file() and newest[follow["script"]] == path and changed(follow):
            lines.append(f"  {Path(follow['script']).name} has changed since. The frozen one goes on. This follows the new one "
                         f"too: {command(follow)}")
    return "\n".join(lines), good


def drop(folder: Path, name: str) -> str:
    """End a follow, named by its script or its file; the file moves to ``ended``."""
    script = str(Path(name).expanduser().resolve())
    found = [path for path in sorted(folder.glob("*.json")) if name == path.stem or read(path)["script"] == script]
    if len(found) != 1:
        names = ", ".join(path.stem for path in found or sorted(folder.glob("*.json")))
        raise ValueError(f"{name} has {len(found)} follows. Give one name: {names}" if names else "Nothing is followed.")
    (folder / "ended").mkdir(exist_ok=True)
    kept = found[0].replace(folder / "ended" / found[0].name)
    return f"{found[0].stem} is no longer followed. What it showed stays in {kept}"


def main(argv: list[str]) -> int:
    from photontest.cli import _DATA_HELP, _parse_bindings

    parser = argparse.ArgumentParser(prog="photontest follow", description="Freeze a script as it is and watch it on new days.")
    parser.add_argument("script", nargs="?", help="the script to freeze")
    parser.add_argument("--drop", metavar="NAME", help="end the follow of this script")
    parser.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL",
                        help="bind an RTS source path to a local file; may be repeated")
    parser.add_argument("--data", help=_DATA_HELP)
    parser.add_argument("--folder", type=Path, default=default_folder(), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if (args.script is None) == (args.drop is None):
        parser.error("name one script: photontest follow dip.rts")
    try:
        print(drop(args.folder, args.drop) if args.drop else freeze(
            args.folder, args.script, data=args.data, bindings=_parse_bindings(args.bind))[1])
    except (ValueError, OSError) as problem:
        parser.error(str(problem))
    return 0
