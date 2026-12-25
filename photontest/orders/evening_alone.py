"""``photontest evening --auto``: the computer's own scheduler starts the evening run, and the phone hears when a person is needed.

The scheduler starts ``photontest evening --alone`` every hour. Most starts end at once; while prices are missing, the next one is
the next try. ``alone.json`` keeps the address for messages, which is a secret, and what was done and said this evening. It is not
part of ``book.json``, which is written again while a person answers."""
from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping
import urllib.request
from urllib.parse import urlsplit

import pandas as pd

from photontest.orders import evening
from photontest.research import follow

NAME, MINUTE = "photontest-evening", 45  # New York closes on the hour, and its closes are final 45 minutes later
_NEW = {"on": False, "address": None, "session": None, "done": False, "missed": False, "said": [], "unsent": None}


def read(folder: Path) -> dict[str, Any]:
    path = folder / "alone.json"
    return {**_NEW, **(json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {})}


def write(folder: Path, state: Mapping[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / "alone.part"
    with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as file:
        json.dump(state, file, indent=1)
    part.replace(folder / "alone.json")


def sessions(now: pd.Timestamp) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    """(the last day whose close has passed, the open its orders are for, the close after that)."""
    import pandas_market_calendars as mcal

    days = mcal.get_calendar("NYSE").schedule((now - pd.Timedelta(days=15)).date(), (now + pd.Timedelta(days=15)).date())
    over = days["market_close"] < now
    return str(days.index[over][-1].date()), days["market_open"][~over].iloc[0], days["market_close"][~over].iloc[0]


def start_after(moment: pd.Timestamp) -> datetime:
    """The scheduler's first start from ``moment`` on, on this computer's clock."""
    here = moment.to_pydatetime().astimezone()
    start = here.replace(minute=MINUTE, second=0, microsecond=0)
    return start if start >= here else start + timedelta(hours=1)


# -- the scheduler: (files to write, calls that switch it on, calls that switch it off) for each system ---------------------------


def linux(words: list[str]) -> tuple[dict[Path, str], list[list[str]], list[list[str]]]:
    units = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "systemd" / "user"
    start = " ".join('"' + word.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$") + '"' for word in words)
    return {
        units / f"{NAME}.service": f"[Unit]\nDescription=PhotonTest evening run\n\n[Service]\nType=oneshot\nExecStart={start}\n",
        units / f"{NAME}.timer": f"[Unit]\nDescription=PhotonTest evening run\n\n[Timer]\nOnCalendar=*:{MINUTE}\nPersistent=true\n\n"
                                 "[Install]\nWantedBy=timers.target\n",
    }, [["systemctl", "--user", "daemon-reload"], ["systemctl", "--user", "enable", "--now", f"{NAME}.timer"]], [
        ["systemctl", "--user", "disable", "--now", f"{NAME}.timer"]]


def mac(words: list[str]) -> tuple[dict[Path, str], list[list[str]], list[list[str]]]:
    path, user = Path.home() / "Library" / "LaunchAgents" / f"{NAME}.plist", f"gui/{os.getuid() if hasattr(os, 'getuid') else 0}"
    return {path: plistlib.dumps({"Label": NAME, "ProgramArguments": words, "StartCalendarInterval": {"Minute": MINUTE}}).decode()}, [
        ["launchctl", "bootstrap", user, str(path)]], [["launchctl", "bootout", f"{user}/{NAME}"]]


def windows(words: list[str]) -> tuple[dict[Path, str], list[list[str]], list[list[str]]]:
    program, rest = (text.replace("'", "''") for text in (words[0], subprocess.list2cmdline(words[1:])))
    shell = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]
    return {}, [[*shell, "$ErrorActionPreference = 'Stop'; "
                 f"$a = New-ScheduledTaskAction -Execute '{program}' -Argument '{rest}'; "
                 f"$t = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddMinutes({MINUTE}) -RepetitionInterval (New-TimeSpan -Hours 1); "
                 "$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries; "
                 f"Register-ScheduledTask -TaskName '{NAME}' -Action $a -Trigger $t -Settings $s -Force"]], [
        [*shell, f"Unregister-ScheduledTask -TaskName '{NAME}' -Confirm:$false"]]


def schedule(on: bool, folder: Path) -> None:
    system = {"darwin": mac, "win32": windows}.get(sys.platform, linux)
    quiet = Path(sys.executable).with_name("pythonw.exe")  # Windows: without a window every hour
    words = [str(quiet if system is windows and quiet.is_file() else sys.executable), "-m", "photontest.cli", "evening", "--alone"]
    files, begin, end = system(words + ["--folder", str(folder)] * (folder != evening.default_folder()))
    if on and system is linux and shutil.which("systemctl") is None:
        raise ValueError(f"This computer has no systemd. Add this line with crontab -e: {MINUTE} * * * * {subprocess.list2cmdline(words)}")
    if system is not linux or shutil.which("systemctl"):
        for call in end:  # also before it is switched on, so that an older entry never stays
            subprocess.run(call, capture_output=True, check=False)
    for path, text in files.items():
        path.unlink(missing_ok=True)
        if on:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    for call in begin if on else []:
        done = subprocess.run(call, capture_output=True, text=True, errors="replace", check=False)
        if done.returncode:
            schedule(False, folder)
            raise ValueError(f"The computer's scheduler did not take it: {done.stderr.strip() or done.stdout.strip()}")


# -- the message and the switch ---------------------------------------------------------------------------------------------------


def send(address: str, text: str) -> None:
    """An address with one word after the host is an ntfy topic, which shows the text as it is; a longer one is a chat's webhook."""
    topic = len(urlsplit(address).path.strip("/").split("/")) == 1
    text = text if topic else f"PhotonTest: {text}"
    body, kind = (text, "text/plain; charset=utf-8") if topic else (json.dumps({"text": text, "content": text}), "application/json")
    urllib.request.urlopen(urllib.request.Request(address, body.encode(), {
        "Content-Type": kind, "Title": "PhotonTest", "User-Agent": "PhotonTest"}), timeout=20).close()


def switch(folder: Path, on: bool, address: str | None = None) -> str:
    """Put the evening run into the computer's scheduler or take it out; what to say. ``address`` None keeps the one there is."""
    from photontest.data import _utc_now

    state, said = read(folder), ""
    if on and address:
        host = urlsplit(address).hostname
        if urlsplit(address).scheme not in {"http", "https"} or not host:
            raise ValueError("The address for messages starts with https://, such as https://ntfy.sh/a-long-name-only-you-know")
        try:
            send(address, "The evening run is on. You hear from it when there is something to do.")
        except (OSError, ValueError) as problem:
            raise ValueError(f"{host} did not take a message ({problem}). Nothing was changed.") from None
        said = f" A first message went to {host}."
    if on:
        now = _utc_now()
        session, opens, _ = sessions(now)
        if now >= opens:  # tonight's evening is the first one, not last night's
            state.update(session=session, done=True, unsent=None)
    schedule(on, folder)
    state.update(on=on, address=state["address"] if address is None else address or None)
    write(folder, state)
    return f"The evening run is on. It starts next {next_start(folder)}.{said}" if on else "The evening run no longer starts by itself."


def next_start(folder: Path) -> str:
    """When it has something to do next."""
    from photontest.data import CLOSE_SETTLES, _utc_now, close_settles

    state, now = read(folder), _utc_now()
    session, _, close = sessions(now)
    done = state["done"] and state["session"] == session
    return f"{start_after(close + CLOSE_SETTLES if done else max(now, close_settles(pd.Timestamp(session)))):on %m/%d at %H:%M}"


# -- one start --------------------------------------------------------------------------------------------------------------------


def as_said(line: Mapping[str, Any]) -> bool:
    """Whether the last answer still holds for this line: no order was out, or the day's prices never reached it."""
    return bool(line["known"] and not line["split"] and line["now"] == line["held"] and not line["got"] and not line["paid"]
                and (line["bar"] or not line["orders"]))


def some(names: Any) -> str:
    names = list(dict.fromkeys(names))
    return ", ".join(names) if len(names) < 5 else f"{', '.join(names[:3])} and {len(names) - 3} more"


def orders(accounts: list[evening.Evening], day: str) -> str:
    count = sum(not order["attached"] for account in accounts if account.ready for order in account.book["orders"])
    return f"{count or 'no'} order{'s' * (count != 1)} for the open of {day}."


def words(folder: Path, command: str, accounts: list[evening.Evening], good: bool, day: str, late: bool) -> dict[str, str]:
    """What a person has to know after a run, each under the name that keeps it from being said twice."""
    found, again = {}, "" if late else f" Trying again at {start_after(pd.Timestamp.now(tz='UTC')):%H:%M}."
    asking = [account for account in accounts if account.asking]
    if any(account.ready and account.book["orders"] for account in accounts):
        text = orders(accounts, day)
        found[text] = text
    if asking:
        with tempfile.TemporaryDirectory() as place:  # as if the answer were y, only to count
            shutil.copy(folder / "book.json", place)
            tried = evening.make(Path(place), command, evening.load(Path(place)), "y")[0]
        what = some(line["symbol"] for account in asking for line in account.lines if not as_said(line)) or some(a.label for a in asking)
        text = f"Check {what} at your broker, then run photontest evening."
        if all(account.ready for account in tried):
            text += f" If all went as planned: {orders(tried, day)}"
        found[text] = text
    for account in accounts:
        state, _, why, *_ = account.page.splitlines()
        if state == "WAITING FOR PRICES":
            names = why.partition(": ")[0].split(", ")
            found["prices"] = (f"No sheet for the open of {day}: no" if late else "No") + f" prices of {some(names)}{' yet' * (not late)}.{again}"
        elif not account.ready and not account.asking:
            why = why.rsplit(". ", 1)[0] + "." if why.endswith(":") else why  # the page goes on with a command there
            found[account.script] = f"No sheet for {account.label}. {why[:200]}"
    if not good:
        found["frozen"] = "A frozen script got no new day. The page says why."
    return found


def alone(folder: Path, command: str) -> int:
    """What the scheduler starts every hour."""
    from photontest.data import _utc_now, close_settles

    state, now = read(folder), _utc_now()
    session, opens, _ = sessions(now)
    settles, page = close_settles(pd.Timestamp(session)), folder / "today.txt"
    if now < settles:
        return 0
    if state["session"] != session:
        state.update(session=session, done=False, missed=False, said=[], unsent=None)

    def frozen_wait() -> bool:
        return any(follow.read(path)["news"].get("waits") for path in (folder / "follow").glob("*.json"))

    books = evening.load(folder)
    by_hand = books["scripts"] and all(book["last"] == session for book in books["scripts"].values()) and not frozen_wait() and (
        page.is_file() and page.stat().st_mtime >= settles.timestamp())  # an earlier page stands on closes that moved
    if not state["done"] and not by_hand and (books["scripts"] or any((folder / "follow").glob("*.json"))):
        accounts, _, good = evening.make(folder, command, books, None)
        asking = [account for account in accounts if account.asking]
        if asking and all(as_said(line) for account in asking for line in account.lines):
            accounts, _, good = evening.make(folder, command, evening.load(folder), "y")
        late = now >= opens
        found = words(folder, command, accounts, good, f"{opens:%m/%d/%y}", late)
        if not state["missed"] and not late and found.pop("prices", None):  # the first miss is normal: Yahoo is often late
            state["missed"] = True
        new = {name: text for name, text in found.items() if name not in state["said"]}
        state["said"] += new
        state["unsent"] = " ".join(filter(None, [state["unsent"], *new.values()])) or None
        state["done"] = late or good and all(account.ready or account.asking for account in accounts) and not frozen_wait()
    elif by_hand:
        state["done"] = True
    problem = 0
    if state["unsent"] and state["address"]:
        try:
            send(state["address"], state["unsent"])
        except (OSError, ValueError) as error:  # the next start sends it
            print(f"The message could not be sent: {error}", file=sys.stderr)
            problem = 1
    if not problem:
        state["unsent"] = None
    write(folder, state | {key: read(folder)[key] for key in ("on", "address")})  # the switch may have moved meanwhile
    return problem
