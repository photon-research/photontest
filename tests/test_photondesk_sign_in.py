"""Who gets PhotonDesk's key: a browser that read this user's private start page, and nobody else."""
from __future__ import annotations

from http.cookiejar import CookieJar
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener

import pytest

from tests.test_photondesk_runtime_discovery import _use_desk_backend

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = [sys.executable, "-c", "from photondesk.launcher import main; raise SystemExit(main())"]


class Browser:
    """Requests with a cookie jar, as one browser profile."""

    def __init__(self):
        self.jar = CookieJar()
        self.opener = build_opener(ProxyHandler({}), HTTPCookieProcessor(self.jar))

    def ask(self, url, data=None, origin=None):
        request = Request(url, data=urlencode(data).encode() if data is not None else None,
                          headers={"Origin": origin} if origin else {})
        try:
            with self.opener.open(request, timeout=10) as answer:
                return answer.status, answer.read().decode()
        except HTTPError as exc:
            return exc.code, exc.read().decode()


@pytest.fixture
def desk(tmp_path):
    """``start(*arguments)`` runs the installed launcher; gives (address, its start page, the process)."""
    processes = []
    env = {**os.environ, "PHOTONDESK_DATA_DIR": str(tmp_path), "PHOTONDESK_DB_PATH": str(tmp_path / "photondesk.db"),
           "PYTHONPATH": os.pathsep.join([str(ROOT / "photondesk" / "backend"), str(ROOT)]), "BROWSER": "true"}

    def start(*arguments, port=None):
        if port is None:
            with socket.create_server(("127.0.0.1", 0)) as free:
                port = free.getsockname()[1]
        log = tmp_path / f"desk{len(processes)}.log"
        with log.open("w") as out:
            processes.append(subprocess.Popen([*LAUNCH, "--port", str(port), "--no-browser", *arguments], env=env,
                                              stdin=subprocess.DEVNULL, stdout=out, stderr=out))
        deadline = time.monotonic() + 60
        while "startup complete" not in log.read_text():
            assert processes[-1].poll() is None and time.monotonic() < deadline, log.read_text()
            time.sleep(0.2)
        return f"http://127.0.0.1:{port}", tmp_path / "start.html", processes[-1], log

    yield start
    for process in processes:
        process.kill()
        process.wait(20)


def _code(page: Path) -> str:
    return re.search(r"start code: (\S+)", page.read_text(encoding="utf-8").splitlines()[0])[1]


def test_the_address_alone_opens_nothing(desk, tmp_path):
    address, page, _, log = desk()
    stranger = Browser()
    for path in ("/", "/?session=1", "/some/page", "/start"):
        status, text = stranger.ask(address + path)
        assert status == 403 and "PhotonDesk" in text and "start code" in text and _code(page) not in text
    assert not list(stranger.jar) and stranger.ask(address + "/api/health")[0] == 403
    assert stranger.ask(address + "/start", {"code": "guessed"})[0] == 403
    assert stranger.ask(address + "/start", {})[0] == 403 and not list(stranger.jar)
    if os.name != "nt":
        assert stat.S_IMODE(page.stat().st_mode) == 0o600
    code, printed = _code(page), log.read_text()
    assert str(page) in printed and code not in printed and address in printed


def test_the_start_page_signs_a_browser_in_once(desk):
    address, page, process, log = desk()
    first = page.read_text(encoding="utf-8")
    code = _code(page)
    assert f'action="{address}/start"' in first and f'value="{code}"' in first
    mine, other = Browser(), Browser()
    status, _ = mine.ask(address + "/start", {"code": code}, origin="null")  # what a browser sends from a file
    assert status == 200
    (cookie,) = mine.jar
    assert cookie.has_nonstandard_attr("HttpOnly") and cookie.expires > time.time() + 86400  # a bookmark tomorrow, too
    for path in ("/", "/?session=1"):
        status, text = mine.ask(address + path)
        assert status == 200 and '<div id="root"' in text
    assert mine.ask(address + "/api/health")[0] == 200
    assert other.ask(address + "/start", {"code": code})[0] == 403  # used
    assert _code(page) != code and other.ask(address + "/start", {"code": _code(page)})[0] == 200  # the icon again
    assert mine.ask(address + "/api/health")[0] == 200
    assert code not in log.read_text() and cookie.value not in log.read_text()
    if os.name != "nt":
        process.send_signal(signal.SIGINT)  # Ctrl+C
        process.wait(20)
        assert not page.exists()


def test_a_restart_and_a_second_desk(desk):
    """A new start has a new key. A second Desk of the same user shares it: one cookie serves both ports."""
    address, page, process, _ = desk()
    browser = Browser()
    browser.ask(address + "/start", {"code": _code(page)})
    second, page, _, _ = desk()
    browser.ask(second + "/start", {"code": _code(page)})
    assert browser.ask(address + "/api/health")[0] == browser.ask(second + "/api/health")[0] == 200


def test_after_a_restart_the_old_key_opens_nothing(desk):
    address, page, process, _ = desk()
    browser = Browser()
    browser.ask(address + "/start", {"code": _code(page)})
    process.terminate()
    process.wait(20)
    again, page, _, _ = desk(port=int(address.rsplit(":", 1)[1]))
    assert again == address and browser.ask(address + "/api/health")[0] == 403 and browser.ask(address)[0] == 403
    assert browser.ask(address + "/start", {"code": _code(page)})[0] == 200 and browser.ask(address)[0] == 200


def test_the_browser_is_given_the_private_page(monkeypatch, tmp_path, capsys):
    _use_desk_backend(monkeypatch)
    from photondesk import config, launcher, runtime

    monkeypatch.setattr(config, "START_PAGE", tmp_path / "start.html")
    with runtime.start_page("http://127.0.0.1:4321"):
        assert launcher._to_open("http://127.0.0.1:4321") == (tmp_path / "start.html").as_uri()
        assert launcher._to_open("http://127.0.0.1:3201") == "http://127.0.0.1:3201"  # the development launcher's own
        code = _code(tmp_path / "start.html")
        assert not runtime.use_start_code("", "http://127.0.0.1:4321") and _code(tmp_path / "start.html") == code
    assert not (tmp_path / "start.html").exists()
