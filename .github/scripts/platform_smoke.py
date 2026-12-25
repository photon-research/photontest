"""After an install on a CI runner: PhotonDesk runs a backtest, its page works in a browser, the MCP server answers, the
PhotonDesk icon works.

Run it with the installed PhotonTest's own Python (platforms.yml finds it):

    python platform_smoke.py desk | page | mcp | icon

Standard library and the installed packages only; `page` also needs playwright and the runner's Chrome. Each check prints what it saw and exits non-zero on a failure.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import signal
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from threading import Thread
from urllib.parse import quote

SCRIPTS = Path(sysconfig.get_path("scripts"))


def command(name: str) -> str:
    return str(SCRIPTS / (name + ".exe" if os.name == "nt" else name))


def wait_for_desk(seconds: float = 120):
    from photontest_mcp.desk_bridge import DeskBridge

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        bridge = DeskBridge.discover()
        if bridge is not None:
            return bridge
        time.sleep(0.5)
    raise SystemExit(f"PhotonDesk did not answer within {seconds:.0f} s")


def stop_desk() -> None:
    from photontest_mcp.desk_bridge import runtime_path

    try:
        pid = json.loads(runtime_path().read_text(encoding="utf-8"))["pid"]
        os.kill(pid, signal.SIGTERM)  # on Windows: TerminateProcess
    except (OSError, ValueError, KeyError) as exc:
        print(f"stop: {exc}")


def desk() -> None:
    server = subprocess.Popen([command("photondesk"), "--no-browser"])
    bridge = None
    try:
        bridge = wait_for_desk()
        print("Desk up:", bridge.url)
        again = subprocess.run([command("photondesk"), "--no-browser"], capture_output=True, text=True, timeout=60)
        assert again.returncode == 0 and "already running" in again.stdout, (again.returncode, again.stdout,
                                                                              again.stderr)
        print("second start reused it:", again.stdout.strip())
        starter = bridge.request("POST", "/api/library/starter", {}, timeout=120)
        print("starter script:", starter["origin_path"])
        run = bridge.request("POST", "/api/rts/run", {"path": starter["origin_path"],
                                                      "engine_options": {"core": "rust_only"}}, timeout=120)
        result = bridge.get_run(run["id"], part="metrics", wait_s=600)
        print("run:", result["status"], result.get("error_message") or "",
              json.dumps(result.get("metrics"), default=str)[:300])
        if result["status"] != "completed":
            for entry in (bridge.request("GET", "/api/rts/runs/" + run["id"]).get("logs") or [])[-30:]:
                print("  log:", json.dumps(entry)[:2000])
        assert result["status"] == "completed", result
    finally:
        if bridge is not None:
            stop_desk()  # the Python process itself: on Windows photondesk.exe is only a launcher in front of it
        server.terminate()
        server.wait(timeout=60)


class LiveServer(BaseHTTPRequestHandler):
    """What PhotonLive answers for one book, at the address and with the token PhotonDesk uses by default."""

    TOKEN = "platform-smoke"
    BOOK = {"deployment_id": "smoke-1", "name": "Smoke book", "portfolio_ref": "/books/smoke.rts", "broker_ref": "paper",
            "account_ref": "SMOKE", "mode": "paper", "state": "active", "schedule_rule": {}, "execution_policy": {},
            "risk_policy": {}, "created_at": "2026-01-02T00:00:00+00:00", "updated_at": "2026-01-02T00:00:00+00:00"}
    ACCOUNT = {"deployment_id": "smoke-1", "expected_account_ref": "SMOKE", "positions": [], "orders": [],
               "account": {"account_id": "SMOKE", "equity": 100000.0, "cash": 100000.0, "buying_power": 100000.0,
                           "currency": "USD", "timestamp": "2026-01-02T00:00:00+00:00"}}
    ANSWERS = {
        "/health": {"status": "ok", "kill_switch_active": False, "connected_brokers": ["paper"]},
        "/status": {"ready": True, "kill_switch_active": False, "per_deployment": [],
                    "deployments": {"total": 1, "active": 1, "disabled": 0, "halted": 0}},
        "/deployments": [BOOK], "/deployments/smoke-1": BOOK, "/deployments/smoke-1/account": ACCOUNT,
        "/deployments/smoke-1/execution-state": {"deployment_id": "smoke-1", "state": "active", "reason": ""},
        "/alerts": {"alerts": [], "count": 0}, "/runs": [], "/deployments/smoke-1/held-orders": {"held": []}, "/deployments/smoke-1/days": {"days": []}}

    def do_GET(self):
        path = self.path.partition("?")[0]
        known = self.headers.get("Authorization") == f"Bearer {self.TOKEN}"
        body = json.dumps(self.ANSWERS.get(path, {"detail": "not in this stub"}) if known else {"detail": "Unauthorized"}).encode()
        self.send_response(401 if not known else 200 if path in self.ANSWERS else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def page() -> None:
    """In a real browser: the private start page signs it in, Test runs a script, and Live shows a book of a server.

    A copy without the live part (the public package) must show no Live button instead."""
    from photondesk.config import START_PAGE
    from playwright.sync_api import expect, sync_playwright

    address = os.environ.get("PHOTONTEST_LIVE_DAEMON_URL", "http://127.0.0.1:8765")  # as PhotonDesk itself
    live = ThreadingHTTPServer(("127.0.0.1", int(address.rpartition(":")[2])), LiveServer)
    Thread(target=live.serve_forever, daemon=True).start()
    os.environ["PHOTONTEST_LIVE_API_TOKEN"] = LiveServer.TOKEN
    server = subprocess.Popen([command("photondesk"), "--no-browser"])
    bridge = None
    try:
        bridge = wait_for_desk()
        has_live = bridge.request("GET", "/api/health")["live_routes"]
        starter = bridge.request("POST", "/api/library/starter", {}, timeout=120)

        def finished() -> int:
            session = bridge.request("GET", "/api/library/session?path=" + quote(starter["origin_path"]))
            runs = bridge.request("GET", f"/api/sessions/{session['id']}/runs") if session else []
            return sum(run["status"] == "completed" for run in runs)

        with sync_playwright() as playwright:
            tab = playwright.chromium.launch(channel="chrome").new_page(viewport={"width": 1366, "height": 768})
            tab.set_default_timeout(60_000)
            tab.on("pageerror", lambda error: print("page error:", error))
            before = finished()
            try:
                tab.goto(START_PAGE.as_uri())
                expect(tab.get_by_role("button", name="Scripts", exact=True)).to_be_visible(timeout=60_000)
                print("signed in at", tab.url)
                tab.get_by_text(Path(starter["origin_path"]).stem).first.click()
                expect(tab.get_by_test_id("rts-run-test")).to_be_enabled(timeout=300_000)  # a first start runs it by itself
                tab.get_by_test_id("rts-run-test").click()
                deadline = time.monotonic() + 300
                while finished() == before:  # the `desk` check left a run: only a new one counts
                    assert time.monotonic() < deadline, "the Test pressed in the page did not finish"
                    time.sleep(0.5)
                expect(tab.get_by_role("tab", name="Trades")).to_be_visible()
                print("Test ran in the page: finished runs", before, "->", finished())
                button = tab.get_by_title("Live Trading")
                if has_live:
                    button.click()
                    tab.get_by_text("Smoke book").first.click()
                    expect(tab.get_by_text("smoke.rts")).to_be_visible()
                    print("Live shows the server's book")
                else:
                    expect(button).to_have_count(0)
                    print("no live part, no Live button")
            finally:
                tab.screenshot(path="platform-page.png")
    finally:
        if bridge is not None:
            stop_desk()
        server.terminate()
        server.wait(timeout=60)


def mcp() -> None:
    server = subprocess.Popen([command("photontest"), "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, encoding="utf-8")

    def ask(message_id: int, method: str, params: dict) -> dict:
        server.stdin.write(json.dumps({"jsonrpc": "2.0", "id": message_id, "method": method, "params": params}) + "\n")
        server.stdin.flush()
        while True:
            line = server.stdout.readline()
            if not line:
                raise SystemExit(f"the MCP server closed during {method}")
            reply = json.loads(line)
            if reply.get("id") == message_id:
                assert "error" not in reply, reply
                return reply["result"]

    try:
        info = ask(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                     "clientInfo": {"name": "platform-smoke", "version": "1"}})
        print("MCP server:", info["serverInfo"])
        server.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        server.stdin.flush()
        tools = [tool["name"] for tool in ask(2, "tools/list", {})["tools"]]
        print(len(tools), "tools")
        assert "run_quickstart" in tools, tools
        called = ask(3, "tools/call", {"name": "run_quickstart", "arguments": {"offline": True}})
        text = called["content"][0]["text"]
        print("run_quickstart:", text[:300])
        assert not called.get("isError"), text
    finally:
        server.stdin.close()
        server.wait(timeout=60)


def icon() -> None:
    # The icon starts PhotonDesk outside this job's environment (Explorer, Terminal), so with its default data folder.
    os.environ.pop("PHOTONDESK_DATA_DIR", None)
    added = subprocess.run([command("photontest"), "shortcut"], capture_output=True, text=True, check=True)
    print(added.stdout.strip())
    if sys.platform == "win32":
        programs = subprocess.run(["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Programs')"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        os.startfile(Path(programs) / "PhotonDesk.lnk")
    elif sys.platform == "darwin":
        app = Path.home() / "Applications" / "PhotonDesk.app"
        signature = subprocess.run(["codesign", "-dv", str(app)], capture_output=True, text=True)
        print("codesign:", signature.stderr.strip().replace("\n", " | "))
        assert signature.returncode == 0, signature.stderr
        subprocess.run(["open", str(app)], check=True)
    if sys.platform in ("win32", "darwin"):
        bridge = wait_for_desk()
        print("the icon started PhotonDesk:", bridge.url)
        stop_desk()
    removed = subprocess.run([command("photontest"), "shortcut", "--remove"], capture_output=True, text=True,
                             check=True)
    print(removed.stdout.strip())
    assert "nothing to remove" not in removed.stdout


def evening() -> None:
    """The computer's scheduler takes the evening run, starts it, and lets go of it."""
    folder = Path.home() / "PhotonTest" / "evening"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "book.json").write_text('{"scripts": {"dip.rts": {"last": null}}, "yours": {}}')
    print(subprocess.run([command("photontest"), "evening", "--auto"], capture_output=True, text=True, check=True).stdout.strip())
    shell = ["powershell", "-NoProfile", "-Command"]
    there, start = ([*shell, "Get-ScheduledTask photontest-evening | Format-List *"], [*shell, "Start-ScheduledTask photontest-evening"]
                    ) if sys.platform == "win32" else (["launchctl", "print", f"gui/{os.getuid()}/photontest-evening"],
                                                       ["launchctl", "kickstart", f"gui/{os.getuid()}/photontest-evening"])
    print(subprocess.run(there, capture_output=True, text=True, check=True).stdout[:1500])
    before = (folder / "alone.json").stat().st_mtime_ns
    subprocess.run(start, check=True)
    for _ in range(120):
        if (folder / "alone.json").stat().st_mtime_ns != before:
            break
        time.sleep(1)
    else:
        raise SystemExit("the scheduler did not start the evening run")
    print("the scheduler started the evening run:", (folder / "alone.json").read_text().replace("\n", ""))
    print(subprocess.run([command("photontest"), "evening", "--stop"], capture_output=True, text=True, check=True).stdout.strip())
    assert subprocess.run(there, capture_output=True, text=True).returncode != 0, "the entry is still there"


if __name__ == "__main__":
    from photontest.utils.stdio import utf8_pipes

    utf8_pipes()  # the paths printed here have non-ASCII letters
    {"desk": desk, "page": page, "mcp": mcp, "icon": icon, "evening": evening}[sys.argv[1]]()
