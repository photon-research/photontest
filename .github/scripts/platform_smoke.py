"""After an install on a CI runner: PhotonDesk runs a backtest, the MCP server answers, the PhotonDesk icon works.

Run it with the installed PhotonTest's own Python (platforms.yml finds it):

    python platform_smoke.py desk | mcp | icon

Standard library and the installed packages only. Each check prints what it saw and exits non-zero on a failure.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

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


if __name__ == "__main__":
    from photontest.utils.stdio import utf8_pipes

    utf8_pipes()  # the paths printed here have non-ASCII letters
    {"desk": desk, "mcp": mcp, "icon": icon}[sys.argv[1]]()
