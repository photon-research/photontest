"""Smoke an installed PhotonDesk console script through HTTP and clean shutdown."""

from __future__ import annotations

import argparse
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


def _status(opener, request: urllib.request.Request) -> int:
    try:
        return opener.open(request, timeout=2).status
    except urllib.error.HTTPError as exc:
        return exc.code


def _clean_exit_codes(platform_name: str) -> set[int]:
    codes = {0, 130, -signal.SIGINT}
    if platform_name == "nt":
        # Console control events can surface either as the small handled code
        # used by some Uvicorn/Python combinations or Windows STATUS_CONTROL_C_EXIT.
        codes.update({3, 0xC000013A})
    return codes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--port", type=int, default=43219)
    args = parser.parse_args(argv)
    origin = f"http://127.0.0.1:{args.port}"
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0

    with tempfile.TemporaryDirectory(prefix="photondesk-smoke-") as data_dir:
        env = os.environ.copy()
        env["PHOTONDESK_DATA_DIR"] = data_dir
        env.pop("PHOTONDESK_EMBEDDED_AGENT", None)
        process = subprocess.Popen(
            [str(args.executable), "--no-browser", "--port", str(args.port)],
            cwd=data_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=creationflags,
        )
        try:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}),
                urllib.request.HTTPCookieProcessor(CookieJar())
            )
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    stdout, stderr = process.communicate()
                    raise RuntimeError(f"launcher exited early:\n{stdout}\n{stderr}")
                try:
                    if _status(opener, urllib.request.Request(origin + "/")) == 403:  # it answers, and asks who is there
                        break
                except OSError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("launcher did not become healthy")

            code = re.search(r"start code: (\S+)", Path(data_dir, "start.html").read_text(encoding="utf-8"))[1]
            assert _status(opener, urllib.request.Request(origin + "/start", data=f"code={code}".encode())) == 200
            assert _status(opener, urllib.request.Request(origin + "/")) == 200
            bare = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            assert _status(
                bare, urllib.request.Request(origin + "/api/health")
            ) == 403
            assert _status(
                opener,
                urllib.request.Request(
                    origin + "/api/health", headers={"Origin": origin}
                ),
            ) == 200
            assert _status(
                opener,
                urllib.request.Request(
                    origin + "/api/health", headers={"Origin": "http://evil.invalid"}
                ),
            ) == 403
            request_headers = {"Origin": origin}
            assert _status(
                opener,
                urllib.request.Request(
                    origin + "/api/capabilities",
                    headers=request_headers,
                ),
            ) == 404
            assert _status(
                opener,
                urllib.request.Request(
                    origin + "/api/capabilities/preflight",
                    data=b"{}",
                    headers={**request_headers, "Content-Type": "application/json"},
                    method="POST",
                ),
            ) == 404
            with opener.open(
                urllib.request.Request(
                    origin + "/api/sessions/agent/capability",
                    headers=request_headers,
                ),
                timeout=2,
            ) as response:
                agent_capability = json.load(response)
            assert agent_capability["status"] == "disabled"
            print(
                "installed PhotonDesk launch, assets, access gate, removed generic "
                "capabilities, default-disabled copilot, and health: PASS"
            )
        finally:
            if process.poll() is None:
                if os.name == "nt":
                    process.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=5)
            # Windows reports a handled CTRL_BREAK as exit code 3 after Uvicorn's
            # lifespan shutdown; POSIX SIGINT commonly reports 0, 130, or -2.
            clean_codes = _clean_exit_codes(os.name)
            if process.returncode not in clean_codes:
                stdout, stderr = process.communicate()
                raise RuntimeError(
                    f"launcher did not shut down cleanly ({process.returncode}):\n"
                    f"{stdout}\n{stderr}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
