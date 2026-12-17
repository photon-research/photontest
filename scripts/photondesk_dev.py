#!/usr/bin/env python3
"""Run the PhotonDesk backend and frontend dev servers from one command.

This is the source-tree developer launcher. PhotonDesk is included in the MIT
core distribution; use this helper for the repository frontend/backend workflow
rather than a root package console script.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
import secrets
import signal
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKEND_HOST = "127.0.0.1"
DEFAULT_BACKEND_PORT = 3200
DEFAULT_FRONTEND_HOST = "127.0.0.1"
DEFAULT_FRONTEND_PORT = 3201


@dataclass(frozen=True)
class ProcessSpec:
    name: str
    cwd: Path
    argv: list[str]
    env: dict[str, str]


def _with_path(value: str, existing: str | None) -> str:
    if not existing:
        return value
    parts = existing.split(os.pathsep)
    return existing if value in parts else os.pathsep.join([value, existing])


def _base_env_with_paths(
    repo_root: Path,
    backend_dir: Path,
    base_env: Mapping[str, str] | None,
) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    pythonpath = env.get("PYTHONPATH")
    pythonpath = _with_path(str(repo_root), pythonpath)
    pythonpath = _with_path(str(backend_dir), pythonpath)
    env["PYTHONPATH"] = pythonpath
    return env


def resolve_npm_executable(
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve npm to the platform launcher accepted by ``Popen(shell=False)``."""
    search_env = os.environ if env is None else env
    executable = shutil.which("npm", path=search_env.get("PATH"))
    if executable is None:
        raise FileNotFoundError(
            "npm executable not found on PATH; install Node.js and npm, "
            "then restart the terminal"
        )
    return executable


def validate_node_version(env: Mapping[str, str]) -> None:
    """Check Vite's Node requirement before either dev process is started."""
    node = shutil.which("node", path=env.get("PATH"))
    requirement = "PhotonDesk requires Node.js 20.19+ or 22.12+; activate a supported Node version"
    if node is None:
        raise RuntimeError(requirement)
    result = subprocess.run([node, "--version"], env=dict(env), capture_output=True,
                            text=True, check=True, timeout=10)
    version = tuple(int(part) for part in result.stdout.strip().lstrip("v").split(".")[:2])
    if not ((version[0] == 20 and version[1] >= 19) or version >= (22, 12)):
        raise RuntimeError(requirement)


def build_process_specs(
    *,
    repo_root: Path = REPO_ROOT,
    python_executable: str | None = None,
    npm_executable: str | None = None,
    backend_host: str = DEFAULT_BACKEND_HOST,
    backend_port: int = DEFAULT_BACKEND_PORT,
    frontend_host: str = DEFAULT_FRONTEND_HOST,
    frontend_port: int = DEFAULT_FRONTEND_PORT,
    include_backend: bool = True,
    include_frontend: bool = True,
    base_env: Mapping[str, str] | None = None,
    capability: str | None = None,
) -> list[ProcessSpec]:
    """Return the backend/frontend process specs without starting anything."""
    repo_root = repo_root.resolve()
    backend_dir = repo_root / "photondesk" / "backend"
    frontend_dir = repo_root / "photondesk" / "frontend"
    python_executable = python_executable or sys.executable

    env = _base_env_with_paths(repo_root, backend_dir, base_env)
    env["PHOTONDESK_BACKEND_HOST"] = str(backend_host)
    env["PHOTONDESK_BACKEND_PORT"] = str(int(backend_port))
    env["PHOTONDESK_FRONTEND_PORT"] = str(int(frontend_port))
    capability = capability or secrets.token_urlsafe(32)
    env.update(
        {
            "PHOTONDESK_CAPABILITY_TOKEN": capability,
            "PHOTONDESK_ALLOWED_HOST": f"{backend_host}:{int(backend_port)}",
            "PHOTONDESK_ORIGIN": f"http://{frontend_host}:{int(frontend_port)}",
            "PHOTONDESK_DEV_PROXY_CAPABILITY": capability,
        }
    )

    specs: list[ProcessSpec] = []
    if include_backend:
        specs.append(
            ProcessSpec(
                name="backend",
                cwd=backend_dir,
                argv=[
                    python_executable,
                    "-m",
                    "uvicorn",
                    "photondesk.main:app",
                    "--host",
                    str(backend_host),
                    "--port",
                    str(int(backend_port)),
                    "--reload",
                ],
                env=dict(env),
            )
        )
    if include_frontend:
        npm_executable = npm_executable or resolve_npm_executable(env)
        specs.append(
            ProcessSpec(
                name="frontend",
                cwd=frontend_dir,
                argv=[
                    npm_executable,
                    "run",
                    "dev",
                    "--",
                    "--host",
                    str(frontend_host),
                    "--port",
                    str(int(frontend_port)),
                ],
                env=dict(env),
            )
        )
    return specs


def validate_process_specs(specs: Sequence[ProcessSpec]) -> None:
    if not specs:
        raise ValueError("At least one of backend or frontend must be enabled")
    for spec in specs:
        if not spec.cwd.is_dir():
            raise FileNotFoundError(f"{spec.name} directory not found: {spec.cwd}")
        if spec.name == "frontend" and not (spec.cwd / "package.json").is_file():
            raise FileNotFoundError(f"frontend package.json not found: {spec.cwd / 'package.json'}")
        if spec.name == "backend" and not (spec.cwd / "photondesk" / "main.py").is_file():
            raise FileNotFoundError(f"backend app not found: {spec.cwd / 'photondesk' / 'main.py'}")


def _shell_quote(argv: Sequence[str]) -> str:
    return " ".join(_quote_arg(arg) for arg in argv)


def _quote_arg(arg: str) -> str:
    if not arg:
        return "''"
    safe = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./:=+-")
    if all(ch in safe for ch in arg):
        return arg
    return "'" + arg.replace("'", "'\"'\"'") + "'"


def print_plan(
    specs: Sequence[ProcessSpec],
    *,
    backend_host: str,
    backend_port: int,
    frontend_host: str,
    frontend_port: int,
) -> None:
    print("PhotonDesk dev launcher")
    print(f"Backend:  http://{backend_host}:{backend_port}")
    print(f"Frontend: http://{frontend_host}:{frontend_port}")
    for spec in specs:
        print(f"[{spec.name}] cd {spec.cwd}")
        print(f"[{spec.name}] {_shell_quote(spec.argv)}")


def start_processes(specs: Sequence[ProcessSpec]) -> list[subprocess.Popen[bytes]]:
    procs: list[subprocess.Popen[bytes]] = []
    try:
        for spec in specs:
            print(f"Starting {spec.name}: {_shell_quote(spec.argv)}", flush=True)
            procs.append(subprocess.Popen(spec.argv, cwd=spec.cwd, env=spec.env))
        return procs
    except BaseException:
        stop_processes(procs)
        raise


def stop_processes(procs: Sequence[subprocess.Popen[bytes]]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    deadline = time.monotonic() + 5.0
    for proc in procs:
        if proc.poll() is not None:
            continue
        remaining = max(0.0, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            proc.kill()
    for proc in procs:
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def wait_for_processes(procs: Sequence[subprocess.Popen[bytes]]) -> int:
    try:
        while True:
            for proc in procs:
                code = proc.poll()
                if code is not None:
                    return int(code)
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nStopping PhotonDesk dev servers...", file=sys.stderr)
        return 130


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run PhotonDesk backend + frontend dev servers")
    p.add_argument("--backend-host", default=DEFAULT_BACKEND_HOST)
    p.add_argument("--backend-port", type=int, default=DEFAULT_BACKEND_PORT)
    p.add_argument("--frontend-host", default=DEFAULT_FRONTEND_HOST)
    p.add_argument("--frontend-port", type=int, default=DEFAULT_FRONTEND_PORT)
    p.add_argument("--backend-only", action="store_true", help="start only the FastAPI backend")
    p.add_argument("--frontend-only", action="store_true", help="start only the Vite frontend")
    p.add_argument("--dry-run", action="store_true", help="print commands without starting servers")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    include_backend = not args.frontend_only
    include_frontend = not args.backend_only
    if args.backend_only and args.frontend_only:
        raise SystemExit("--backend-only and --frontend-only are mutually exclusive")

    specs = build_process_specs(
        backend_host=args.backend_host,
        backend_port=args.backend_port,
        frontend_host=args.frontend_host,
        frontend_port=args.frontend_port,
        include_backend=include_backend,
        include_frontend=include_frontend,
    )
    validate_process_specs(specs)
    print_plan(
        specs,
        backend_host=args.backend_host,
        backend_port=args.backend_port,
        frontend_host=args.frontend_host,
        frontend_port=args.frontend_port,
    )
    if args.dry_run:
        return 0

    if include_frontend:
        frontend = next(spec for spec in specs if spec.name == "frontend")
        try:
            validate_node_version(frontend.env)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from None
    discovery = nullcontext()
    if include_backend:
        # The source launcher also works without an installed backend package.
        backend_dir = str(REPO_ROOT / "photondesk" / "backend")
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)
        from photondesk.runtime import runtime_file

        backend = next(spec for spec in specs if spec.name == "backend")
        discovery = runtime_file(
            url=f"http://{args.backend_host}:{args.backend_port}",
            port=args.backend_port,
            capability=backend.env["PHOTONDESK_CAPABILITY_TOKEN"],
            origin=backend.env["PHOTONDESK_ORIGIN"],
        )
    procs = start_processes(specs)
    try:
        with discovery:
            return wait_for_processes(procs)
    finally:
        stop_processes(procs)


def raise_system_exit() -> None:
    raise SystemExit(143)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda _signum, _frame: raise_system_exit())
    raise SystemExit(main())
