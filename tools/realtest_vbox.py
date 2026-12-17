#!/usr/bin/env python3
"""Run a small RealTest research bundle in an existing Windows VirtualBox guest.

No VM/configuration changes, shared folder, Windows Python, or service required.
Credentials stay in an existing local password file, never in command arguments.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path, PureWindowsPath
import subprocess
import sys
import uuid

POWERSHELL = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"


class BridgeError(RuntimeError):
    pass


def ps_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def relative_file(value: str) -> Path:
    win = PureWindowsPath(value)
    path = Path(value)
    if not value or path.is_absolute() or win.drive or win.root or "\\" in value:
        raise BridgeError(f"Expected a portable relative file path: {value!r}")
    if any(part in {"..", "."} for part in value.split("/")) or any(c in value for c in ':*?"<>|'):
        raise BridgeError(f"Invalid bundle file path: {value!r}")
    return path


class Guest:
    def __init__(self, vm: str, user: str, password_file: Path):
        self.vm, self.user, self.password_file = vm, user, password_file.expanduser()

    def command(self, operation: str, *args: str, timeout: int = 40) -> str:
        if not self.password_file.is_file():
            raise BridgeError(f"Missing existing password file: {self.password_file}")
        command = ["VBoxManage", "guestcontrol", self.vm, operation,
                   "--username", self.user, "--passwordfile", str(self.password_file),
                   "--quiet", *args]
        try:
            result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                    text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise BridgeError(f"VirtualBox {operation} timed out; no automatic retry") from exc
        if result.returncode:
            if "not able to logon" in result.stderr:
                raise BridgeError("Windows rejected the saved guest login. Refresh the existing "
                                  "password file locally; do not put the password in chat.")
            raise BridgeError(f"VirtualBox {operation} failed: {result.stderr.strip()[:1500]}")
        return result.stdout.strip()

    def powershell(self, source: str, timeout: int = 30) -> dict:
        source = "$ErrorActionPreference='Stop'; " + source
        encoded = base64.b64encode(source.encode("utf-16le")).decode()
        output = self.command("run", "--timeout", str(timeout * 1000), "--exe", POWERSHELL,
                              "--", "powershell", "-NoProfile", "-NonInteractive",
                              "-EncodedCommand", encoded, timeout=timeout + 10)
        try:
            return json.loads(output.lstrip("\ufeff"))
        except ValueError as exc:
            raise BridgeError("Windows returned no valid JSON result; inspect guest access") from exc


def doctor(guest: Guest, executable: str) -> dict:
    return guest.powershell("$exe=" + ps_literal(executable) + r""";
$exists=Test-Path -LiteralPath $exe -PathType Leaf;
[pscustomobject]@{
  guest_access='ok'; executable=$exe; exists=$exists;
  version=$(if($exists){(Get-Item -LiteralPath $exe).VersionInfo.FileVersion}else{$null});
  running=@(Get-Process RealTest -ErrorAction SilentlyContinue | Select-Object Id,Path)
} | ConvertTo-Json -Depth 4 -Compress
""")


def validate_bundle(bundle: Path, script: str, expected: list[str]) -> list[Path]:
    if not bundle.is_dir():
        raise BridgeError("Bundle must be a directory containing only this test's inputs")
    script_path = relative_file(script)
    expected_paths = [relative_file(name) for name in expected]
    if not (bundle / script_path).is_file() or script_path.suffix.lower() != ".rts":
        raise BridgeError("Script must name an existing .rts file inside the bundle")
    files = []
    windows_names: set[str] = set()
    for item in bundle.rglob("*"):
        if item.is_symlink():
            raise BridgeError("Bundle symlinks are unsupported; copy the intended input file")
        if item.is_file():
            name = relative_file(item.relative_to(bundle).as_posix()).as_posix()
            if name.casefold() in windows_names:
                raise BridgeError("Bundle filenames collide on case-insensitive Windows")
            windows_names.add(name.casefold())
            files.append(item)
    if any(name.as_posix().casefold() in windows_names for name in expected_paths):
        raise BridgeError("Expected exports already exist in the input bundle; use fresh inputs")
    if any(name.as_posix().casefold() == "native-run.json" for name in expected_paths):
        raise BridgeError("native-run.json is reserved for the collected run record")
    if not expected_paths or len({name.as_posix().casefold() for name in expected_paths}) != len(expected_paths):
        raise BridgeError("Specify at least one unique expected export")
    return sorted(files)


def native_script(root: str, executable: str, script: str, timeout: int) -> str:
    return ("$root=" + ps_literal(root) + ";$exe=" + ps_literal(executable)
            + ";$script=Join-Path $root " + ps_literal(script.replace("/", "\\"))
            + ";$limit=" + str(timeout) + r""";
$work=Split-Path -Parent $exe;
$steps=@(); $status='commands_completed';
function Read-Log($path) { if(Test-Path -LiteralPath $path){[IO.File]::ReadAllText($path)}else{''} }
function Log-Delta($before,$after) { if($after.StartsWith($before)){$after.Substring($before.Length)}else{$after} }
if(Get-Process RealTest -ErrorAction SilentlyContinue){throw 'RealTest is already running; leave that session untouched'}
foreach($mode in @('parse','import','test')) {
  $batch=Join-Path $work 'batchlog.txt'; $errorLog=Join-Path $work 'errorlog.txt';
  $beforeBatch=Read-Log $batch; $beforeError=Read-Log $errorLog;
  $process=Start-Process -FilePath $exe -WorkingDirectory $work -PassThru -ArgumentList @('-define','research',('-'+$mode),('"'+$script+'"'));
  $finished=$process.WaitForExit($limit*1000);
  if(-not $finished){ & taskkill.exe /PID $process.Id /T /F | Out-Null; $status='timeout' }
  if($finished){$process.Refresh(); $exitCode=$process.ExitCode}else{$exitCode=$null}
  $batchDelta=Log-Delta $beforeBatch (Read-Log $batch);
  $errorDelta=Log-Delta $beforeError (Read-Log $errorLog);
  $steps += [pscustomobject]@{mode=$mode; exit_code=$exitCode; batchlog=$batchDelta; errorlog=$errorDelta};
  if(-not $finished -or $exitCode -ne 0 -or -not [string]::IsNullOrWhiteSpace($errorDelta)){
    if($status -ne 'timeout'){$status='native_error'}; break
  }
}
[pscustomobject]@{status=$status; steps=$steps; guest_directory=$root} | ConvertTo-Json -Depth 5 -Compress
""")


def run_bundle(guest: Guest, args: argparse.Namespace) -> dict:
    bundle = args.bundle.resolve()
    files = validate_bundle(bundle, args.script, args.expect)
    if args.output.exists():
        raise BridgeError("Output directory already exists; choose a new directory")
    install = doctor(guest, args.executable)
    if not install["exists"]:
        raise BridgeError("RealTest executable not found; specify its actual Windows path")
    if str(install["version"]).strip() != args.expected_version:
        raise BridgeError(f"RealTest version mismatch: expected {args.expected_version}, "
                          f"found {install['version']}; no run started")
    if install["running"]:
        raise BridgeError("RealTest is already running; no run started and no process stopped")
    root = guest.powershell("$p=Join-Path $env:TEMP "
                           + ps_literal("photontest-native-" + uuid.uuid4().hex)
                           + ";New-Item -ItemType Directory -Path $p | Out-Null;"
                           + "@{directory=$p} | ConvertTo-Json -Compress")["directory"]
    args.output.mkdir(parents=True, exist_ok=False)
    record = {"status": "staging", "installation": install, "guest_directory": root}
    try:
        for file in files:
            target = str(PureWindowsPath(root) / file.relative_to(bundle).as_posix())
            parent = str(PureWindowsPath(target).parent)
            guest.command("mkdir", "--parents", parent)
            guest.command("copyto", "--target-directory", parent, str(file))
        record.update(guest.powershell(native_script(root, args.executable, args.script, args.timeout),
                                      timeout=3 * args.timeout + 30))
        # Exact filenames from the fresh guest directory, not an install-wide glob.
        if record["status"] == "commands_completed":
            for name in args.expect:
                output = args.output / relative_file(name)
                output.parent.mkdir(parents=True, exist_ok=True)
                guest.command("copyfrom", str(PureWindowsPath(root) / name), str(output))
            record["status"] = "outputs_collected"
            record["exports"] = args.expect
            record["verification"] = "Native logs and comparison assertions still determine semantic success"
    except (BridgeError, OSError) as exc:
        record["status"] = "bridge_error"
        record["error"] = str(exc)
    finally:
        (args.output / "native-run.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vm", default="p1g7_win11_clean")
    parser.add_argument("--user", default="user")
    parser.add_argument("--password-file", type=Path, default=Path.home()/".config/vbox-clip/passwd")
    parser.add_argument("--executable", default=r"C:\RealTest\RealTest.exe")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    run = commands.add_parser("run")
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument("--script", required=True)
    run.add_argument("--expect", action="append", required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--expected-version", default="2.0.99.22")
    run.add_argument("--timeout", type=int, default=120, help="Seconds per RealTest command")
    args = parser.parse_args(argv)
    try:
        if args.command == "run" and not 1 <= args.timeout <= 3600:
            raise BridgeError("Timeout must be between 1 and 3600 seconds")
        guest = Guest(args.vm, args.user, args.password_file)
        result = doctor(guest, args.executable) if args.command == "doctor" else run_bundle(guest, args)
        # Raw native logs stay in native-run.json rather than flooding agent output.
        print(json.dumps({k: v for k, v in result.items() if k != "steps"}, indent=2))
        return 0 if (args.command == "doctor" and result["exists"]) or result.get("status") == "outputs_collected" else 2
    except (BridgeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
