"""`photontest shortcut`: add (or remove) a PhotonDesk icon, so PhotonDesk starts with a click.

Windows: Start menu and Desktop shortcuts. macOS: PhotonDesk in ~/Applications (an AppleScript applet made on this
Mac, so macOS does not treat it as downloaded). Linux: an entry in the desktop's app menu. Each starts PhotonDesk in a
terminal window: the window shows it is running, and closing it stops PhotonDesk. The installers run this command.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Sequence

NAME = "PhotonDesk"


def _photondesk() -> Path:
    """The photondesk launcher installed beside this Python (works before its folder is on PATH)."""
    return Path(sysconfig.get_path("scripts")) / ("photondesk.exe" if os.name == "nt" else "photondesk")


def _static(name: str) -> Path:
    import photondesk

    return Path(photondesk.__file__).resolve().parent / "static" / name


# Windows: shell folders come from Windows itself (a Desktop moved to OneDrive included); paths go in through
# environment variables, so no quoting of user folder names is needed.
_WINDOWS_ADD = r"""
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
foreach ($folder in @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))) {
    $link = $shell.CreateShortcut((Join-Path $folder 'PhotonDesk.lnk'))
    $link.TargetPath = $env:PHOTONDESK_TARGET
    $link.WorkingDirectory = $env:USERPROFILE
    $link.IconLocation = $env:PHOTONDESK_ICON
    $link.WindowStyle = 7
    $link.Description = 'PhotonDesk: PhotonTest in your browser. Close its window to stop it.'
    $link.Save()
    Write-Output (Join-Path $folder 'PhotonDesk.lnk')
}
"""
_WINDOWS_REMOVE = r"""
foreach ($folder in @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))) {
    $path = Join-Path $folder 'PhotonDesk.lnk'
    if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path; Write-Output $path }
}
"""


def _powershell(script: str, **env: str) -> list[str]:
    # Windows PowerShell writes to a pipe in the console's code page: ask for UTF-8, for folders like C:\Users\Jiří.
    script = "try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false } catch {}\n" + script
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command",
                           script], env={**os.environ, **env}, capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip() or "PowerShell failed")
    return [line for line in done.stdout.splitlines() if line.strip()]


def _mac_app() -> Path:
    return Path.home() / "Applications" / f"{NAME}.app"


def _mac_marker(app: Path) -> Path:
    # Written into the bundle before it is signed: only an app with it is ours to replace or remove.
    return app / "Contents" / "Resources" / "made-by-photontest-shortcut"


def _mac_command() -> Path:
    # Outside the app bundle: changing a signed bundle would break its signature.
    return Path.home() / "Library" / "Application Support" / "PhotonTest" / f"{NAME}.command"


def _linux_entry() -> Path:
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return data_home / "applications" / "photondesk.desktop"


def add() -> list[Path]:
    target = _photondesk()
    if not target.is_file():
        raise RuntimeError(f"{target} not found: install PhotonTest with its gui extra (photontest[gui])")
    if sys.platform == "win32":
        return [Path(line) for line in _powershell(_WINDOWS_ADD, PHOTONDESK_TARGET=str(target),
                                                    PHOTONDESK_ICON=str(_static("favicon.ico")))]
    if sys.platform == "darwin":
        command, app = _mac_command(), _mac_app()
        command.parent.mkdir(parents=True, exist_ok=True)
        command.write_text(f"#!/bin/sh\n# Started by the {NAME} app. Close this window to stop {NAME}.\n"
                           f"exec '{_sh_quote(target)}'\n", encoding="utf-8")
        command.chmod(0o755)
        if app.exists():
            if not _mac_marker(app).exists():
                raise RuntimeError(f"{app} exists and was not made by photontest shortcut; leaving it alone")
            shutil.rmtree(app)
        app.parent.mkdir(parents=True, exist_ok=True)
        applescript = f'do shell script "open -a Terminal " & quoted form of "{_as_quote(command)}"'
        subprocess.run(["osacompile", "-o", str(app), "-e", applescript], check=True, capture_output=True)
        _mac_marker(app).write_text("photontest shortcut\n", encoding="utf-8")
        icon = app / "Contents" / "Resources" / "applet.icns"
        subprocess.run(["sips", "-s", "format", "icns", str(_static("pwa-512x512.png")), "--out", str(icon)],
                       check=True, capture_output=True)
        # Ad hoc signature (no Apple account needed): Apple Silicon runs only signed code. Made on this Mac, the app
        # carries no quarantine mark, so Gatekeeper does not ask.
        subprocess.run(["codesign", "--force", "--sign", "-", str(app)], check=True, capture_output=True)
        return [app]
    entry = _linux_entry()
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text("[Desktop Entry]\nType=Application\nName=PhotonDesk\n"
                     "Comment=PhotonTest in your browser. Close its window to stop it.\n"
                     f"Exec=\"{target}\"\nIcon={_static('pwa-512x512.png')}\nTerminal=true\n"
                     "Categories=Office;Finance;\n", encoding="utf-8")
    return [entry]


def remove() -> list[Path]:
    if sys.platform == "win32":
        return [Path(line) for line in _powershell(_WINDOWS_REMOVE)]
    removed = []
    paths = [_mac_app(), _mac_command()] if sys.platform == "darwin" else [_linux_entry()]
    if sys.platform == "darwin" and _mac_app().exists() and not _mac_marker(_mac_app()).exists():
        paths.remove(_mac_app())  # someone else's PhotonDesk.app
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(path)
        elif path.exists():
            path.unlink()
            removed.append(path)
    return removed


def _sh_quote(path: Path) -> str:
    return str(path).replace("'", "'\\''")


def _as_quote(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="photontest shortcut",
        description="Add a PhotonDesk icon: Start menu and Desktop on Windows, ~/Applications on macOS, the app "
                    "menu on Linux. It starts PhotonDesk in a window; close the window to stop PhotonDesk.",
    )
    parser.add_argument("--remove", action="store_true", help="remove the icon instead")
    args = parser.parse_args(argv)
    try:
        paths = remove() if args.remove else add()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None)
        detail = detail.decode("utf-8", "replace").strip() if isinstance(detail, bytes) else ""
        print(f"photontest shortcut: {exc}{': ' + detail if detail else ''}", file=sys.stderr)
        return 1
    verb = "Removed" if args.remove else "Added"
    print(f"{verb}: " + (", ".join(map(str, paths)) if paths else "nothing to remove"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
