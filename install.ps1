# Install PhotonTest on Windows with one command, no admin rights needed. In PowerShell:
#
#   powershell -ExecutionPolicy ByPass -c "irm https://photonresearch.dev/install.ps1 | iex"
#
# It gets uv (a Python installer, from astral.sh) if you do not have it, lets uv bring its own Python 3.12, installs
# PhotonTest with PhotonDesk, the MCP server and the prebuilt Rust core, checks the install, runs the sample backtest
# on free daily ETF prices, adds a PhotonDesk icon to the Start menu and the Desktop, and opens PhotonDesk.
# Upgrade: uv tool upgrade photontest. Remove: photontest shortcut --remove, then uv tool uninstall photontest.
# Set PHOTONTEST_NO_DESK=1 to skip opening PhotonDesk (agents without a screen, CI).

# One script block, run as a whole: a download cut short runs nothing, nothing leaks into the caller's session, and a
# failure stops with an error instead of closing the window.
# Each step checks its own exit code: with ErrorActionPreference Stop, Windows PowerShell would turn uv's progress
# lines on stderr into errors when the output is captured (an agent or CI running this).
& {
    function Say([string]$text) { Write-Host $text }
    function Fail([string]$text) { throw "PhotonTest install failed: $text" }

    # 1. uv
    $uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
    if (-not $uv) {
        $uv = Join-Path $env:USERPROFILE '.local\bin\uv.exe'
        if (-not (Test-Path -LiteralPath $uv)) {
            Say 'Installing uv (https://docs.astral.sh/uv/) into your user folder'
            $env:UV_INSTALL_DIR = Split-Path $uv
            powershell -NoProfile -ExecutionPolicy ByPass -Command 'irm https://astral.sh/uv/install.ps1 | iex'
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $uv)) { Fail "uv did not install into $(Split-Path $uv)" }
        }
    }

    # 2. PhotonTest in its own environment with Python 3.12 (uv downloads it when the computer has none). Windows on ARM
    # runs the x64 build: NumPy has no ARM build for this Python stack yet, and Windows 11 runs x64 programs.
    $arm = ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') -or ($env:PROCESSOR_ARCHITEW6432 -eq 'ARM64')
    $python = if ($arm) { 'cpython-3.12-windows-x86_64-none' } else { '3.12' }
    Say 'Installing PhotonTest (Python 3.12, PhotonDesk, MCP server, Rust core)'
    & $uv tool install --upgrade --python $python 'photontest[data,gui,mcp]' --with photon-rust-core
    if ($LASTEXITCODE -ne 0) { Fail 'see the error above' }
    # uv prints UTF-8; Windows PowerShell would read it in the console's code page and garble a folder like
    # C:\Users\Jiří, so read this one line as UTF-8.
    $saved = [Console]::OutputEncoding
    try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false } catch {}
    try { $bin = (& $uv tool dir --bin | Out-String).Trim() } finally { try { [Console]::OutputEncoding = $saved } catch {} }
    $photontest = Join-Path $bin 'photontest.exe'

    # 3. Check it, run the sample book (free prices from Yahoo; made-up prices when the download fails), add the icon
    & $photontest doctor
    if ($LASTEXITCODE -ne 0) { Fail 'photontest doctor found a problem (see the FAIL line above)' }
    & $photontest quickstart --no-open
    if ($LASTEXITCODE -eq 1) {
        # Exit code 1 is a failed price download; any other failure is a real problem and stops here.
        Say 'The price download did not work; running the sample on made-up prices instead.'
        & $photontest quickstart --offline --no-open
    }
    if ($LASTEXITCODE -ne 0) { Fail 'the sample backtest did not run (see the message above)' }
    & $photontest shortcut
    if ($LASTEXITCODE -ne 0) { Say 'Could not add the PhotonDesk icon; start PhotonDesk with: photondesk' }

    # 4. PATH for new PowerShell windows (uv adds its own folder; this covers a uv installed some other way)
    $onPath = ([Environment]::GetEnvironmentVariable('Path', 'User') -split ';') -contains $bin
    if (-not $onPath) { & $uv tool update-shell | Out-Null }

    Say ''
    Say 'PhotonTest is installed.'
    if ($env:PHOTONTEST_NO_DESK -ne '1') {
        Start-Process -FilePath (Join-Path $bin 'photondesk.exe') -WindowStyle Minimized
        Say 'PhotonDesk is opening in your browser with the sample book. Its window waits in the taskbar: close it to'
        Say 'stop PhotonDesk. Next time, start it from the PhotonDesk icon on the Desktop or in the Start menu.'
    } else {
        Say 'Start PhotonDesk from the PhotonDesk icon on the Desktop or in the Start menu.'
    }
    Say 'In a new PowerShell window: photontest quickstart (the sample again), photontest --help (everything else).'
}
