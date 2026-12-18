#!/bin/sh
# Install PhotonTest with one command, no root needed:
#
#   curl -LsSf https://raw.githubusercontent.com/photon-research/photontest/main/install.sh | sh
#
# It gets uv (a Python installer, from astral.sh) if you do not have it, lets uv bring its own Python 3.12, installs
# PhotonTest with PhotonDesk, the MCP server and the prebuilt Rust core, then checks the install.
# On Linux it then runs the sample backtest on made-up prices (no download). On macOS it runs the sample on free daily
# ETF prices, adds PhotonDesk to ~/Applications and opens it (PHOTONTEST_NO_DESK=1 skips opening it).
# Upgrade: uv tool upgrade photontest. Remove: photontest shortcut --remove (macOS), then uv tool uninstall photontest.
set -eu

say() { printf '%s\n' "$*"; }
fail() { say "PhotonTest install failed: $*" >&2; exit 1; }

# macOS: the sample on free prices from Yahoo (made-up prices when the download fails), the PhotonDesk app, then
# PhotonDesk itself, in a Terminal window of its own.
mac_finish() {
    # Exit code 1 is a failed price download: run the sample on made-up prices. Any other failure stops here.
    status=0
    "$BIN/photontest" quickstart --no-open || status=$?
    if [ "$status" = 1 ]; then
        say "The price download did not work; running the sample on made-up prices instead."
        status=0
        "$BIN/photontest" quickstart --offline --no-open || status=$?
    fi
    [ "$status" = 0 ] || fail "the sample backtest did not run (see the message above)"
    APP="$HOME/Applications/PhotonDesk.app"
    "$BIN/photontest" shortcut || APP=""
    say ""
    say "PhotonTest is installed."
    if [ -n "$APP" ] && [ "${PHOTONTEST_NO_DESK:-}" != 1 ]; then
        open "$APP"
        say "PhotonDesk is opening in your browser with the sample book. It runs in a Terminal window: close that"
        say "window to stop it. Next time, open PhotonDesk from Applications (or search PhotonDesk in Spotlight)."
    elif [ -n "$APP" ]; then
        say "Open PhotonDesk from Applications (or search PhotonDesk in Spotlight)."
    else
        say "Could not add the PhotonDesk app; start PhotonDesk in Terminal with: $BIN/photondesk"
    fi
    case ":$PATH:" in
        *":$BIN:"*) ;;
        *) "$UV" tool update-shell >/dev/null 2>&1 || say "Add $BIN to your PATH to use the photontest command." ;;
    esac
    say "In a new Terminal window: photontest quickstart (the sample again), photontest --help (everything else)."
}

main() {
    # 1. uv
    if command -v uv >/dev/null 2>&1; then
        UV=$(command -v uv)
    elif [ -x "$HOME/.local/bin/uv" ]; then
        UV="$HOME/.local/bin/uv"
    else
        say "Installing uv (https://docs.astral.sh/uv/) into ~/.local/bin"
        if command -v curl >/dev/null 2>&1; then
            curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh
        elif command -v wget >/dev/null 2>&1; then
            wget -qO- https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh
        else
            fail "this needs curl or wget"
        fi
        UV="$HOME/.local/bin/uv"
        [ -x "$UV" ] || fail "uv did not install into ~/.local/bin"
    fi

    # 2. PhotonTest in its own environment with Python 3.12 (uv downloads it when the system has none)
    say "Installing PhotonTest (Python 3.12, PhotonDesk, MCP server, Rust core)"
    "$UV" tool install --upgrade --python 3.12 "photontest[data,gui,mcp]" --with photon-rust-core ||
        fail "see the error above. If no prebuilt photon-rust-core fits this machine ($(uname -sm)),
install Rust from https://rustup.rs and run this installer again."
    BIN=$("$UV" tool dir --bin)

    # 3. Check it, then run the sample book
    "$BIN/photontest" doctor || fail "photontest doctor found a problem (see the FAIL line above)"
    if [ "$(uname -s)" = Darwin ]; then
        mac_finish
        return
    fi
    "$BIN/photontest" quickstart --offline --no-open || fail "the offline sample backtest did not run"

    say ""
    say "PhotonTest is installed. Next, the real first backtest (downloads free ETF prices):"
    case ":$PATH:" in
        *":$BIN:"*) ;;
        *) say "  export PATH=\"$BIN:\$PATH\"    # or open a new terminal" ;;
    esac
    say "  photontest quickstart"
    say "  photondesk                  # the desktop app, opens in your browser"
}

# The whole file is read before anything runs, so a piped install cannot stop halfway.
main "$@" </dev/null
