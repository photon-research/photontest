#!/bin/sh
# Install PhotonTest with one command, no root needed:
#
#   curl -LsSf https://raw.githubusercontent.com/photon-research/photontest/main/install.sh | sh
#
# It gets uv (a Python installer, from astral.sh) if you do not have it, lets uv bring its own
# Python 3.12, installs PhotonTest with PhotonDesk, the MCP server and the prebuilt Rust core,
# then checks the install. Upgrade with: uv tool upgrade photontest. Remove with: uv tool uninstall photontest
set -eu

say() { printf '%s\n' "$*"; }
fail() { say "PhotonTest install failed: $*" >&2; exit 1; }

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

    # 3. Check it, then run the sample book once on made-up prices (no download)
    "$BIN/photontest" doctor || fail "photontest doctor found a problem (see the FAIL line above)"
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
