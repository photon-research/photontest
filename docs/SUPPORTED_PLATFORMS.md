# Supported platforms

What PhotonTest runs on, and how each platform is checked. Install steps are in the
[README](../README.md#quick-start).

## Computers

| System | Works? | How it is checked |
|---|---|---|
| Windows 10 and 11, x64 | Yes | The one-line installer runs on a real Windows machine in our automatic checks |
| Windows on ARM | Yes, with the x64 build. The installer picks it for you | Not checked automatically |
| macOS, Apple Silicon and Intel | Yes | The one-line installer runs on a real Mac of each kind |
| Linux x86-64 | Yes | The one-line installer, plus the full test suite |
| Linux ARM64 | A prebuilt Rust core is published | Not checked by us. Run `photontest doctor` first |
| Linux without glibc (Alpine) | No prebuilt Rust core | You would have to [build it from source](../SETUP.md) |

Each installer check does what a new user does. It installs PhotonTest, runs `photontest doctor`, the sample book and
the reference results, starts a backtest in PhotonDesk, talks to the MCP server, and on Windows and macOS opens
PhotonDesk from its icon.

**Live and paper trading** needs PhotonLive Pro and a Linux x86-64 server. It does not run on Windows or macOS.

## Python

| Version | What you get |
|---|---|
| 3.12 | Everything. The one-line installer brings this version for you |
| 3.13 | The Rust core installs. We test on 3.12, so use 3.12 if you can choose |
| 3.10 and 3.11 | The slower Python engine only. `photontest quickstart` and `rust_only` runs need the Rust core, so they do not work |

The Python engine compiles itself on its first run. That takes several minutes and several GB of memory. Run
`photontest warmup` once after an install or upgrade to get it out of the way. Runs on the Rust core do not need it.

## Ways to install

- **The one-line installer** for Windows, macOS and Linux. This is the simplest way.
- **pip**, in your own Python 3.12 environment: `python -m pip install "photontest[data]" photon-rust-core`.
- **From source**, to change PhotonTest itself: [SETUP.md](../SETUP.md).

PhotonData, our free data store, is a separate package: `pip install photondata`. The package named `flexdata` on PyPI
is somebody else's.

You do not need Node.js. It is only for changing the PhotonDesk screens.

## Upgrade and remove

With the one-line installer:

```bash
uv tool upgrade photontest
photontest shortcut --remove     # Windows and macOS: takes the icon away
uv tool uninstall photontest
```

With pip: `python -m pip install --upgrade photontest photon-rust-core`. Upgrade both together, then run
`photontest doctor`.

## When something is wrong

1. Run `photontest doctor`. Each FAIL line says what to do.
2. Run `photontest support support.zip`, or use **Settings → Support** in PhotonDesk. It writes a small file about your
   install with private details removed. Nothing is uploaded.
3. Open an issue on [GitHub](https://github.com/photon-research/photontest/issues) and say what you ran.

What PhotonTest cannot do is in [LIMITATIONS.md](LIMITATIONS.md).
