# PhotonTest development setup

For a first install on Linux x86-64, follow the [source install](README.md#quick-start).
For a beta release folder with prebuilt wheels, see the [beta install guide](docs/guides/BETA_INSTALL.md).
Use Python **3.12** for the source setup below. AI agents follow [AGENTS.md](AGENTS.md).

## Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

On Debian and Ubuntu, `python3.12 -m venv` needs the `python3.12-venv` package
(`sudo apt install python3.12-venv`). If `venv` fails with an `encodings` or
`ensurepip` error when Python 3.12 is installed through a symlink, create the
environment from the resolved executable:

```bash
"$(readlink -f "$(command -v python3.12)")" -m venv .venv
```

## Install for source development

```bash
pip install -e ".[dev,data,research]"
```

## Build the Rust core

Install Rust with [rustup](https://rustup.rs). Build the fast backtest core in the same virtual
environment, then check the install and run the demo.

```bash
pip install ./rust_core
photontest doctor                    # checks the install and the Rust core; exits 1 on a FAIL
photontest reference check           # reproduces the shipped reference results within practical limits
photontest quickstart                # downloads free ETF prices, runs the sample book, writes a report
```

`photontest quickstart --offline` runs the same book on made-up prices when there is no internet.
`photontest-example research-journey --output ./photontest-demo-results` is a longer offline tour of a
research workflow, also on made-up prices.

Run `pip install ./rust_core` again after every pull that changes `rust_core/`; `photontest doctor`
reports a missing or stale build.

## PhotonDesk development

Install Node.js 20.19+ or 22.12+ and npm. Check that `node --version` and `npm --version`
work in your terminal, then run these commands from the checkout root.

```bash
pip install -e ".[gui]"
npm --prefix photondesk/frontend ci
python -m scripts.photondesk_dev
```

See the [PhotonDesk README](photondesk/README.md) for the development launcher.

## Optional extras

```bash
pip install -e ".[mcp]"
pip install -e ".[plot,plot_images]"
pip install -e ".[telegram]"
pip install -e ".[ml]"          # LightGBM for Learn(model = trees); Linux also needs libgomp1
```

PhotonLive Pro (live and paper trading) is a separate paid product with a free 30-day trial. It is not in this
repository; it installs on top of it, and its own guide covers the install.

## Agent tools

```bash
# Agent CLI
photontest-agent --help

# MCP server (stdio, recommended)
photontest-mcp --permissions write_safe

# HTTP mode is authenticated for every write-capable tier
PHOTONTEST_MCP_TOKEN="$PHOTONTEST_MCP_TOKEN" photontest-mcp --http --port 8766 --permissions write_safe
```

## Tests

For a code change, run the affected test file explicitly with `python -m pytest -q path/to/test_file.py`.
A bare `pytest` over the whole suite is refused. For an install check, use `photontest doctor`
and `photontest reference check`.

## IDE notes

- Point your IDE interpreter to `.venv/bin/python`.
- For notebooks:

```bash
pip install -e ".[notebook]"
python -m ipykernel install --user --name photontest --display-name "PhotonTest"
```
