# PhotonTest from source

This guide is for working on PhotonTest itself: a clone of the repository, an editable install and a
Rust core built from `rust_core/`. To use PhotonTest, the one-command install in the
[README](README.md#quick-start) is simpler. AI agents follow [AGENTS.md](AGENTS.md).

You need Linux x86-64, Git, a C compiler (`build-essential` on Debian and Ubuntu) and
[rustup](https://rustup.rs). Python 3.12 comes from [uv](https://docs.astral.sh/uv/), so the system
Python does not matter (Ubuntu 22.04 has 3.10, Debian 12 has 3.11).

## Install

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source "$HOME/.local/bin/env"   # skip if you have uv
git clone https://github.com/photon-research/photontest.git && cd photontest
uv venv --seed --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,data,research]"
uv pip install ./rust_core           # builds the fast Rust core: a few minutes
photontest doctor                    # checks the install and the Rust core; exits 1 on a FAIL
photontest reference check           # reproduces the shipped reference results within practical limits
photontest quickstart                # downloads free ETF prices, runs the sample book, writes a report
```

`python -m pip` works the same inside the activated environment if you prefer pip; with a system Python
3.12 on Debian or Ubuntu, `python3.12 -m venv .venv` also needs `sudo apt install python3.12-venv`.

`photontest quickstart --offline` runs the same book on made-up prices when there is no internet.
`photontest-example research-journey --output ./photontest-demo-results` is a longer offline tour of a
research workflow, also on made-up prices.

Run `uv pip install ./rust_core` again after every pull that changes `rust_core/`; `photontest doctor`
reports a missing or stale build. If you never change `rust_core/`, `uv pip install photon-rust-core`
installs the prebuilt core instead and needs no Rust.

## PhotonDesk development

Install Node.js 20.19+ or 22.12+ and npm. Check that `node --version` and `npm --version`
work in your terminal, then run these commands from the checkout root.

```bash
uv pip install -e ".[gui]"
npm --prefix photondesk/frontend ci
python -m scripts.photondesk_dev
```

See the [PhotonDesk README](photondesk/README.md) for the development launcher.

## Optional extras

```bash
uv pip install -e ".[mcp]"
uv pip install -e ".[plot,plot_images]"
uv pip install -e ".[telegram]"
uv pip install -e ".[ml]"          # LightGBM for Learn(model = trees); Linux also needs libgomp1
```

PhotonLive Pro (live and paper trading) is a separate paid product with a free 30-day trial. Buyers get a
private repository with PhotonTest and PhotonLive Pro together; its own guide covers the install.

## Agent tools

```bash
# Agent CLI
photontest-agent --help

# MCP server (stdio, recommended)
photontest-mcp --profile rts                    # the .rts script tools: start here
photontest-mcp --permissions write_safe         # every tool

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
uv pip install -e ".[notebook]"
python -m ipykernel install --user --name photontest --display-name "PhotonTest"
```
