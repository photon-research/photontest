# PhotonTest plugin

Backtest trading strategies on your own computer from Claude or Cursor. PhotonTest is a free, open-source (MIT)
backtesting engine by Photon Research. It runs one strategy or many in one account, over stocks, ETFs, futures and crypto,
from `.rts` scripts or Python.

## What is in the plugin

- **The `photontest-backtest` skill** (`SKILL.md`): how to install PhotonTest, write and check a script, run it, read
  the results and avoid common backtest mistakes.
- **The `photontest` MCP server** (`mcp.json`): starts `photontest mcp --profile rts --data-root .`, the PhotonTest you
  installed yourself. The plugin brings no program, no hook and no package of its own.

## Install PhotonTest first

In a Python 3.10 to 3.13 virtual environment:

```bash
python -m pip install "photontest[data,mcp]" photon-rust-core
photontest doctor
```

The `photontest` command must be on the `PATH` of the program that starts the plugin. If the MCP server does not start,
start Claude or Cursor from a terminal where `photontest doctor` works. The skill also works without the MCP server,
through the command line.

## Install the plugin

In Claude Code: `/plugin install photontest --marketplace photon-research/photontest`. In Cursor, install it from the
marketplace page.

## What it reads, writes and fetches

- The MCP server runs on your computer and talks only to the program that started it. The scripts, price files and
  output folders you name must be inside the folder it was started in (`--data-root .`), normally your open project;
  it refuses paths outside.
- It keeps its run list, results and script history in your home folder, under `~/.local/share/photontest_gui` and
  `~/.local/share/photondesk`, with a price-file cache under `~/.cache/photontest`.
- Backtests run locally. Your scripts, prices and results are not sent to Photon Research, and there is no account or
  key.
- The quick start, and a script that names an online price source, download prices, from Yahoo Finance in the quick
  start. A backtest on your own files fetches nothing.
- `photontest share` is a separate command that uploads a result page to photonresearch.dev, and only when you run it.
  The MCP server here starts without its upload tool; it can prepare a preview, and delete a page you published.
- It cannot place orders.

## What it covers

US stocks and ETFs, futures and crypto, on daily and intraday bars. What it does not cover is in the
[limits](https://github.com/photon-research/photontest/blob/main/docs/LIMITATIONS.md).

Help and source: <https://github.com/photon-research/photontest>. License: MIT, see `LICENSE`.
