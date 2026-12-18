"""The share Worker (share_service/): its own Node tests, and the page data `photontest share` sends passing the Worker's
check, so the client and the server agree on the format."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest import share

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "share_service" / "worker.js"


def _node_major() -> int:
    node = shutil.which("node")
    if node is None:
        return 0
    version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip().lstrip("v")
    return int(version.split(".")[0] or 0)


needs_node = pytest.mark.skipif(_node_major() < 22, reason="needs Node.js 22 or newer")


@needs_node
def test_worker_tests_pass() -> None:
    result = subprocess.run(["node", "--test", str(ROOT / "share_service/test/worker.test.mjs")],
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]


def _pages() -> dict[str, dict]:
    index = pd.bdate_range("2015-01-02", periods=2600)
    equity = pd.Series(100_000 * np.exp(np.cumsum(np.random.default_rng(1).normal(3e-4, 0.01, len(index)))),
                       index=index)
    trades = pd.DataFrame({"strategy": "A", "symbol": ["SPY", "QQQ"] * 50, "side": ["long", "short"] * 50,
                           "entry_time": index[:100], "exit_time": index[5:105], "entry_price": 100.0,
                           "exit_price": 101.0, "pnl": [5.0, -3.0] * 50})
    script = "Settings:\n    DataFile: /home/someone/data/x.csv\n    AccountSize: 5000\n\nStrategy: A\n    Side: Long\n"
    source = share.from_frames(equity, trades, title="Book <b>", script_text=script, script_name="book.rts",
                               settings=share.script_settings(script),
                               strategies=[{"name": "A", "trades": 50, "annual_return": 0.05, "max_drawdown": 0.1,
                                            "sharpe": None}])
    source.benchmark = ("SPY", equity * 0.9, {"annual_return": 0.04})
    hourly = pd.Series(np.linspace(100, 120, 400), index=pd.date_range("2024-01-02 14:00", periods=400, freq="h"))
    return {"plain": share.build_payload(source),
            "script": share.build_payload(source, with_script=True, public=True),
            "hidden": share.build_payload(source, hide_symbols=True, title="SPY book"),
            "hourly": share.build_payload(share.from_frames(hourly, title="Hourly"))}


@needs_node
def test_every_kind_of_page_passes_the_worker_check(tmp_path: Path) -> None:
    pages = tmp_path / "pages.json"
    pages.write_text(json.dumps(_pages(), ensure_ascii=False), encoding="utf-8")
    check = ("import { validate } from %s; import { readFileSync } from 'node:fs';"
             "const pages = JSON.parse(readFileSync(%s, 'utf8'));"
             "const bad = Object.entries(pages).map(([k, p]) => [k, validate(p)]).filter(([, e]) => e);"
             "console.log(JSON.stringify(bad));") % (json.dumps(WORKER.as_uri()), json.dumps(str(pages)))
    result = subprocess.run(["node", "--input-type=module", "-e", check], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr[-2000:]
    assert json.loads(result.stdout) == []


@needs_node
def test_a_real_link_picture_passes_the_worker_check(tmp_path: Path) -> None:
    import base64

    card = tmp_path / "card.txt"
    card.write_text(base64.b64encode(share.render_card(_pages()["plain"])).decode("ascii"))
    check = ("import { readCard } from %s; import { readFileSync } from 'node:fs';"
             "console.log(Buffer.from(readCard(readFileSync(%s, 'utf8'))).toString('base64'));") % (
                 json.dumps(WORKER.as_uri()), json.dumps(str(card)))
    result = subprocess.run(["node", "--input-type=module", "-e", check], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr[-2000:]
    import io

    from PIL import Image

    stored = base64.b64decode(result.stdout.strip())  # the bytes the Worker keeps and serves
    picture = Image.open(io.BytesIO(stored))
    picture.load()
    assert picture.size == share.CARD_SIZE and len(stored) <= share.LIMITS["card_bytes"]
