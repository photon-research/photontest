"""The worked shorthand example: ``examples/rts/demo/``.

``demo_long.rts`` is a small textbook book on generic ETFs in plain RealTest, reading Yahoo prices;
``demo_short.rts`` is the same book with PhotonTest shorthand (Default, Symbols, Hold, Ensemble). On a synthetic
``etf_demo.parquet`` in their place they make the same trades, equity and positions. The guide ``docs/guides/RTS_SHORTHAND.md``
quotes the files, the ``-check`` output and the ``expand`` output; its blocks must match them.
"""
from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.realtest_execution import run_rts
from photontest.rts_expand import expand_rts

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "rts" / "demo"
GUIDE = REPO / "docs" / "guides" / "RTS_SHORTHAND.md"

ETFS = ["SPY", "QQQ", "IWM", "GLD", "TLT"]
BARS = 1500


def etf_demo_panel() -> pd.DataFrame:
    """A made-up (date, symbol) panel with O H L C V for the five ETFs, with one bear market."""
    dates = pd.bdate_range("2018-01-01", periods=BARS)
    rng = np.random.default_rng(7)
    frames = []
    for k, symbol in enumerate(ETFS):
        drift = np.full(BARS, 0.0004)
        if symbol in ("SPY", "QQQ", "IWM"):
            drift[900:1000] = -0.003
        close = 50 * (1 + k) * np.exp(np.cumsum(drift + rng.normal(0, 0.01 + 0.002 * k, BARS)))
        open_ = close * (1 + rng.normal(0, 0.004, BARS))
        frames.append(pd.DataFrame({
            "date": dates, "symbol": symbol, "O": open_,
            "H": np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, BARS)),
            "L": np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, BARS)), "C": close,
            "V": rng.integers(1_000_000, 10_000_000, BARS).astype(float)}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


@pytest.fixture(scope="module")
def book(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("demo")
    etf_demo_panel().to_parquet(folder / "etf_demo.parquet")
    for path in EXAMPLE.glob("*.rts"):
        text = re.sub(r"Import:\n.*?\nSettings:\n", "Settings:\n    DataFile: etf_demo.parquet\n", path.read_text(), flags=re.S)
        assert "etf_demo.parquet" in text
        (folder / path.name).write_text(text)
    return folder


def _run(path: Path):
    pytest.importorskip("photon_rust_core")
    result = run_rts(path, engine_options={"core": "rust"})
    assert result.core_path == "rust", result.core_fallback
    return {row["strategy_name"]: row for row in result.results}


def test_example_identity(book):
    short, long = _run(book / "demo_short.rts"), _run(book / "demo_long.rts")
    assert list(short) == list(long)
    assert len(long) == 9  # 8 strategies and PORTFOLIO
    for name in long:
        for key in ("trades", "equity_curve", "portfolio_equity_curve", "final_equity", "position_history"):
            np.testing.assert_equal(short[name].get(key), long[name].get(key), err_msg=f"{name}.{key}")
        assert long[name].get("trades"), f"{name} never trades"


def test_example_line_count():
    short = (EXAMPLE / "demo_short.rts").read_text().splitlines()
    long = (EXAMPLE / "demo_long.rts").read_text().splitlines()
    text = GUIDE.read_text()
    assert f"`demo_long.rts`, {len(long)} lines" in text and f"`demo_short.rts`, {len(short)} lines" in text


# -- the guide quotes the files and the tools' output ------------------------------------------------------------

_BLOCK = re.compile(r"<!-- (file|check|expand): (\S+) -->\n```\w*\n(.*?)```", re.S)


def _check_text(path: Path) -> str:
    from photontest.cli import _rts_check_main

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert _rts_check_main([str(path)]) == 0
    return out.getvalue()


def test_guide_blocks_match_files(book):
    text = GUIDE.read_text()
    blocks = _BLOCK.findall(text)
    assert text.count("```rts") + text.count("```text") == len(blocks)  # every rts and text block is checked
    kinds = {kind for kind, _, _ in blocks}
    assert kinds == {"file", "check", "expand"}
    for kind, name, body in blocks:
        if kind == "file":
            assert body in (EXAMPLE / name).read_text(), f"block not in {name}:\n{body}"
        elif kind == "check":
            assert body == _check_text(book / name), body
        else:
            assert body in expand_rts(book / name), f"block not in expand {name}:\n{body}"
    assert any(kind == "file" and body == (EXAMPLE / "demo_short.rts").read_text() for kind, _, body in blocks), (
        "the guide shows the whole short book")
