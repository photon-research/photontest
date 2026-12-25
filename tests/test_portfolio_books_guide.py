"""docs/guides/PORTFOLIO_BOOKS.md: every runnable block is checked and run on a small fixture.

The guide's blocks run in document order in one folder. Its first Python block builds ``book_demo.parquet`` and
``costs.rts`` from the inputs it names (``panel``, ``total_return_close``, ``events``, ``MODEL``), which this test
makes up: six symbols on NYSE sessions, quarterly dividends, dated earnings schedules and a synthetic cost model
of the real model's shape. Each ``rts`` block starts with ``// <file>.rts``; it is written under that name, must
pass ``check_rts`` with no error and must run with ``run_rts`` and trade. Each later Python block runs as written.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "guides" / "PORTFOLIO_BOOKS.md"
BLOCK = re.compile(r"^```(\w+)\n(.*?)^```", re.S | re.M)
SYMBOLS = ("AAA", "BBB", "CCC", "DDD", "EEE", "SPY")
# made-up coefficients of the cost model's shape (tests/test_cost_preset.py)
COST_SPEC = {
    "coef": {"const": 11.0, "log_price": 0.2, "log_adv": -0.5, "log_vol": 0.45, "etf": -1.2, "etf_x_log_adv": 0.17,
             "bucket_open_30m": 0.55, "bucket_open_30m_x_log_adv": -0.05,
             "bucket_close_10m": -0.25, "bucket_close_10m_x_log_adv": 0.004},
    "smear": {"open_30m": 1.06, "close_10m": 1.05, "midday": 1.04},
    "level_mult": {"conservative": 1.1, "stress": 1.3},
    "effective_mult": 0.9,
    "auction_fraction": 0.8,
}


def _blocks():
    return [(lang, body) for lang, body in BLOCK.findall(GUIDE.read_text(encoding="utf-8"))]


def _inputs(folder: Path) -> dict:
    """The names the guide's data block reads."""
    import pandas_market_calendars as mcal

    sessions = mcal.get_calendar("NYSE").valid_days("2023-01-03", "2024-06-28").tz_localize(None)
    rng = np.random.default_rng(11)
    frames, growth, events = [], [], []
    for k, symbol in enumerate(SYMBOLS):
        close = (40.0 + 15 * k) * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(sessions))))
        opens = close * np.exp(rng.normal(0, 0.004, len(sessions)))
        frames.append(pd.DataFrame({
            "date": sessions, "symbol": symbol, "O": opens, "C": close,
            "H": np.maximum(opens, close) * (1 + rng.uniform(0.001, 0.01, len(sessions))),
            "L": np.minimum(opens, close) * (1 - rng.uniform(0.001, 0.01, len(sessions))),
            "V": (2e5 + 4e5 * k) * rng.uniform(0.5, 1.5, len(sessions))}))
        # total-return factor: a 0.6% dividend every 63 sessions
        step = np.where(np.arange(len(sessions)) % 63 == 30, 1 / (1 - 0.006), 1.0)
        growth.append(np.cumprod(step))
        for n, report in enumerate(range(20 + 7 * k, len(sessions), 63)):
            events.append({"symbol": symbol, "report_date": sessions[report],
                           "timing": ("before_open", "after_close")[n % 2],
                           "known_date": sessions[max(report - 20, 0)]})
    panel = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    factor = pd.concat([pd.Series(g, index=pd.MultiIndex.from_product([sessions, [s]], names=["date", "symbol"]))
                        for g, s in zip(growth, SYMBOLS)]).sort_index()
    model = folder / "cost_model"
    model.mkdir()
    (model / "equity_formula.json").write_text(json.dumps(COST_SPEC))
    pd.DataFrame([("AAA", "open_30m", 0.8), ("AAA", "close_10m", 1.2), ("AAA", "midday", 1.1)],
                 columns=["symbol", "bucket", "symbol_adjustment"]).to_csv(model / "equity_costs_by_symbol.csv",
                                                                         index=False)
    return {"panel": panel, "total_return_close": panel["C"] * factor, "events": pd.DataFrame(events),
            "MODEL": model}


def test_guide_has_blocks():
    blocks = _blocks()
    assert sum(lang == "rts" for lang, _ in blocks) >= 8
    assert any(lang == "python" for lang, _ in blocks)
    for lang, body in blocks:
        assert lang in {"rts", "python", "text"}, lang
        if lang == "rts":
            assert re.match(r"// \w+\.rts\n", body), body.splitlines()[0]


def test_guide_plain_text():
    text = GUIDE.read_text(encoding="utf-8")
    assert "—" not in text  # no em dashes
    assert "Extern(@Trend, StdDev(S.NetPct, 60))" in text  # the group volatility form (review C8)
    assert "StdDev(Extern(" not in text


def test_every_block_checks_and_runs(tmp_path, monkeypatch):
    from photontest.realtest_execution import run_rts
    from photontest.rts_check import check_rts

    monkeypatch.chdir(tmp_path)
    inputs = _inputs(tmp_path)
    ran = 0
    for number, (lang, body) in enumerate(_blocks(), 1):
        if lang == "python":
            exec(compile(body, f"{GUIDE.name} block {number}", "exec"), dict(inputs))
        elif lang == "rts":
            path = tmp_path / body.splitlines()[0][3:].strip()
            path.write_text(body, encoding="utf-8")
            errors = [d for d in check_rts(path) if d.severity == "error"]
            assert not errors, (number, errors)
            result = run_rts(path)
            trades = sum(len(row.get("trades") or []) for row in result.results
                         if row.get("strategy_name") != "PORTFOLIO")
            assert trades > 0, (number, path.name)
            ran += 1
    assert ran >= 8
    assert (tmp_path / "book_demo.parquet").exists()
    blends = [pd.read_csv(tmp_path / "runs" / name / "equity.csv") for name in ("equal_money", "equal_risk")]
    assert blends[0]["time"].equals(blends[1]["time"]) and not blends[0]["equity"].equals(blends[1]["equity"])
