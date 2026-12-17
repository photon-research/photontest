"""Measured trading costs for RTS scripts (B14): panel columns plus a generated Commission Library.

The cost model is the workspace's measured US stock/ETF model (``equity_formula.json`` and
``equity_costs_by_symbol.csv`` in a model folder). PhotonTest holds none of its numbers: they are
read from ``model_dir`` when the columns and the Library are built, and land only in the
generated ``.rts`` file.

1. ``cost_columns(panel, model_dir=...)`` returns one row per (date, symbol) of the panel with
   ``cm_price`` (raw close), ``cm_adv20`` (20-day median of C x V on days with volume),
   ``cm_vol20`` (20-day std of daily C returns x sqrt(252)), ``cm_etf`` (0 or 1) and the
   symbol's measured adjustment ``cm_adj_open``, ``cm_adj_close``, ``cm_adj_mid`` (1.0 when the
   symbol was not measured). Every value uses data through that bar's close only. Merge the
   columns into the ``Settings: DataFile`` parquet.
2. ``write_cost_library(model_dir, out_path)`` writes an include file with four Library items
   that return the commission in dollars for one fill, mirroring the model's ``equity_cost_bps``:
   ``CostOpen`` (open auction proxy), ``CostClose`` (close auction proxy), ``CostMarket``
   (midday market order) and ``CostStop`` (midday x the stop multiplier), each plus the
   per-share fee ``commission_per_share * FillValue / cm_price``. The bps per bar are Data
   items ``CmBpsOpen``, ``CmBpsClose``, ``CmBpsMarket``, ``CmBpsStop`` (prepared once per run).

- ``CostOpen``: NextOpen entries and exits. Their Commission formula reads the prior completed
  bar, so the item reads the columns as they are.
- ``CostClose``: ThisClose entries and exits. Their formula reads the fill bar, so the item reads
  every column with ``[1]``.
- ``CostMarket`` and ``CostStop`` use the setup bar for entries. The default, RealTest-compatible
  output adds ``[1]`` on every exit to avoid fill-bar features, including on ThisClose rule exits
  and forced closes. This reads one bar early on NextOpen and resting stop and limit exits.
  ``fill_kind=True`` applies ``[1]`` only to stop and limit exits. This keeps close-timed stop
  and limit exits off their fill bar, and reads one bar earlier than needed on resting intrabar
  exits. NextOpen market exits use the last completed bar. ThisClose rule exits and forced
  closes read their fill bar with this option.

Mixed timing in one strategy: ``Commission: If(IsExit, CostOpen, CostClose)`` for ThisClose
entries with NextOpen exits. A fill whose features are missing (a symbol's first bars) gives a
non-finite formula value, which the engine replaces by the strategy's scalar commission (0 by
default) with a runtime warning. The engine reads data columns as 32-bit floats (as RealTest
does), so a fill's cost differs from the model's own float64 value by about 1e-7 relative.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

FORMULA_FILE = "equity_formula.json"
SYMBOL_FILE = "equity_costs_by_symbol.csv"
# The model's stop-market multiplier (cost_model.STOP_MULT); it is a code constant there, not in the JSON.
STOP_MULT = 1.6
# Adjustment column -> the model bucket it measures.
ADJ_BUCKETS = {"cm_adj_open": "open_30m", "cm_adj_close": "close_10m", "cm_adj_mid": "midday"}
# Item -> (bucket, adjustment column, kind). Buckets and order kinds follow cost_model.equity_cost_bps.
ITEMS = {
    "CostOpen": ("open_30m", "cm_adj_open", "moo"),
    "CostClose": ("close_10m", "cm_adj_close", "moc"),
    "CostMarket": ("midday", "cm_adj_mid", "market"),
    "CostStop": ("midday", "cm_adj_mid", "stop"),
}
LEVELS = ("default", "conservative", "stress")


def cost_columns(panel: pd.DataFrame, *, model_dir: Path, raw_close: pd.Series | None = None,
                 etfs: Iterable[str] = ()) -> pd.DataFrame:
    """Cost-model features per (date, symbol) of ``panel`` (needs ``C`` and ``V``), through each bar's close.

    ``raw_close`` is the unadjusted close on the same index (``C`` when None): the model's price
    terms and the per-share fee need the price actually traded on that date.
    """
    if not isinstance(panel.index, pd.MultiIndex) or list(panel.index.names) != ["date", "symbol"]:
        raise ValueError("panel needs a (date, symbol) MultiIndex")
    close = panel["C"].astype(float)
    volume = panel["V"].astype(float)
    by_symbol = panel.index.get_level_values("symbol")
    frame = pd.DataFrame({"C": close, "dv": (close * volume).where(volume > 0)}, index=panel.index).sort_index()
    grouped = frame.groupby(level="symbol", sort=False)  # each symbol's rows in date order
    adv = grouped["dv"].transform(lambda s: s.rolling(20, min_periods=10).median())
    vol = grouped["C"].transform(lambda s: (s / s.shift() - 1).rolling(20, min_periods=10).std() * np.sqrt(252))
    out = pd.DataFrame(index=panel.index)
    out["cm_price"] = (close if raw_close is None else raw_close.reindex(panel.index)).astype(float)
    out["cm_adv20"] = adv.reindex(panel.index)
    out["cm_vol20"] = vol.reindex(panel.index)
    out["cm_etf"] = pd.Series(by_symbol, index=panel.index).isin(set(etfs)).astype(float)
    look = pd.read_csv(Path(model_dir) / SYMBOL_FILE).set_index(["symbol", "bucket"]).symbol_adjustment
    for column, bucket in ADJ_BUCKETS.items():
        adjust = {sym: float(value) for (sym, b), value in look.items() if b == bucket}
        out[column] = pd.Series(by_symbol, index=panel.index).map(adjust).fillna(1.0).astype(float)
    return out


def _num(value: float) -> str:
    """A literal the formula parser reads exactly: positional digits, parenthesized when negative."""
    text = np.format_float_positional(float(value), unique=True, trim="-")
    return f"({text})" if text.startswith("-") else text


def _bps(spec: dict, bucket: str, adjust: str, kind: str, mult: float, cps: float) -> str:
    """The model's per-side cost in bps for one bucket, from this bar's cost columns."""
    coef = spec["coef"]
    log_adv = "(Log(cm_adv20) - Log(100000000))"
    x = (f"{_num(coef['const'])} + {_num(coef['log_price'])} * Log(cm_price) + {_num(coef['log_adv'])} * Log(cm_adv20)"
         f" + {_num(coef['log_vol'])} * Log(cm_vol20) + {_num(coef['etf'])} * cm_etf"
         f" + {_num(coef['etf_x_log_adv'])} * cm_etf * {log_adv}")
    if bucket != "midday":  # midday is the model's base bucket
        x += f" + {_num(coef[f'bucket_{bucket}'])} + {_num(coef[f'bucket_{bucket}_x_log_adv'])} * {log_adv}"
    half = (f"Max(Max(Exp({x}) * {_num(spec['smear'][bucket])}, 50 / cm_price) * {adjust} * {_num(mult)}, 50 / cm_price)"
            f" * {_num(spec['effective_mult'])}")
    if kind == "stop":
        half += f" * {_num(STOP_MULT)}"
    if kind in ("moo", "moc"):
        half += f" * {_num(spec['auction_fraction'])}"
    return f"{half} + {_num(cps)} / cm_price * 10000"


def write_cost_library(model_dir: Path, out_path: Path, *, level: str = "default",
                       commission_per_share: float = 0.0035, fill_kind: bool = False) -> Path:
    """Write an RTS include file: Data items ``CmBps<Item>`` and the Library items of ``ITEMS`` (dollars per fill).

    Each Data item is ``cost_model.equity_cost_bps`` on that bar's columns, step by step: fitted
    formula, smear, 50/price floor, symbol adjustment, level, 50/price floor again, effective
    multiplier, then the stop multiplier or the auction fraction, plus the per-share fee. Each
    Library item reads its Data item with the timing described above and multiplies by FillValue / 1e4.
    Include the file in a script and set ``Commission:`` to the item that matches the strategy's
    fill timing. The default ``CostMarket`` and ``CostStop`` lag all exits by ``[1]``, one bar
    early for NextOpen and resting stop and limit exits. With ``fill_kind=True``, only stop and
    limit exits get the lag. It avoids the fill bar on close-timed stop and limit exits and
    reads one bar earlier than needed on resting intrabar exits.
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, not {level!r}")
    model_dir = Path(model_dir)
    spec = json.loads((model_dir / FORMULA_FILE).read_text())
    mult = 1.0 if level == "default" else float(spec["level_mult"][level])
    data = [
        "Data:",
        f"    // Generated by photontest.research.cost_preset from {model_dir / FORMULA_FILE}.",
        f"    // Level {level}, commission {_num(commission_per_share)} dollars per share. Per-side cost in bps",
        "    // of the traded value from this bar's cost columns (cost_columns).",
    ]
    library = [
        "Library:",
        ("    // Dollar cost of one fill. CostMarket and CostStop lag stop and limit exits by one bar."
         if fill_kind else "    // Dollar cost of one fill from the cost columns of the bar before the fill bar."),
        "    // CostOpen: NextOpen fills. CostClose: ThisClose fills. CostMarket, CostStop: stop and limit orders.",
    ]
    for name, (bucket, adjust, kind) in ITEMS.items():
        bps = f"CmBps{name[4:]}"
        data.append(f"    {bps}: {_bps(spec, bucket, adjust, kind, mult, commission_per_share)}")
        if name == "CostClose":  # a ThisClose fill's formula reads the fill bar
            read = f"{bps}[1]"
        elif name == "CostOpen":
            read = bps
        elif fill_kind:
            read = f"If(IsExit and IsStopLimitFill, {bps}[1], {bps})"
        else:  # apply the explicit lag on all exits
            read = f"If(IsExit, {bps}[1], {bps})"
        library.append(f"    {name}: {read} * FillValue / 10000")
    out_path = Path(out_path)
    out_path.write_text("\n".join(data + [""] + library) + "\n")
    return out_path
