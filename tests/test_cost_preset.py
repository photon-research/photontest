"""B14: measured-cost columns and the generated Commission Library (photontest.research.cost_preset).

Every fill's commission must equal ``_oracle`` on the row selected by the preset, times FillValue / 1e4: the
cost model's spread for market and stop orders, a fixed part plus the order's own push for auction orders.
A small synthetic model in ``tmp_path`` drives the engine tests.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from photontest.engine.rust.dispatch import RustFallbackRefused
from photontest.realtest_execution import run_rts
from photontest.research.cost_preset import STOP_MULT, cost_columns, write_cost_library

ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = ("AAA", "LOW", "MID", "ETF1")
DATES = pd.bdate_range("2024-01-01", periods=60)
# made-up coefficients of the model's shape (not the private model's numbers)
SPEC = {
    "coef": {"const": 11.0, "log_price": 0.2, "log_adv": -0.5, "log_vol": 0.45, "etf": -1.2, "etf_x_log_adv": 0.17,
             "bucket_open_30m": 0.55, "bucket_open_30m_x_log_adv": -0.05,
             "bucket_close_10m": -0.25, "bucket_close_10m_x_log_adv": 0.004},
    "smear": {"open_30m": 1.06, "close_10m": 1.05, "midday": 1.04},
    "level_mult": {"conservative": 1.1, "stress": 1.3},
    "effective_mult": 0.9,
    "auction_fraction": 0.8,
}
# AAA measured (adjustment per bucket), MID measured at 0.5 (the second 50/price floor binds), LOW and ETF1 not
ADJUST = [("AAA", "open_30m", 0.8), ("AAA", "close_10m", 1.25), ("AAA", "midday", 1.1),
          ("MID", "open_30m", 0.5), ("MID", "close_10m", 0.5), ("MID", "midday", 0.5)]
BUCKET = {"market": "midday", "stop": "midday"}
CPS = 0.0035


def _auction(order, value, adv, vol, etf, level):
    """Bps of an auction order of ``value`` dollars: no spread, a fixed part and the push by its share of the auction."""
    high = level != "default"
    if order == "moo":
        fixed = (1.0 if high else 0.4) if etf else (3.0 if high else 1.1)
    else:
        fixed = 1.0 if high else 0.3
    share = value / (adv * {"moo": 0.007, "moc": 0.08}[order])
    return fixed + (0.50 if high else 0.25) * (vol / np.sqrt(252) * 100) * (share * 100)


def _oracle(spec, look, price, adv, vol, order, etf, symbol, level="default", cps=CPS, floors=None, value=0.0):
    """The cost of one fill in bps, with the spec and per-symbol table passed in.
    ``floors`` (a list) collects which 50/price floor bound: "first", "second" or None."""
    if order in ("moo", "moc"):
        return float(_auction(order, value, adv, vol, etf, level) + cps / price * 1e4)
    c = spec["coef"]
    b = BUCKET[order]
    la = np.log(adv) - np.log(1e8)
    x = (c["const"] + c["log_price"] * np.log(price) + c["log_adv"] * np.log(adv)
         + c["log_vol"] * np.log(vol) + c["etf"] * float(etf) + c["etf_x_log_adv"] * float(etf) * la)
    if b != "midday":
        x += c[f"bucket_{b}"] + c[f"bucket_{b}_x_log_adv"] * la
    fitted = np.exp(x) * spec["smear"][b]
    half = max(fitted, 50.0 / price)
    half *= look.get((symbol, b), 1.0)
    mult = 1.0 if level == "default" else spec["level_mult"][level]
    if floors is not None:
        floors.append("first" if fitted < 50.0 / price else "second" if half * mult < 50.0 / price else None)
    half = max(half * mult, 50.0 / price) * spec["effective_mult"]
    if order == "stop":
        half *= STOP_MULT
    return float(half + cps / price * 1e4)


def _model(tmp_path, spec=SPEC):
    folder = tmp_path / "model"
    folder.mkdir(exist_ok=True)
    (folder / "equity_formula.json").write_text(json.dumps(spec))
    pd.DataFrame(ADJUST, columns=["symbol", "bucket", "symbol_adjustment"]).to_csv(
        folder / "equity_costs_by_symbol.csv", index=False)
    return folder


def _panel():
    rng = np.random.default_rng(7)
    base = {"AAA": (50.0, 2e6), "LOW": (3.0, 1e8), "MID": (20.0, 1.8e7), "ETF1": (80.0, 5e6)}
    frames = []
    for sym in SYMBOLS:
        price, volume = base[sym]
        close = price * np.exp(np.cumsum(rng.normal(0, 0.02, len(DATES))))
        opens = close * np.exp(rng.normal(0, 0.01, len(DATES)))
        frames.append(pd.DataFrame({
            "date": DATES, "symbol": sym, "O": opens, "C": close,
            "H": np.maximum(opens, close) * (1 + rng.uniform(0.001, 0.02, len(DATES))),
            "L": np.minimum(opens, close) * (1 - rng.uniform(0.001, 0.02, len(DATES))),
            "V": volume * rng.uniform(0.5, 1.5, len(DATES))}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _raw_close(panel):
    # AAA was split 2:1 later: its traded price was twice the adjusted close
    factor = np.where(panel.index.get_level_values("symbol") == "AAA", 2.0, 1.0)
    return panel["C"] * factor


def _book(folder, panel, columns):
    panel.join(columns).to_parquet(folder / "panel.parquet")
    (folder / "book.rts").write_text(f"""Include: costs.rts

Settings:
    DataFile: {folder / 'panel.parquet'}
    AccountSize: 100000000
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Template: Base
    Side: Long
    Quantity: 100
    QtyType: Shares

Strategy: s_open
    Using: Base
    EntrySetup: DayOfWeek = 2
    ExitRule: BarsHeld >= 2
    EntryTime: NextOpen
    ExitTime: NextOpen
    Commission: CostOpen

Strategy: s_close
    Using: Base
    EntrySetup: DayOfWeek = 3
    ExitRule: BarsHeld >= 2
    EntryTime: ThisClose
    ExitTime: ThisClose
    Commission: CostClose

Strategy: s_mixed
    Using: Base
    EntrySetup: DayOfWeek = 4
    ExitRule: BarsHeld >= 1
    EntryTime: ThisClose
    ExitTime: NextOpen
    Commission: If(IsExit, CostOpen, CostClose)

Strategy: s_stop
    Using: Base
    EntrySetup: DayOfWeek = 5 or DayOfWeek = 2
    EntryStop: C
    ExitStop: C * 0.99
    ExitRule: BarsHeld >= 3
    ExitTime: ThisClose
    Commission: CostStop

Strategy: s_market
    Using: Base
    EntrySetup: DayOfWeek = 1 or DayOfWeek = 4
    EntryLimit: C * 0.995
    ExitLimit: C * 1.005
    ExitRule: BarsHeld >= 3
    ExitTime: ThisClose
    Commission: CostMarket
""")
    return folder / "book.rts"


ORDER = {"s_open": ("moo", "moo"), "s_close": ("moc", "moc"), "s_mixed": ("moc", "moo"),
         "s_stop": ("stop", "stop"), "s_market": ("market", "market")}


def _setup(tmp_path, *, level="default", panel=None, columns=None):
    model = _model(tmp_path)
    write_cost_library(model, tmp_path / "costs.rts", level=level, commission_per_share=CPS)
    panel = _panel() if panel is None else panel
    columns = cost_columns(panel, model_dir=model, raw_close=_raw_close(panel), etfs=["ETF1"]) \
        if columns is None else columns
    return _book(tmp_path, panel, columns), panel, columns


def _run(script, core, monkeypatch, **options):
    from photontest.engine import run as module
    paths = []
    original = module.run_simulation

    def wrapped(portfolio, **kwargs):
        state = original(portfolio, **kwargs)
        paths.append(state.core_path)
        return state
    monkeypatch.setattr(module, "run_simulation", wrapped)
    engine = {"rust": {"core": "rust_only"},
              "loop": {"core": "python", "bar_core": "off"}}[core]
    result = run_rts(script, engine_options={**engine, **options})
    if core == "rust":
        assert result.core_path == "rust"
    else:
        assert paths == [None]
    return result


def _fills(result):
    """One row per fill: strategy, symbol, fill bar index, side (entry/exit), FillValue and the commission."""
    rows = []
    for res in result.results:
        name = res.get("strategy_name")
        if name == "PORTFOLIO":
            continue
        for t in res["trades"]:
            for side, bar, price, fee in (("entry", t["entry_date"], t["entry_price"], t["entry_commission"]),
                                         ("exit", t["exit_date"], t["exit_price"], t["exit_commission"])):
                rows.append({"strategy": name, "symbol": t["symbol"], "bar": int(bar), "side": side,
                             "value": abs(t["shares"]) * price, "fee": fee, "kind": t[f"{side}_kind"]})
    return pd.DataFrame(rows)


def _features(columns, bar, symbol):
    """The cost features of ``bar`` as the engine reads them: data columns are 32-bit floats, as in RealTest."""
    return columns.loc[(DATES[bar], symbol)].astype(np.float32).astype(float)


ADJ_COLUMN = {"open_30m": "cm_adj_open", "close_10m": "cm_adj_close", "midday": "cm_adj_mid"}


def _row_look(row, symbol):
    """The symbol adjustments as the engine reads them (32-bit columns; test_columns_values checks the mapping)."""
    return {(symbol, bucket): row[column] for bucket, column in ADJ_COLUMN.items()}


def _feature_bar(fill, *, fill_kind=False):
    if fill.side == "exit":
        if fill_kind and fill.kind == "eod":
            return fill.bar
        if ((fill.kind in {"stop", "limit"} and fill.strategy != "s_close_limit")
                or (not fill_kind and fill.strategy == "s_mixkind" and fill.kind == "market")):
            # The formula is already on the previous bar. The cost library adds [1] to it.
            return fill.bar - 2
    return fill.bar - 1


def _expected(fills, columns, level="default", spec=SPEC, *, fill_kind=False):
    out = []
    for f in fills.itertuples():
        bar = _feature_bar(f, fill_kind=fill_kind)
        row = _features(columns, bar, f.symbol)
        order = ORDER[f.strategy][f.side == "exit"]
        bps = _oracle(spec, _row_look(row, f.symbol), row.cm_price, row.cm_adv20, row.cm_vol20, order, row.cm_etf,
                      f.symbol, level, value=f.value)
        out.append(bps * f.value / 1e4)
    return np.array(out)


def _check_raw(result, columns, level="default"):
    fills = _fills(result)
    assert set(fills.strategy) == set(ORDER)
    assert {"stop", "limit"} <= set(fills.kind)  # real stop and limit fills, not only market ones
    fills = fills[fills.bar > 20]  # every feature is known on the row read by the formula
    np.testing.assert_allclose(fills.fee.to_numpy(float), _expected(fills, columns, level), rtol=1e-9)
    return fills


@pytest.mark.parametrize("core", ["loop", "rust"])
def test_library_matches_oracle(tmp_path, monkeypatch, core):
    script, _, columns = _setup(tmp_path)
    _check_raw(_run(script, core, monkeypatch, realtest_cost_semantics=False), columns)


def test_floors_bind_and_levels(tmp_path, monkeypatch):
    """Fills reach both 50/price floors and the plain formula; a non-default level is mirrored too."""
    script, _, columns = _setup(tmp_path, level="stress")
    fills = _check_raw(_run(script, "rust", monkeypatch, realtest_cost_semantics=False), columns, "stress")
    floors = []
    for f in fills.itertuples():
        row = _features(columns, _feature_bar(f), f.symbol)
        _oracle(SPEC, _row_look(row, f.symbol), row.cm_price, row.cm_adv20, row.cm_vol20, ORDER[f.strategy][f.side == "exit"],
                row.cm_etf, f.symbol, "stress", floors=floors)
    assert {"first", "second", None} <= set(floors)


def test_rts_rounds_to_cents(tmp_path, monkeypatch):
    """An ordinary RTS run (RealTest cost semantics) charges the oracle rounded to cents."""
    script, _, columns = _setup(tmp_path)
    fills = _fills(_run(script, "rust", monkeypatch))
    fills = fills[fills.bar > 20]
    fees = fills.fee.to_numpy(float)
    np.testing.assert_allclose(fees * 100, np.round(fees * 100), atol=1e-6)
    assert np.all(np.abs(fees - _expected(fills, columns)) <= 0.005 + 1e-9)


@pytest.mark.parametrize("core", ["loop", "rust"])
def test_same_day_features_not_read(tmp_path, monkeypatch, core):
    """Perturb every row that no commission formula reads, including unused fill bars."""
    script, panel, columns = _setup(tmp_path)
    before = _fills(_run(script, core, monkeypatch, realtest_cost_semantics=False))
    read = {(DATES[bar], f.symbol) for f in before.itertuples() if (bar := _feature_bar(f)) >= 0}
    hit = [(DATES[b], s) for b, s in zip(before.bar, before.symbol) if (DATES[b], s) not in read]
    assert len(hit) > 20
    wild = _wild_unused_features(columns, read)
    other = tmp_path / "wild"
    other.mkdir()
    (other / "costs.rts").write_text((tmp_path / "costs.rts").read_text())
    after = _fills(_run(_book(other, panel, wild), core, monkeypatch, realtest_cost_semantics=False))
    pd.testing.assert_frame_equal(before, after)


def _wild_unused_features(columns, read):
    wild = columns.copy()
    unused = wild.index.difference(read)
    assert len(unused) > 20
    wild.loc[unused, ["cm_price", "cm_adv20", "cm_vol20"]] = (1234.0, 1e10, 3.0)
    wild.loc[unused, ["cm_adj_open", "cm_adj_close", "cm_adj_mid"]] = 7.0
    wild.loc[unused, "cm_etf"] = 1.0 - wild.loc[unused, "cm_etf"]
    return wild


def test_missing_features_fall_back_to_scalar_commission(tmp_path, monkeypatch):
    """Before a symbol has 10 bars its features are NaN: the fill pays the scalar commission (0) with a warning."""
    script, _, columns = _setup(tmp_path)
    result = _run(script, "rust", monkeypatch, realtest_cost_semantics=False)
    fills = _fills(result)
    early = fills[fills.bar <= 10]
    assert len(early) and (early.fee == 0).all()
    assert columns.groupby(level="symbol").head(9)[["cm_adv20", "cm_vol20"]].isna().all().all()
    text = json.dumps([r.get("runtime_warnings") or r.get("engine_warnings") for r in result.results], default=str)
    assert "commission" in text.lower()


def test_columns_causal(tmp_path):
    model = _model(tmp_path)
    panel = _panel()
    base = cost_columns(panel, model_dir=model, raw_close=_raw_close(panel), etfs=["ETF1"])
    cut = DATES[30]
    changed = panel.copy()
    later = changed.index.get_level_values("date") > cut
    changed.loc[later, "C"] *= 1.7
    changed.loc[later, "V"] *= 0.1
    after = cost_columns(changed, model_dir=model, raw_close=_raw_close(changed), etfs=["ETF1"])
    upto = base.index.get_level_values("date") <= cut
    pd.testing.assert_frame_equal(base[upto], after[upto])
    assert not base[~upto].equals(after[~upto])
    # shuffled input rows give the same columns (rolling runs per symbol in date order)
    shuffled = cost_columns(panel.sample(frac=1, random_state=1), model_dir=model, etfs=["ETF1"])
    pd.testing.assert_frame_equal(shuffled.sort_index(), cost_columns(panel, model_dir=model, etfs=["ETF1"]))


def test_columns_values(tmp_path):
    model = _model(tmp_path)
    panel = _panel()
    cols = cost_columns(panel, model_dir=model, raw_close=_raw_close(panel), etfs=["ETF1"])
    assert list(cols.columns) == ["cm_price", "cm_adv20", "cm_vol20", "cm_etf",
                                  "cm_adj_open", "cm_adj_close", "cm_adj_mid"]
    aaa = panel.xs("AAA", level="symbol")
    got = cols.xs("AAA", level="symbol")
    t = 30
    dv = (aaa.C * aaa.V).to_numpy()[t - 19:t + 1]
    ret = (aaa.C / aaa.C.shift() - 1).to_numpy()[t - 19:t + 1]
    assert got.cm_adv20.iloc[t] == pytest.approx(np.median(dv))
    assert got.cm_vol20.iloc[t] == pytest.approx(np.std(ret, ddof=1) * np.sqrt(252))
    assert got.cm_price.iloc[t] == pytest.approx(2 * aaa.C.iloc[t])
    assert (got.cm_adj_open == 0.8).all() and (got.cm_adj_close == 1.25).all() and (got.cm_adj_mid == 1.1).all()
    low = cols.xs("LOW", level="symbol")
    assert (low[["cm_adj_open", "cm_adj_close", "cm_adj_mid"]] == 1.0).all().all() and (low.cm_etf == 0).all()
    assert (cols.xs("ETF1", level="symbol").cm_etf == 1).all()
    # a zero-volume day is not a dollar-volume observation
    quiet = panel.copy()
    quiet.loc[(DATES[t], "AAA"), "V"] = 0.0
    q = cost_columns(quiet, model_dir=model, etfs=["ETF1"]).xs("AAA", level="symbol")
    dv_q = (aaa.C * aaa.V).to_numpy()[t - 19:t]
    assert q.cm_adv20.iloc[t] == pytest.approx(np.median(dv_q))


# The default output of the synthetic model with its folder path replaced by <MODEL>: regenerating an existing preset must
# keep its behaviour. Changed on purpose on 2026-12-24, when auction orders stopped paying a spread and stops went to 1.1.
DEFAULT_SHA = {"default": "801b26e08bf21247a8fce05056b3a3a1a3fb9ee9ff401688e51570f1afaaed20",
               "stress": "fe3535f6a42ef29d2a6b69a3352bf4cba83df7e7a7c127ea313a942092a2ec1e"}


def _library_sha(model, path):
    import hashlib
    return hashlib.sha256(path.read_bytes().replace(str(model / "equity_formula.json").encode(), b"<MODEL>")).hexdigest()


@pytest.mark.parametrize("level", ["default", "stress"])
def test_default_library_bytes_unchanged(tmp_path, level):
    model = _model(tmp_path)
    plain = write_cost_library(model, tmp_path / "a.rts", level=level, commission_per_share=CPS)
    off = write_cost_library(model, tmp_path / "b.rts", level=level, commission_per_share=CPS, fill_kind=False)
    assert _library_sha(model, plain) == DEFAULT_SHA[level]
    assert plain.read_bytes() == off.read_bytes()


def test_fill_kind_library_text(tmp_path):
    """fill_kind=True adds the lag only to stop and limit exits."""
    model = _model(tmp_path)
    plain = write_cost_library(model, tmp_path / "a.rts", commission_per_share=CPS).read_text().splitlines()
    kind = write_cost_library(model, tmp_path / "b.rts", commission_per_share=CPS, fill_kind=True).read_text().splitlines()
    changed = [(a, b) for a, b in zip(plain, kind) if a != b]
    assert len(plain) == len(kind)
    assert [b.strip() for _, b in changed if not b.strip().startswith("//")] == [
        "CostMarket: If(IsExit and IsStopLimitFill, CmBpsMarket[1], CmBpsMarket) * FillValue / 10000",
        "CostStop: If(IsExit and IsStopLimitFill, CmBpsStop[1], CmBpsStop) * FillValue / 10000",
    ]


COST_BOOK = """Include: costs.rts

Settings:
    DataFile: {data}
    AccountSize: 100000000
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Strategy: {name}
    Side: Long
    Quantity: 100
    QtyType: Shares
    EntrySetup: DayOfWeek = 1 or DayOfWeek = 3
    EntryTime: NextOpen
    ExitTime: NextOpen
{exits}
    Commission: {item}
"""


@pytest.mark.parametrize("core", ["loop", "rust"])
@pytest.mark.parametrize("item", ["CostStop", "CostMarket"])
def test_fill_kind_mixed_market_and_stop_exits(tmp_path, monkeypatch, core, item):
    """NextOpen reads bar-1 with fill_kind. Resting stop and limit exits read bar-2 in both modes."""
    model = _model(tmp_path)
    panel = _panel()
    columns = cost_columns(panel, model_dir=model, raw_close=_raw_close(panel), etfs=["ETF1"])
    panel.join(columns).to_parquet(tmp_path / "panel.parquet")
    script = tmp_path / "book.rts"
    script.write_text(COST_BOOK.format(
        data=tmp_path / "panel.parquet", name="s_mixkind", item=item,
        exits="    ExitStop: C * 0.97\n    ExitLimit: C * 1.03\n    ExitRule: BarsHeld >= 2",
    ))
    order = "stop" if item == "CostStop" else "market"
    monkeypatch.setitem(ORDER, "s_mixkind", (order, order))
    write_cost_library(model, tmp_path / "costs.rts", commission_per_share=CPS, fill_kind=True)
    if core == "rust":
        with pytest.raises(RustFallbackRefused, match="IsStopLimitFill"):
            _run(script, core, monkeypatch, realtest_cost_semantics=False)
    else:
        conditional = _fills(_run(script, core, monkeypatch, realtest_cost_semantics=False))
        fills = conditional[conditional.bar > 20]
        assert {"market", "stop", "limit"} <= set(fills[fills.side == "exit"].kind)
        np.testing.assert_allclose(fills.fee.to_numpy(float), _expected(fills, columns, fill_kind=True), rtol=1e-9)
        # Keep every input row read by any fill, including the fill bar of any forced close.
        read = {(DATES[bar], f.symbol) for f in conditional.itertuples()
                if (bar := _feature_bar(f, fill_kind=True)) >= 0}
        panel.join(_wild_unused_features(columns, read)).to_parquet(tmp_path / "panel.parquet")
        after = _fills(_run(script, core, monkeypatch, realtest_cost_semantics=False))
        pd.testing.assert_frame_equal(conditional, after)

    panel.join(columns).to_parquet(tmp_path / "panel.parquet")
    write_cost_library(model, tmp_path / "costs.rts", commission_per_share=CPS)
    default = _fills(_run(script, core, monkeypatch, realtest_cost_semantics=False))
    old = default[default.bar > 20]
    np.testing.assert_allclose(old.fee.to_numpy(float), _expected(old, columns), rtol=1e-9)
    wrong = ~np.isclose(old.fee.to_numpy(float), _expected(old, columns, fill_kind=True), rtol=1e-9)
    assert (wrong == ((old.side == "exit") & old.kind.isin(["market", "eod"])).to_numpy()).all()
    read = {(DATES[bar], f.symbol) for f in default.itertuples() if (bar := _feature_bar(f)) >= 0}
    panel.join(_wild_unused_features(columns, read)).to_parquet(tmp_path / "panel.parquet")
    after = _fills(_run(script, core, monkeypatch, realtest_cost_semantics=False))
    pd.testing.assert_frame_equal(default, after)


@pytest.mark.parametrize("core", ["loop"])
@pytest.mark.parametrize("timing", ["ThisClose", "NextClose"])
def test_fill_kind_close_timed_limit_uses_previous_bar(tmp_path, monkeypatch, core, timing):
    model = _model(tmp_path)
    panel = _panel()
    columns = cost_columns(panel, model_dir=model, raw_close=_raw_close(panel), etfs=["ETF1"])
    data = tmp_path / "panel.parquet"
    panel.join(columns).to_parquet(data)
    script = tmp_path / "book.rts"
    script.write_text(COST_BOOK.format(
        data=data, name="s_close_limit", item="CostMarket",
        exits=f"    ExitLimit: 1\n    ExitLimitTime: {timing}\n    ExitRule: 0",
    ))
    monkeypatch.setitem(ORDER, "s_close_limit", ("market", "market"))
    write_cost_library(model, tmp_path / "costs.rts", commission_per_share=CPS, fill_kind=True)
    before = _fills(_run(script, core, monkeypatch, realtest_cost_semantics=False))
    exits = before[(before.bar > 20) & (before.side == "exit") & (before.kind == "limit")]
    assert not exits.empty
    np.testing.assert_allclose(exits.fee.to_numpy(float), _expected(exits, columns, fill_kind=True), rtol=1e-9)
    read = {(DATES[bar], f.symbol) for f in before.itertuples()
            if (bar := _feature_bar(f, fill_kind=True)) >= 0}
    assert any((DATES[f.bar], f.symbol) not in read for f in exits.itertuples())
    panel.join(_wild_unused_features(columns, read)).to_parquet(data)
    after = _fills(_run(script, core, monkeypatch, realtest_cost_semantics=False))
    pd.testing.assert_frame_equal(before, after)


def test_auction_orders_pay_no_spread():
    """A $2,000 order in a mid-sized stock costs about 1 bp at the open; 10% of an opening auction costs about 5 bps more."""
    small = dict(adv=40e6, vol=0.32, etf=0, level="default")
    assert _auction("moo", 2_000, **small) == pytest.approx(1.1, abs=0.4)
    assert _auction("moc", 2_000, **small) == pytest.approx(0.3, abs=0.1)
    tenth = 0.1 * 0.007 * 40e6
    assert _auction("moo", tenth, **small) - 1.1 == pytest.approx(5.0, abs=0.1)


def test_bad_level_refused(tmp_path):
    with pytest.raises(ValueError, match="level"):
        write_cost_library(_model(tmp_path), tmp_path / "c.rts", level="p99")


