"""NQ IBS and ES 200-day trend, with explicit continuous-futures accounting.

Rules:
1. NQ: adjusted IBS < 0.2 buys this close; C > yesterday's H exits this close.
2. ES: adjusted C > SMA(200) enters; C <= SMA(200) exits, both next open.
3. Buy floor(equity / raw contract notional); retain that quantity until exit.
4. Use additive economic prices; debit two contract-side costs on a held roll.
5. Zero cash yield; final positions are marked, without a forced liquidation.
Sources: Pagonidis, The IBS Effect; Faber, https://mebfaber.com/white-papers/.
Features: raw-reference quantity expressions, point values, native roll cash flows.
Adapt: supply raw RTH daily OHLCV with contract identity and a verified roll map.

Roll-map old_roll_price/new_roll_price must be the two contract midpoints at
the same verified quote timestamp. The modeled roll changes contracts there,
without deleting overnight market movement. Costs are cash debits from the
guide; sampled quotes do not prove fills. effective_date is the first new-
contract RTH bar; both quote times must fall after the previous RTH close and
before this RTH open. A sparse trade-endpoint roll map is insufficient.
These are as-of book comparison times: an earlier observed BBO snapshot may
seed that book only when complete intervening data establish no book update.
Stored ratio-adjusted prices and FlexData's difference routine are not used.

Reference costs: ES 0.5 half tick + $1.50 per side; NQ close 2.5 half ticks +
$1.50, measured p75 in the cost guide's near-close quote sample. Overnight
rolls use off-window p75: ES 0.5 / NQ 1.5 half ticks, plus the same fee.
At $1m, many orders exceed supported touch size: these are linear cost proxies.
No margin/liquidation or actual contract-level roll fills are simulated.
Native exposure/fraction fields use analytical price levels; use the separately
returned raw_gross_exposure_frac for economic notional reporting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.results import build_results
from examples.strategy_library.single_asset import ibs_mean_reversion, trend_filter

POINT_VALUE = {"ES": 50., "NQ": 20.}
HALF_TICKS = {"ES": .5, "NQ": 2.5}
ROLL_HALF_TICKS = {"ES": .5, "NQ": 1.5}


def prepare_data(raw, rolls, symbol, *, roll_half_ticks=None):
    """Construct additive prices; raw is (date,symbol), rolls have common-clock mids.

    Forward splice gap g = new_mid - old_mid. Add g to all earlier bars,
    so a carried point change is raw_new_C - raw_old_C - g. The roll itself
    retains quantity and costs one exit plus one entry. Never size on this level.
    """
    pv = POINT_VALUE[symbol]
    required = {"prev_contract","next_contract","effective_date","old_roll_price",
                "new_roll_price","old_quote_time","new_quote_time"}
    if not required.issubset(rolls.columns):
        raise ValueError("rolls require verified common-clock old/new contract quotes")
    data = raw.loc[(slice(None), [symbol]), :].sort_index().copy()
    dates = pd.DatetimeIndex(data.index.get_level_values("date"))
    if dates.has_duplicates or dates.tz is not None:
        raise ValueError("supply unique timezone-naive RTH session dates")
    if "contract" not in data or data.contract.isna().any():
        raise ValueError("raw daily data requires complete observed contract identity")
    if not np.isfinite(data[["O", "H", "L", "C"]]).all().all() or (data.C <= 0).any():
        raise ValueError("supply finite raw OHLC and positive raw contract closes")
    contracts = data.contract.astype(str).to_numpy()
    gaps = np.zeros(len(data))
    costs = np.zeros(len(data))
    half = ROLL_HALF_TICKS[symbol] if roll_half_ticks is None else float(roll_half_ticks)
    if half < 0 or not np.isfinite(half):
        raise ValueError("roll half-spread must be finite and nonnegative")
    for i in np.flatnonzero(contracts[1:] != contracts[:-1]) + 1:
        candidates = rolls.loc[
            (rolls.prev_contract.astype(str) == contracts[i-1]) &
            (rolls.next_contract.astype(str) == contracts[i]) &
            (pd.to_datetime(rolls.effective_date) == dates[i])]
        if len(candidates) != 1:
            raise ValueError(f"need one verified roll for {dates[i].date()} {contracts[i-1]} -> {contracts[i]}")
        event = candidates.iloc[0]
        old_time = pd.Timestamp(event.old_quote_time)
        new_time = pd.Timestamp(event.new_quote_time)
        old_close = (dates[i-1] + pd.Timedelta(hours=16)).tz_localize("America/New_York")
        new_open = (dates[i] + pd.Timedelta(hours=9,minutes=30)).tz_localize("America/New_York")
        if old_time.tz is None or new_time.tz is None or old_time != new_time or not old_close <= old_time <= new_open:
            raise ValueError("roll quotes must share one timestamp between old RTH close and new RTH open")
        if min(float(event.old_roll_price),float(event.new_roll_price)) <= 0:
            raise ValueError("roll quote midpoints must be positive")
        gap = float(event.new_roll_price) - float(event.old_roll_price)
        if not np.isfinite(gap):
            raise ValueError("roll transition prices must be finite")
        gaps[i] = gap
        costs[i] = 2 * (half * .25 * pv + 1.50) / pv
    offset = np.cumsum(gaps[::-1])[::-1] - gaps
    for field in ("O", "H", "L", "C"):
        data[f"raw_{field}"] = data[field]
        data[field] = data[field] + offset
    if (data[["O", "H", "L", "C"]] <= 0).any().any():
        raise ValueError("native price path needs positive additive levels; choose a disclosed constant anchor")
    data["futures_roll_cost"] = costs
    data["roll_gap"] = gaps
    return data


def create_strategy(symbol, *, threshold=.2, half_ticks=None):
    """Fixed rule, raw contract sizing, dollar costs proportional to filled quantity."""
    half = HALF_TICKS[symbol] if half_ticks is None else float(half_ticks)
    if half < 0 or not np.isfinite(half):
        raise ValueError("half-spread must be finite and nonnegative")
    base = (ibs_mean_reversion.create_strategy(symbol, threshold)
            if symbol == "NQ" else trend_filter.create_strategy(symbol))
    return AdvancedStrategy.from_base(base, name=f"Futures_{base.name}",
        qty_type="shares", quantity=1.,
        quantity_expr=f"S.Equity / (raw_C * {POINT_VALUE[symbol]})",
        commission=f"FillShares * {half * .25 * POINT_VALUE[symbol] + 1.50}")


def prepare_signals(data, symbol, *, threshold=.2, exit_lookback=1,
                    ma_days=200, confirmation_days=1):
    if symbol == "NQ":
        return ibs_mean_reversion.prepare_data(data, exit_lookback)
    return trend_filter.prepare_data(data, ma_days, confirmation_days)


def run(data, symbol, *, initial_capital=1_000_000., threshold=.2,
        half_ticks=None, start=None, benchmark=False):
    """Native compiler/driver route preserves scalar roll-source provenance.

    Full warmup data may precede start. Quantity formulas read the setup bar's raw
    C: NQ fills at that close; ES fills at the next open, sized from the decision
    close (the fill bar's own prices are not known when the order is sized). These
    single-position strategies enter only when flat;
    S.Equity then contains realized cash and cannot read an open position's future
    close. The artificial adjusted-price principal may require negative bookkeeping
    cash; allow_negative_free_cash bypasses that price-level clip. Raw entry
    notional remains <= equity. It is not authorization for economic leverage.
    """
    strategy = create_strategy(symbol, threshold=threshold, half_ticks=half_ticks)
    if benchmark:
        benchmark_half = (.5 if symbol == "ES" else 1.) if half_ticks is None else half_ticks
        strategy = create_strategy(symbol, half_ticks=benchmark_half)
        strategy.entry_setup = "1"
        strategy.exit_rule = "0"
        strategy.entry_time = None  # Unshifted constant instruction; native default fills at open.
        strategy.exit_time = "next_open"
        strategy.quantity_expr = f"S.Equity / (raw_O * {POINT_VALUE[symbol]})"
    options = dict(account_model="usd_futures_margin", asset_class="futures",
        point_value=POINT_VALUE[symbol],
        instrument_metadata_by_symbol={symbol:{"point_value":POINT_VALUE[symbol],"price_currency":"USD"}},
        qty_round_step=1.,
        allow_negative_free_cash=True, fee_model="commission", slippage_bps=0.,
        commission_rate=0., commission_fixed=0., roll_cost_policy="apply",
        continuous_futures_policy="back_adjusted_continuous", bar_core="off",
        liquidate_on_end=False, attribute_roll_per_trade=True)
    if benchmark:
        options["use_prev_bar_for_entries"] = False  # Constant initial-buy instruction is known before the first open.
    dates = list(pd.DatetimeIndex(data.index.get_level_values("date")))
    if start is not None:
        options["start_idx"] = int(pd.DatetimeIndex(dates).searchsorted(pd.Timestamp(start)))
    mats = {column:data[column].to_numpy(dtype=float).reshape(-1,1)
            for column in data if column != "contract"}
    mats.update(roll_cost_policy="apply", roll_cost_source="verified_common_clock_quotes")
    portfolio = compile_portfolio([strategy], mats, options=options,
        initial_capital=initial_capital, dates=dates, symbols=[symbol])
    portfolio.symbols = [symbol]
    portfolio.bar_dates = dates
    state = run_simulation(portfolio, options=options)
    result = build_results(state, portfolio)[-1]
    result["raw_gross_exposure_frac"] = (
        np.asarray(result["gross_exposure_frac"]) * data.raw_C.to_numpy() / data.C.to_numpy()).tolist()
    if state.active[0,0]:
        result["open_position"] = {"entry_date":int(state.entry_bar_idx[0,0]),
            "shares":float(state.shares[0,0]),"entry_price":float(state.fill_price_exec[0,0])}
    return result


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", help="User-owned raw RTH (date,symbol) OHLCV parquet, with contract")
    parser.add_argument("rolls", help="User-owned common-clock quote roll-map parquet")
    parser.add_argument("--symbol", choices=tuple(POINT_VALUE), required=True)
    args = parser.parse_args()
    prepared = prepare_data(pd.read_parquet(args.raw),pd.read_parquet(args.rolls),args.symbol)
    result = run(prepare_signals(prepared,args.symbol),args.symbol)
    print(json.dumps({"final_equity":result["final_equity"],"completed_trades":len(result["trades"])},indent=2))
