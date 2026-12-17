"""R27 refused-entry books (also the sweep generator): many refusal reasons under the RealTest and sequential selectors."""
import numpy as np, pandas as pd
from photontest import AdvancedStrategy


def frame_for(rng, n_sym, n_bars, hourly=False, gaps=0.0, zero_vol=0.0):
    dates = pd.bdate_range("2022-01-03", periods=n_bars)
    frames = []
    for k in range(n_sym):
        c = (20 + 9 * k) * np.exp(np.cumsum(rng.normal(0, .02, n_bars)))
        o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, .006, n_bars))
        spread = np.abs(rng.normal(0, .01, n_bars))
        v = rng.integers(1000, 50000, n_bars).astype(float)
        v[rng.random(n_bars) < zero_vol] = 0.0
        score = rng.normal(0, 1, n_bars)
        score[rng.random(n_bars) < .15] = np.nan
        frames.append(pd.DataFrame({"O": o, "H": np.maximum(o, c) * (1 + spread), "L": np.minimum(o, c) * (1 - spread),
                                    "C": c, "V": v, "X_SCORE": score, "X_CAT": float(k % 2 + 1)},
                                   index=pd.MultiIndex.from_product([dates, [f"S{k}"]], names=["date", "symbol"])))
    frame = pd.concat(frames).sort_index()
    if gaps:
        keep = rng.random(len(frame)) >= gaps
        frame = frame[keep]
    if hourly:
        d = frame.index.get_level_values(0).unique().sort_values()
        days = pd.bdate_range(d[0], periods=len(d) // 7 + 1)
        hours = {x: days[i // 7] + pd.Timedelta(hours=10 + i % 7) for i, x in enumerate(d)}
        frame = frame.rename(index=hours, level=0)
        frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def book(seed, selector):
    rng = np.random.default_rng(seed)
    hourly = rng.random() < .25
    frame = frame_for(rng, int(rng.integers(3, 6)), int(rng.integers(60, 120)), hourly=hourly,
                      gaps=float(rng.choice([0, 0, .03])), zero_vol=float(rng.choice([0, .05])))
    rt = selector == "realtest"
    specs = []
    for si in range(int(rng.integers(2, 4))):
        side = "short" if rng.random() < .35 else "long"
        spec = dict(name=f"s{si}", side=side,
                    entry_setup=str(rng.choice(["C > MA(C, 5)", "C < MA(C, 8)", "ROC(C, 3) > 0", "C > C[1]", "1"])),
                    setup_score=str(rng.choice(["ROC(C, 5)", "-ROC(C, 3)", "C", "X_SCORE"])),
                    exit_rule=str(rng.choice(["BarsHeld >= 2", "BarsHeld >= 4", "C < MA(C, 10)"])),
                    max_positions=int(rng.integers(1, 4)),
                    qty_type=str(rng.choice(["percent", "percent", "shares"])))
        spec["quantity"] = (float(rng.choice([.1, .3, .6])) if spec["qty_type"] == "percent"
                            else float(rng.choice([50, 400, 3000])))
        kind = str(rng.choice(["market", "close"] + (["limit", "stop"] if rt else [])))
        if kind == "limit":
            spec["entry_limit"] = "C * 1.01" if side == "short" else str(rng.choice(["C * 0.99", "L"]))
        elif kind == "stop":
            spec["entry_stop"] = "H * 1.005" if side == "long" else "L * 0.995"
        elif kind == "close":
            spec["entry_time"] = "this_close"
        if rng.random() < .3:
            spec["entry_skip"] = str(rng.choice(["O > C[1] * 1.01", "O < C[1] * 0.99"]))
        if rng.random() < .3:
            spec["category"] = "X_CAT"
            spec["max_same_cat"] = 1
        if rt:
            if rng.random() < .5:
                spec["max_per_turn"] = int(rng.integers(1, 3))
            if rng.random() < .3:
                spec["max_setups"] = int(rng.integers(1, 3))
            if rng.random() < .3:
                spec["setup_skip"] = str(rng.choice(["C < C[2]", "RTEntries > 4", "NetExp > 0.5"]))
        elif rng.random() < .2:
            spec["setup_skip"] = "RTEntries > 3"
        specs.append(spec)
    options = dict(timeframe="1h" if hourly else "1d", selector_mode=selector, allocator_mode=selector,
                   liquidate_on_end=True, fee_model="commission", commission_fixed=float(rng.choice([0., 1.])),
                   allow_opposite_same_sym=bool(rng.random() < .5),
                   allow_multi_strategy_same_symbol=bool(rng.random() < .3),
                   allow_negative_free_cash=bool(rng.random() < .3),
                   rt_skip_zero_volume_fills=bool(rng.random() < .5))
    if hourly:
        options.update(bar_label="end", time_index_guard="off")
    if rt:
        options.update(rt_selection_mode=str(rng.choice(["turns", "default"])),
                       entry_order_days=int(rng.choice([1, 2, 3])))
        if rng.random() < .5:
            group = {"name": "grp", "strategies": [s["name"] for s in specs]}
            for key, values in (("max_positions", [1, 2, 3]), ("max_same_symbol", [1]), ("max_entries", ["Max(0, 1 - PosCount)", "Max(0, 2 - PosCount)"]),
                                ("max_new_positions", [1, 2]), ("max_gross_exposure", [.4, .8]),
                                ("max_net_exposure", [.3]), ("min_net_exposure", [-.2]),
                                ("max_symbol_exposure", [.15, .3])):
                if rng.random() < .3:
                    group[key] = values[int(rng.integers(len(values)))]
            options.update(rt_group_caps=True, stats_groups=[group])
        if rng.random() < .4:
            options.update(exposure_mode="weight", max_gross_exposure=float(rng.choice([.6, 1.0])))
            if rng.random() < .5:
                options.update(max_long_net_exposure=.5, max_short_net_exposure=.3)
        if rng.random() < .3:
            options["max_symbol_exposure"] = float(rng.choice([.2, .4]))
        if rng.random() < .2:
            options.update(enable_leverage=True, max_leverage=1.5)
    return (lambda: [AdvancedStrategy(**s) for s in specs]), frame, options
