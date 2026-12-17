"""Codex G7 review claims: one small case each, Python vs Rust."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

def flat(value=4097.0, rows=12, symbols=("AAA", "BBB"), freq="D"):
    dates = pd.date_range("2024-01-01", periods=rows, freq=freq)
    f = [pd.DataFrame({"date": dates, "symbol": s, "O": value, "H": value, "L": value, "C": value, "V": value}) for s in symbols]
    return pd.concat(f).set_index(["date", "symbol"]).sort_index()

def wave(rows=40, freq="D", gaps={"AAA": [15, 16, 30]}, late={"LATE": 6}):
    dates = pd.date_range("2024-01-01", periods=rows, freq=freq); frames = []
    for i, s in enumerate(["AAA", "BBB", "LATE"]):
        start = late.get(s, 0); k = np.arange(rows - start)
        c = 30 + .17 * k + 2.3 * np.sin(k * .71 + i)
        f = pd.DataFrame({"date": dates[start:], "symbol": s, "O": c + .13, "H": c + 1.1 + .2 * np.cos(k), "L": c - .9, "C": c, "V": 1000. + k})
        f = f.drop(index=[g for g in gaps.get(s, []) if g < len(f)])
        frames.append(f)
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()

def hourly():
    f = wave(freq="h"); f.attrs.update(timeframe="1h", bar_label="start"); return f

def S(**kw):
    base = dict(name="S", side="long", exit_rule="bars_held >= 1", qty_type="percent", quantity=0.2, max_positions=3)
    base.update(kw); return AdvancedStrategy(**base)

RT = {"allocator_mode": "realtest", "liquidate_on_end": True, "rt_execution_warmup": False}
D1 = {"N": {"expression": "1", "bar_size": "1d"}}
UNUSED = {"Unused": {"expression": "1", "bar_size": "1d"}}
TOPD = {"N": {"expression": "3", "bar_size": "1d"}, "Top": {"expression": "Highest(H,Min(BarNum,N))", "bar_size": "1d"}}
CASES = {
 "F1a_data": (flat, [S(entry_setup="Dollar > 16785408")], {**RT, "data_definitions": {**D1, "Dollar": {"expression": "MA(V*C,Min(BarNum,N))", "bar_size": "1d"}}}),
 "F1a_helper": (flat, [S(entry_setup="ma_dollar_1_avail > 16785408")], {**RT, "data_definitions": D1}),
 "F1a_helper_nodata": (flat, [S(entry_setup="ma_dollar_1_avail > 16785408")], dict(RT)),
 "F1b_lib_lag": (wave, [S(entry_setup="LagTop > 0")], {**RT, "use_available_bars": True, "library": {"LagTop": "Top[1]"}, "data_definitions": TOPD}),
 "F1b_field_lag": (wave, [S(entry_setup="Top[1] > 0")], {**RT, "use_available_bars": True, "data_definitions": TOPD}),
 "F1c_data": (wave, [S(entry_setup="C > Avg")], {**RT, "rt_library_use_available_bars": False, "data_definitions": {"N": {"expression": "5", "bar_size": "1d"}, "Avg": {"expression": "rt_ma(C,Min(BarNum,N))", "bar_size": "1d"}}}),
 "F1c_field": (wave, [S(entry_setup="C > rt_ma(C,Min(BarNum,N))")], {**RT, "rt_library_use_available_bars": False, "data_definitions": {"N": {"expression": "5", "bar_size": "1d"}}}),
 "F2_lib_top": (wave, [S(entry_setup="Not IsNaN(Top)")], {**RT, "use_available_bars": True, "rt_library_use_available_bars": False, "library": {"Top": "Highest(H,Min(BarNum,3))"}, "data_definitions": UNUSED}),
 "F2_lib_top_nodata": (wave, [S(entry_setup="Not IsNaN(Top)")], {**RT, "use_available_bars": True, "rt_library_use_available_bars": False, "library": {"Top": "Highest(H,Min(BarNum,3))"}}),
 "F2_1h": (hourly, [S(entry_setup="Not IsNaN(Top)")], {**RT, "timeframe": "1h", "use_available_bars": False, "library": {"Top": "highest_h_3_avail"}, "data_definitions": {"Unused": {"expression": "1", "bar_size": "1h"}}}),
 "F2_1h_nodata": (hourly, [S(entry_setup="Not IsNaN(Top)")], {**RT, "timeframe": "1h", "use_available_bars": False, "library": {"Top": "highest_h_3_avail"}}),
 "F2_entryskip_libdata": (wave, [S(entry_setup="C > 0", entry_skip="SkipTop")], {**RT, "use_available_bars": False, "library": {"SkipTop": "IsNaN(Top2)"}, "data_definitions": {"Top2": {"expression": "highest_h_3_avail", "bar_size": "1d"}}}),
 "F2_score_scalar": (wave, [S(entry_setup="C > 0", max_positions=1, setup_score="C", strategy_score="ma_5_avail * N")], {**RT, "use_available_bars": False, "data_definitions": {"N": {"expression": "1", "bar_size": "1d"}}}),
 "F2_1h_lib_strict": (hourly, [S(entry_setup="Not IsNaN(Top)")], {**RT, "timeframe": "1h", "use_available_bars": True, "rt_library_use_available_bars": False, "library": {"Top": "Highest(H,Min(BarNum,3))"}, "data_definitions": {"Unused": {"expression": "1", "bar_size": "1h"}}}),
 "F2_1h_daily_beside": (hourly, [S(entry_setup="Not IsNaN(Top)"), S(name="Day", entry_setup="C > 0", decision_timeframe="1d")], {**RT, "timeframe": "1h", "use_available_bars": False, "library": {"Top": "highest_h_3_avail"}}),
 "F3_roc": (wave, [S(entry_setup="C > 0")], {**RT, "library": {"Bad": "ROC(Window)"}, "data_definitions": {"Window": {"expression": "3", "bar_size": "1d"}}}),
 "F3_macd": (wave, [S(entry_setup="C > 0")], {**RT, "library": {"Bad": "MACD(Window,26)"}, "data_definitions": {"Window": {"expression": "3", "bar_size": "1d"}}}),
 "F3_sum": (lambda: wave(gaps={}, late={}), [S(entry_setup="C > 0")], {**RT, "library": {"Ok": "Sum(C,Window)"}, "data_definitions": {"Window": {"expression": "3", "bar_size": "1d"}}}),
 "F3_avg": (lambda: wave(gaps={}, late={}), [S(entry_setup="C > 0")], {**RT, "library": {"Ok": "Avg(C,Window)"}, "data_definitions": {"Window": {"expression": "3", "bar_size": "1d"}}}),
 "F4_trigger": (wave, [S(entry_setup="Not IsNaN(Top)")], {**RT, "use_available_bars": False, "library": {"Trigger": "Extern(~Daily,C)", "Top": "highest_h_3_avail"}}),
 "F4_no_trigger": (wave, [S(entry_setup="Not IsNaN(Top)")], {**RT, "use_available_bars": False, "library": {"Top": "highest_h_3_avail"}}),
}

def key(t): return (t["symbol"], t.get("entry_date"), t.get("exit_date"), float(t["entry_price"]), float(t["exit_price"]),
                    float(t["shares"]))


def final_equity(row):
    curve = row.get("equity_curve")
    return float(curve[-1]) if curve is not None and len(curve) else None


def exact(strategies, frame, options, refused=None):
    """Rust equals Python exactly (trade identities, entry/exit prices, shares, final equity by ==), or, with
    ``refused``, the run refuses with that reason and falls back with Python's result. Returns Python's rows."""
    out = {}
    for core in ("python", "rust"):
        r = run_backtest(strategies, frame.copy(), 100_000, {**options, "core": core})
        rows = r if isinstance(r, list) else [r]
        out[core] = rows
    py, ru = out["python"], out["rust"]
    reasons = [(row.get("core_fallback") or {}).get("reason", "") for row in ru]
    if refused is None:
        assert all(row.get("core_path") == "rust" for row in ru), reasons
    else:
        assert all(row.get("core_path") == "python" and refused in reason for row, reason in zip(ru, reasons)), reasons
    assert [sorted(map(key, row["trades"])) for row in py] == [sorted(map(key, row["trades"])) for row in ru]
    assert [final_equity(row) for row in py] == [final_equity(row) for row in ru]
    assert [row.get("build_warning_details", []) for row in py] == [row.get("build_warning_details", []) for row in ru]
    return py
def run(name):
    frame_fn, strategies, options = CASES[name]
    out = {}
    for core in ("python", "rust"):
        try:
            r = run_backtest(strategies, frame_fn(), 100_000, {**options, "core": core})
            rows = r if isinstance(r, list) else [r]
            rows = [x for x in rows if x.get("strategy_name") != "PORTFOLIO"] if len(rows) > 1 else rows
            out[core] = (rows[0].get("core_path"), (rows[0].get("core_fallback") or {}).get("reason", ""),
                         sorted((x.get("strategy_name"),) + key(t) for x in rows for t in x["trades"]),
                         [final_equity(x) for x in rows])
        except Exception as e:
            out[core] = ("ERR", f"{type(e).__name__}: {str(e)[:90]}", None, None)
    return out

if __name__ == "__main__":
    for name in (sys.argv[1:] or CASES):
        o = run(name); p, r = o["python"], o["rust"]
        same = p[2] == r[2] and p[0] != "ERR" or (p[0] == r[0] == "ERR")
        def brief(x): return f"{x[0]} n={None if x[2] is None else len(x[2])} first={None if not x[2] else [t[:2] for t in x[2][:3]]} {x[1]}"
        print(f"{name:22s} {'EQUAL' if same else 'DIFF '} | py {brief(p)} | rust {brief(r)}", flush=True)
