"""Walk-forward for RTS scripts in one continuous run with carried positions (B20).

Research tool only; nothing here changes the engine.

``switched_source(script, segments)`` turns per-segment ``Parameters`` values into one script
whose formulas switch on the decision date: a formula that reads a switched parameter becomes
``If(BarDate < b2, f[p1], If(BarDate < b3, f[p2], f[p3]))``. Data and Library items that depend
on a switched parameter, directly or through other items, are copied once per distinct parameter
vector (``A__wf1``, ``A__wf2``, ...) with references renamed inside the copy, so every variant is
prepared over the full history; the choice between variants happens only in the consuming
strategy formula (``Quantity`` and the importer's expression fields). From the first bar of a new
segment, ``B: MA(A, 2)`` therefore reads ``MA(A__wf2, 2)``, never an average across the switch.
A boundary is a decision date: an order decided on a bar dated on or after it uses the new values
(a NextOpen entry decided on the boundary bar fills the next bar; a ThisClose entry fills on it).
Switched parameters are removed from ``Parameters``, so a reference the rewrite missed fails loudly.
A switched parameter or item used anywhere else (Settings, StatsGroup, ``MaxPositions``, output
formulas, a name inside a string) raises ``ValueError`` naming it, the section and the key.

``walk_forward_script(script, grid, first_oos=...)`` runs every grid candidate once over the full
span, scores each in-sample window by a recency-weighted Sharpe (half-life 4 years, age measured
from the window end; ``prompts/RESEARCH_DEFAULTS.md``: recent-only selection scored worse, so
windows are anchored by default), and runs the chosen values as one stitched ``run_rts`` that
starts flat at ``first_oos`` and carries positions, orders, cash and S.* state across every
boundary, plus one baseline run with the authored values over the same span.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from datetime import timedelta
from itertools import product
import math
from numbers import Real
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from photontest.metrics.calculator import calendar_periods_per_year

MAX_SEGMENTS = 40  # each distinct vector prepares its own copy of every switched indicator
MAX_CANDIDATES = 5000  # as RTS Optimize
_STRING = re.compile(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'")
_ITEM = re.compile(r"\bItem\s*\(\s*(\"[^\"]*\"|'[^']*')", re.I)  # Item("Name") reads a variable by name


def _names(value):
    """(start, end, text) of every NAME token, read with the expression parser's own lexer.

    Quoted strings are masked; characters the lexer cannot read (RTS-only punctuation) are
    stepped over, as ``rts_variants`` does for numbers.
    """
    from lark.exceptions import UnexpectedCharacters
    from photontest.expr_parser import _parser

    masked = _STRING.sub(lambda m: " " * len(m[0]), value)
    found, cursor = [], 0
    while cursor < len(masked):
        try:
            for token in _parser.lex(masked[cursor:]):
                if token.type == "NAME":
                    found.append((cursor + token.start_pos, cursor + token.end_pos, str(token)))
            break
        except UnexpectedCharacters as exc:
            cursor += exc.pos_in_stream + 1
    return found


def _number(value):
    text = str(int(value)) if float(value).is_integer() else repr(float(value))
    return f"({text})" if value < 0 else text


def _segments(segments):
    out = []
    for when, params in segments:
        day = pd.Timestamp(when).normalize()
        values = {}
        for name, value in dict(params).items():
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"Parameter {name!r} must be a finite number")
            values[str(name)] = value
        if out and day <= out[-1][0]:
            raise ValueError("Segments must be in strictly increasing date order")
        if out and {k.casefold() for k in values} != {k.casefold() for k in out[0][1]}:
            raise ValueError("Every segment must set the same parameters")
        if out and _key(values) == _key(out[-1][1]):
            continue  # consecutive equal segments merge
        out.append((day, values))
    if not out:
        raise ValueError("Give at least one segment")
    return out


def _key(values):
    return tuple(sorted((k.casefold(), float(v)) for k, v in values.items()))


def switched_source(script, segments: Sequence[tuple[Any, Mapping[str, float]]], *, source_text=None) -> str:
    """Effective script text whose parameters take each segment's values from its start date.

    ``segments`` is ``[(start_date, {"Len": 10}), ...]`` in date order; the first covers every
    earlier bar. With one segment (after merging equal neighbours) this is
    ``variant_source(script, params=...)``. More than 40 segments raise.
    """
    from photontest.rts_import import (_DATA_CONTROLS, _EXPR_FIELD_MAP, _ORDER_TIF_ATTRIBUTE, _RX_KEYVAL,
                                       _RX_TOP_SECTION)
    from photontest.rts_variants import _snapshot, variant_source

    segs = _segments(segments)
    if len(segs) == 1:
        return variant_source(script, params=segs[0][1], source_text=source_text)
    if len(segs) > MAX_SEGMENTS:
        raise ValueError(f"At most {MAX_SEGMENTS} segments (indicator memory grows with each one); got {len(segs)}")
    vectors, variant_of = [], []
    for _, values in segs:
        if _key(values) not in [_key(v) for v in vectors]:
            vectors.append({k.casefold(): v for k, v in values.items()})
        variant_of.append([_key(v) for v in vectors].index(_key(values)))
    switched = {name for name in vectors[0] if len({v[name] for v in vectors}) > 1}
    base = variant_source(script, params=segs[0][1], source_text=source_text)
    _, _, index, _ = _snapshot(script, base)
    lines = list(index.lines)
    entries = [e for e in index.entries if e.key is not None and e.section not in {"notes"}]
    spelled = {e.key: _RX_KEYVAL.match(lines[e.start]).group(1) for e in entries}
    headers = {(e.section, e.name): _RX_TOP_SECTION.match(lines[e.start]) for e in index.entries if e.key is None}
    text_of = {id(e): index.value_text(e) for e in entries}
    refs = {id(e): {t.casefold() for _, _, t in _names(text_of[id(e)])} for e in entries}
    definitions: dict[str, list] = {}
    for e in entries:
        if e.section in {"data", "library"} and e.key not in _DATA_CONTROLS:
            definitions.setdefault(e.key, []).append(e)
    clash = sorted(switched & set(definitions))
    if clash:
        raise ValueError(f"Switched parameter {spelled[clash[0]]} is also a Data or Library name")
    affected: set[str] = set()
    while True:
        grown = {name for name, defs in definitions.items()
                 if any(refs[id(e)] & (switched | affected) for e in defs)} - affected
        if not grown:
            break
        affected |= grown
    names = switched | affected
    for name in sorted(affected):
        if len(definitions[name]) > 1:
            raise ValueError(f"{spelled[name]} depends on a switched parameter and is defined more than once; "
                             "walk-forward cannot switch a repeated Data or Library name")

    def cause(name):
        if name in switched:
            return f"Switched parameter {spelled[name]}"
        roots = sorted(n for n in switched if n in closure(name))
        return f"{spelled[name]} depends on switched parameter {spelled[roots[0]]} and"

    def where(e):
        header = headers[(e.section, e.name)]
        return " ".join(filter(None, (header.group(1), header.group(2)))) + f": {spelled[e.key]}"

    def closure(name, seen=None):
        seen = set() if seen is None else seen
        for e in definitions.get(name, ()):
            for ref in refs[id(e)] - seen:
                seen.add(ref)
                closure(ref, seen)
        return seen

    def render(value, variant):
        pieces, last = [], 0
        for start, end, token in _names(value):
            folded = token.casefold()
            if folded in switched:
                new = _number(vectors[variant][folded])
            elif folded in affected:
                new = f"{token}__wf{variant + 1}"
            else:
                continue
            pieces += [value[last:start], new]
            last = end
        return "".join(pieces + [value[last:]])

    consumers = {key.casefold() for key in _EXPR_FIELD_MAP} | {"quantity"}
    taken = set(definitions) | {e.key for e in entries if e.section == "parameters"}
    for e in entries:
        value = text_of[id(e)]
        for literal in _ITEM.findall(value):
            inner = literal[1:-1].strip().casefold()
            pattern = re.escape(inner).replace(r"\{\#\}", r"-?\d+")
            hit = next((n for n in sorted(names) if re.fullmatch(pattern, n)), None)
            if hit is not None:
                raise ValueError(f"{spelled[hit]} switches between walk-forward segments but {where(e)} reads it "
                                 "by name in a string; use the name directly")
        match = _RX_KEYVAL.match(lines[e.start])
        if e.section == "parameters":
            if e.key in switched:
                for line in range(e.start, e.end + 1):
                    lines[line] = ""  # a reference the rewrite missed then fails loudly
            continue
        hits = refs[id(e)] & names
        if not hits:
            continue
        if e.key in affected and e.section in {"data", "library"}:
            copies = []
            for variant in range(len(vectors)):
                copy = f"{match.group(1)}__wf{variant + 1}"
                if copy.casefold() in taken:
                    raise ValueError(f"Cannot name the walk-forward copy {copy!r}: the script already uses it")
                copies.append(lines[e.start][:match.start(1)] + copy
                              + lines[e.start][match.end(1):match.start(2)] + render(value, variant))
            lines[e.start] = "\n".join(copies)
        elif e.section in {"strategy", "benchmark", "template"} and e.key in consumers:
            attributes = [m.group(0) for m in _ORDER_TIF_ATTRIBUTE.finditer(value)]
            expression = _ORDER_TIF_ATTRIBUTE.sub("", value).strip()
            wrapped = render(expression, variant_of[-1])
            for k in range(len(segs) - 2, -1, -1):
                wrapped = (f"If(BarDate < {segs[k + 1][0]:%Y%m%d}, "
                           f"{render(expression, variant_of[k])}, {wrapped})")
            lines[e.start] = lines[e.start][:match.start(2)] + " ".join([wrapped, *attributes])
        else:
            raise ValueError(f"{cause(sorted(hits)[0])} is used in {where(e)}; only Data, Library, Quantity and "
                             "strategy formula fields can switch between walk-forward segments")
        for line in range(e.start + 1, e.end + 1):
            lines[line] = ""  # continuations were joined into the rewritten line
    return "\n".join(lines) + "\n"


def named_numbers(script, rows, *, source_text=None, file_bindings=None) -> tuple[str, dict[str, str]]:
    """The effective script with each of these numbers (rows of ``rts_variants._numbers``) as a Parameter of its own, as
    ``switched_source`` takes them, and the Parameter of each row's name. Scan, Graphs and the other sections a Test does not
    trade by are left out: they may read what switches."""
    from photontest.rts_variants import _REPORT_SECTIONS, _offset, _replace, _snapshot

    _, parsed, index, _ = _snapshot(script, source_text, file_bindings)
    lines = parsed.effective_source.splitlines()
    for entry in index.entries:
        if entry.section in _REPORT_SECTIONS:
            lines[entry.start:entry.end + 1] = [""] * (entry.end + 1 - entry.start)
    text = "\n".join(lines) + "\n"
    names, patches, added = {}, [], []
    for k, row in enumerate(rows, 1):
        section, key, value, start, _ = row["_at"]
        if section == "parameters":
            names[row["name"]] = key
            continue
        names[row["name"]] = new = f"Nearby{k}"
        added.append(f"    {new}: {_number(row['value']).strip('()')}")
        a, b, c, d = row["_effective"]
        begin, stop = _offset(text, a, b), _offset(text, c, d)
        if "_shorthand" in row:  # MA20 is MA(C, 20)
            word = re.search(r"[A-Za-z]+$", value[:start])[0]
            begin, new = begin - len(word), f"{word}({'' if word.casefold() in {'atr', 'adx', 'cci'} else 'C, '}{new})"
        patches.append((begin, stop, new))
    text = _replace(text, patches)
    return (text.rstrip("\n") + "\n\nParameters:\n" + "\n".join(added) + "\n" if added else text), names


def _best_until(returns: pd.DataFrame, end, half_life_years: float) -> tuple[int, np.ndarray]:
    """The column with the best weighted Sharpe, and the score of each; ties go to the first."""
    scores = np.array([weighted_sharpe(returns[c], end, half_life_years) for c in returns])
    return int(np.argmax(np.where(np.isnan(scores), -np.inf, scores))), scores


def weighted_sharpe(returns: pd.Series, end, half_life_years: float = 4.0) -> float:
    """Annualized Sharpe of daily ``returns`` weighted ``0.5 ** (age / half_life)``, age in years from ``end``.

    Annualized on the returns' calendar: 365 periods a year when the dates trade on weekends, else 252.

    NaN with fewer than two returns or a zero weighted deviation.
    """
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    age = (pd.Timestamp(end) - pd.DatetimeIndex(r.index)).days.to_numpy() / 365.25
    weights = 0.5 ** (np.clip(age, 0, None) / half_life_years)
    mean = np.average(r.to_numpy(), weights=weights)
    variance = np.average((r.to_numpy() - mean) ** 2, weights=weights)
    periods = calendar_periods_per_year(r.index)
    return float(mean / math.sqrt(variance) * math.sqrt(periods)) if variance > 0 else float("nan")


def _sharpe(returns) -> float:
    series = pd.Series(returns).dropna()
    r = np.asarray(series, dtype=float)
    deviation = float(np.std(r)) if r.size else 0.0
    periods = calendar_periods_per_year(series.index)
    return float(np.mean(r) / deviation * math.sqrt(periods)) if deviation else float("nan")


def _period_metrics(returns: pd.Series, half_life_years: float) -> dict:
    if returns.empty:
        return {"Sharpe": np.nan, "weighted Sharpe": np.nan, "CAGR": np.nan, "MaxDD": np.nan}
    curve = (1.0 + returns).cumprod()
    years = (returns.index[-1] - returns.index[0]).days / 365.25
    drawdown = 1.0 - np.concatenate([[1.0], curve.to_numpy()]) / np.maximum.accumulate(
        np.concatenate([[1.0], curve.to_numpy()]))
    return {"Sharpe": _sharpe(returns),
            "weighted Sharpe": weighted_sharpe(returns, returns.index[-1], half_life_years),
            "CAGR": float(curve.iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else np.nan,
            "MaxDD": float(drawdown.max())}


def _label(combo):
    return ", ".join(f"{name}={_number(value).strip('()')}" for name, value in combo.items())


def _daily_returns(result):
    """Daily account returns of a run (PORTFOLIO row, else the first); the first bar's is against the start capital."""
    from photontest.metrics.calculator import daily_returns

    return daily_returns(next((r for r in result.results if r.get("strategy_name") == "PORTFOLIO"), result.results[0]))


@dataclass
class ScriptWalkForward:
    """Result of ``walk_forward_script``; see its docstring for each field."""
    windows: pd.DataFrame
    stitched: Any
    baseline: Any
    stitched_text: str
    stats: pd.DataFrame
    stability: pd.DataFrame
    mean_oos_percentile: float
    candidate_returns: pd.DataFrame


def walk_forward_script(script, grid: Mapping[str, Sequence[float]], *, first_oos, oos_months=12, anchored=True,
                        is_years=None, min_is_years=3.0, half_life_years=4.0, end=None, keep=None, drop=None,
                        source_text=None, data=None, engine_options=None, workers=1, trial_log=None
                        ) -> ScriptWalkForward:
    """Walk-forward over ``Parameters`` values in one continuous run that carries positions.

    1. Every combination of ``grid`` (at most 5000) runs once over the full span through ``end``
       (one shared data frame). A failed candidate raises, naming it. Every run sees the bars after
       ``end`` as a sealed holdout hides them, so ``EndDate: Latest`` and ``NumBars`` count from the
       last bar on or before ``end`` (the result equals a run on the file cut at ``end``). An ``Offsets:``
       script and a Parent (``tf_data``) timeframe source cannot be cut that way yet and refuse ``end``.
    2. OOS window k starts ``first_oos + k * oos_months`` (calendar months); its IS ends the bar
       before and starts at the data start (``anchored``) or ``is_years`` earlier. An IS shorter
       than ``min_is_years`` raises.
    3. Each candidate's IS score is ``weighted_sharpe`` of its daily returns inside the IS,
       half-life ``half_life_years``, age from the IS end; the highest wins, ties go to grid order.
       Slicing one full-span run per candidate is causal and costs one run per candidate.
    4. The chosen values run as one ``run_rts`` of ``switched_source`` text with ``analysis_start``
       at ``first_oos`` (flat start, all statistics are OOS); the baseline runs the authored values.

    Fields: ``windows`` (one row per window: IS/OOS dates, the chosen value per parameter,
    ``is_score``, plain ``is_sharpe``, ``gap_to_runner_up``, the stitched run's ``oos_return`` and
    ``oos_sharpe``, and ``oos_percentile``: the chosen candidate's OOS Sharpe percentile among all
    candidates, where 50 means no selection skill); ``stitched`` and ``baseline`` (``RTSRunResult``);
    ``stitched_text``; ``stats`` (rows stitched and baseline; columns full OOS, 2018+ and 2025+ by
    Sharpe, weighted Sharpe, CAGR and MaxDD); ``stability`` (per parameter: values per window,
    switches, share of the most common value) and ``mean_oos_percentile``; ``candidate_returns``
    (daily returns, dates x candidates, for PBO). Every candidate counts as a try of the script in ``trial_log``, as in
    ``run_rts``.
    """
    from photontest.research.optimizer import _parent_spawn_environment
    from photontest.realtest_execution import run_rts
    from photontest.rts_variants import (_initialize_variant_worker, _shared_sweep_data, book_family, log_jobs, run_variant,
                                         variant_source)

    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 4:
        raise ValueError("workers must be an integer between 1 and 4")
    if isinstance(oos_months, bool) or not isinstance(oos_months, int) or oos_months < 1:
        raise ValueError("oos_months must be a positive integer")
    if not anchored and (is_years is None or is_years <= 0):
        raise ValueError("Rolling windows (anchored=False) need a positive is_years")
    if "analysis_start" in (engine_options or {}):
        raise ValueError("walk_forward_script sets analysis_start itself (first_oos); remove it from engine_options")
    names = list(grid)
    axes = [list(grid[name]) for name in names]
    if not names or any(not axis for axis in axes):
        raise ValueError("grid must map each parameter to a non-empty list of values")
    combos = [dict(zip(names, values)) for values in product(*axes)]
    if len(combos) > MAX_CANDIDATES:
        raise ValueError(f"grid has {len(combos)} candidates; at most {MAX_CANDIDATES}")
    path = str(Path(script).expanduser().resolve())
    text = variant_source(script, keep=keep, drop=drop, source_text=source_text)
    book = book_family(script, source_text, data)  # days set aside for the whole book hold for a part of it

    # The day after ``end``: every import and load below hides the bars from it on (``run_rts`` holdout_start).
    # The calendar day after; a tz-aware ``end`` counts in its own zone (a 25-hour day must not lose its date).
    hidden_from = None if end is None else (pd.Timestamp(end).date() + timedelta(days=1)).isoformat()

    def job(label, execution_text):
        return {"variant_id": label, "numbers": {}, "path": path, "execution_text": execution_text,
                "data": data, "engine_options": engine_options, "holdout_start": hidden_from, "book": book}

    jobs = [job(_label(c), variant_source(script, params=c, source_text=text)) for c in combos]
    frame = _shared_sweep_data(jobs + [job("baseline", text)])
    if frame is None:
        raise ValueError("Could not load one shared data frame for every candidate (the candidates need different "
                         "data loads, or the script does not run); check it with run_script first")
    if workers > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_initialize_variant_worker, initargs=(frame, workers)) as pool:
            with _parent_spawn_environment():
                rows = list(pool.map(run_variant, jobs))
    else:
        rows = [run_variant(j, _loaded_data=frame) for j in jobs]
    counted = log_jobs(jobs, rows, trial_log)
    for row in rows:
        if row["status"] != "completed":
            raise ValueError(f"Candidate {row['variant_id']} failed: {row.get('error')}")
    returns = pd.concat({row["variant_id"]: pd.Series(row["equity"]["returns"], index=pd.to_datetime(
        row["equity"]["dates"]), dtype=float) for row in rows}, axis=1)
    dates = returns.index
    labels = list(returns.columns)

    first = pd.Timestamp(first_oos).normalize()
    starts = []
    while not starts or starts[-1] <= dates[-1]:
        starts.append(first + pd.DateOffset(months=oos_months * len(starts)))
    starts = starts[:-1]
    if not starts:
        raise ValueError(f"first_oos {first.date()} is after the last bar {dates[-1].date()}")
    windows, chosen = [], []
    for k, start in enumerate(starts):
        before = dates[dates < start]
        oos = dates[(dates >= start) & ((dates < starts[k + 1]) if k + 1 < len(starts) else True)]
        if before.empty or oos.empty:
            raise ValueError(f"Window {k + 1} starting {start.date()} has no in-sample or no out-of-sample bars")
        is_end = before[-1]
        is_start = before[0] if anchored else before[before >= start - pd.DateOffset(months=round(12 * is_years))][0]
        # A week of grace covers weekends and holidays at the in-sample start.
        if is_start > start - pd.DateOffset(months=round(12 * min_is_years)) + pd.Timedelta(days=7):
            raise ValueError(f"Window {k + 1}: in-sample {is_start.date()} to {is_end.date()} is shorter than "
                             f"min_is_years={min_is_years}")
        inside = returns[(returns.index >= is_start) & (returns.index <= is_end)]
        best, scores = _best_until(inside, is_end, half_life_years)
        others = np.delete(np.where(np.isnan(scores), -np.inf, scores), best)
        oos_sharpes = np.array([_sharpe(returns.loc[oos[0]:oos[-1], c]) for c in labels])
        valid = oos_sharpes[~np.isnan(oos_sharpes)]
        mine = oos_sharpes[best]
        percentile = (100.0 * (np.sum(valid < mine) + 0.5 * np.sum(valid == mine)) / valid.size
                      if valid.size and not np.isnan(mine) else np.nan)
        chosen.append(combos[best])
        windows.append({"is_start": is_start, "is_end": is_end, "oos_start": oos[0], "oos_end": oos[-1],
                        **combos[best], "is_score": scores[best], "is_sharpe": _sharpe(inside[labels[best]]),
                        "gap_to_runner_up": scores[best] - others.max() if others.size else np.nan,
                        "oos_percentile": percentile})

    options = {**(engine_options or {}), "analysis_start": first.date().isoformat()}
    stitched_text = switched_source(script, [(w["oos_start"].date(), c) for w, c in zip(windows, chosen)],
                                    source_text=text)
    stitched = run_rts(path, source_text=stitched_text, data=data, engine_options=options, _loaded_data=frame,
                       holdout_start=hidden_from, trial_log=False, _book=book)
    baseline = run_rts(path, source_text=text, data=data, engine_options=options, _loaded_data=frame,
                       holdout_start=hidden_from, trial_log=False, _book=book)
    stitched = replace(stitched, notes=(*filter(None, (counted.get("count_note"),)), *stitched.notes))
    runs = {"stitched": _daily_returns(stitched), "baseline": _daily_returns(baseline)}
    for w in windows:
        part = runs["stitched"].loc[w["oos_start"]:w["oos_end"]]
        w["oos_return"] = float((1.0 + part).prod() - 1.0)
        w["oos_sharpe"] = _sharpe(part)
    periods = {"full OOS": first, "2018+": max(first, pd.Timestamp("2018-01-01")),
               "2025+": max(first, pd.Timestamp("2025-01-01"))}
    stats = pd.DataFrame({name: {(period, metric): value for period, since in periods.items()
                                 for metric, value in _period_metrics(r[r.index >= since], half_life_years).items()}
                          for name, r in runs.items()}).T
    stats.columns = pd.MultiIndex.from_tuples(stats.columns)
    table = pd.DataFrame(windows)
    stability = pd.DataFrame({name: {"values": list(table[name]),
                                     "switches": int((table[name] != table[name].shift()).iloc[1:].sum()),
                                     "modal_share": Counter(table[name]).most_common(1)[0][1] / len(table)}
                              for name in names}).T
    return ScriptWalkForward(windows=table, stitched=stitched, baseline=baseline, stitched_text=stitched_text,
                             stats=stats, stability=stability, mean_oos_percentile=float(table["oos_percentile"].mean()),
                             candidate_returns=returns)
