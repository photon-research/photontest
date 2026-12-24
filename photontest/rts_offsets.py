"""RTS offset sets: a script's ``Offsets:`` section (a PhotonTest addition) and ``--offset mNN``.

The script's Import must be fine bars (``BarSize: 5m`` or ``10m``); they are loaded here once (each child run still
reads the script's data file again as an ordinary run, but trades the folded bars). Each offset folds them to the
script's ``Settings BarSize`` (``Daily`` or ``Hourly``) on its own close grid (``offset_bars.fold_bars``) and runs as
an ordinary ``run_rts`` child on the folded bars, with its own Parameters values and account ``AccountSize * Weight``.
The children are combined on the real clock exactly as ``offset_set.run_offset_set`` combines them. The Compare run
(the script as written, account ``AccountSize``) is reported beside the portfolio, never in it.

``--offset mNN`` runs one offset alone: the child the set would run for that offset (its values and account share),
so an offset inside a set equals the same offset run alone. An offset the section does not name runs the script as
written with the whole account.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from photontest.offset_bars import fold_bars, validate_bar_offset
from photontest.offset_set import OffsetSpec, _refuse_local_overrides, combine_children
from photontest.rts_import import _ci_get, offset_name, parse_offset_minutes

_BARS = {"1d", "1h"}
_FINE = {"5m", "10m"}
_PRICES = ["O", "H", "L", "C", "V"]
_EXTERN_CLOCK = re.compile(r"\bExtern\s*\(\s*~", re.I)
_DATA_VALUE_FILE = re.compile(r"^\s*DataValueFile\s*:", re.I | re.M)


def run_rts_offsets(source: Path, authored, index, *, mode: str, offset: str | int | None,
                    file_bindings: Mapping[str, str | Path] | None, output_dir: str | Path | None,
                    source_text: str | None, data: Any, engine_options: Mapping[str, Any] | None,
                    include_refused_entries: bool, include_pnl_attribution: bool, holdout_flags: bool):
    """Run the script's offset set, or the one offset ``offset`` alone; called by ``run_rts``."""
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.realtest_execution import (
        RTSRunResult, _import_rts_located, _raise_rts_refusal, _rts_data_spec, _rts_data_used,
        _rts_default_data_used, _rts_input_bindings, run_rts,
    )
    from photontest.rts_check import refusal_at, refusal_from_exception, script_default_data
    from photontest.rts_variants import script_holdout

    def refuse(message: str, path: str = "_portfolio.offsets", code: str = "offsets.refused"):
        return refusal_at(index, path, message, code)

    section = authored.offsets
    if mode != "test":
        raise refuse(f"Offsets and --offset run in Test mode only, not {mode.title()}")
    if holdout_flags:
        raise refuse("Offset sets do not take the trial log or holdout options yet (v1)")
    target = None
    if offset is not None:
        target = parse_offset_minutes(offset) if isinstance(offset, str) else offset
        try:
            target = validate_bar_offset(target)
        except ValueError:
            raise refuse(f"--offset {offset}: expected mNN, NN the minutes before the round close (m20)") from None
    for path, message in _unsupported(authored):
        raise refuse(message, path)

    try:
        default_data = script_default_data(authored, data)
    except ValueError as exc:
        raise refusal_from_exception(index, exc, file=str(source), code="data.default") from exc
    if script_holdout(source, index, authored, default_data):
        raise refuse("Days of this script are set aside, and offset sets cannot leave them out yet (v1)")
    config, notes = _import_rts_located(source, index, file_bindings=_rts_input_bindings(authored, file_bindings),
                                        mode=mode, _script=authored, default_data=default_data)
    _raise_rts_refusal(index, notes, config, default_data, mode=mode, engine_options=engine_options)
    options = config.get("engine_options") or {}
    bar = options.get("timeframe")
    if bar not in _BARS:
        raise refuse(f"Offsets need Settings BarSize: Daily or Hourly (the test clock is {bar or 'not set'})",
                     "_portfolio.settings.BarSize")
    if options.get("tf_data") or (engine_options or {}).get("tf_data"):
        # The caller's override is merged into the run's options and materialised before the engine
        # (realtest_execution._merged_engine_options), so it has to be refused here as the script's own is.
        raise refuse("Offset runs do not take a second clock yet (v1): no secondary data (a Parent: child or another "
                     "BarSize source) beside the fine Import")
    fine_size = options.get("flexdata_timeframe")
    if fine_size not in _FINE:
        raise refuse("Offsets build their bars from fine bars: the Import must say BarSize: 5m or 10m "
                     f"(it is {fine_size or bar})", "_portfolio.import.BarSize")

    capital = float(config.get("initial_capital", 100000.0))
    members = list(section.members) if section is not None else []
    if target is not None:
        member = next((m for m in members if m.offset == target), None)
        weight = (1.0 if member is None else member.weight if member.weight is not None else 1.0 / len(members))
        specs = [OffsetSpec(target, weight, {} if member is None else dict(member.params))]
    else:
        specs = [OffsetSpec(m.offset, m.weight if m.weight is not None else 1.0 / len(members), dict(m.params))
                 for m in members]
    compare = None if target is not None else section.compare
    for spec in specs + ([OffsetSpec(compare)] if compare is not None else []):
        try:
            validate_bar_offset(spec.offset, bar)
        except ValueError as exc:
            raise refuse(f"{offset_name(spec.offset)}: {exc}") from None
    try:
        # RTS Parameters are script-level; a strategy-local value would win over an offset's override
        _refuse_local_overrides(config.get("strategies") or [], specs)
    except ValueError as exc:
        raise refuse(str(exc)) from exc

    spec = _rts_data_spec(config, engine_options)
    try:
        fine = load_data(spec)
    except ValueError as exc:
        raise refusal_at(index, "", str(exc), "data.load") from exc
    if fine.empty:
        raise refusal_at(index, "", "RTS operation has no data in the requested interval", "data.no_bars")
    data_used = _rts_data_used(config, fine, _rts_default_data_used(notes, default_data))
    # The label of the fine stamps: the engine_options override, then the Import's BarTimes (imported config), then
    # what the loader recorded on the frame (stored Parquet metadata never beats an explicit BarTimes).
    label = (engine_options or {}).get("bar_label") or options.get("bar_label") or fine.attrs.get("bar_label")
    label = "start" if str(label or "end").casefold() in {"start", "open"} else "end"
    try:
        fine, naive = _fine_frame(fine)
    except ValueError as exc:
        raise refuse(str(exc)) from exc
    base = Path(output_dir) if output_dir is not None else source.parent

    def child(spec: OffsetSpec, account: float, folder: str | None):
        try:
            frame = _fold(fine, spec.offset, bar, label, naive, int(fine_size.removesuffix("m")))
        except ValueError as exc:
            raise refuse(f"{offset_name(spec.offset)}: {exc}") from exc
        child_dir = output_dir if folder is None else base / "offsets" / folder
        result = run_rts(source, mode="test", file_bindings=file_bindings, output_dir=child_dir,
                         source_text=source_text, data=data,
                         # The fine Import's BarSize/BarTimes must not reach the child: its bars are the folded ones,
                         # stamped at their close. No core reads bar_offset_minutes (it reaches only the result's
                         # temporal contract), so the child runs with 0 and the offset is recorded on the result.
                         engine_options={**(engine_options or {}), "timeframe": bar, "flexdata_timeframe": bar,
                                         "bar_label": "end", "bar_offset_minutes": 0},
                         include_refused_entries=include_refused_entries,
                         include_pnl_attribution=include_pnl_attribution,
                         _loaded_data=frame, _account_size=account, _parameter_overrides=spec.params or None, trial_log=False)
        for row in result.results:
            row["bar_offset_minutes"] = spec.offset
            contract = row.get("temporal_contract")
            if isinstance(contract, dict) and spec.offset:
                contract["bar_offset_minutes"] = spec.offset
        return result

    if target is not None:
        return child(specs[0], capital * specs[0].weight, None)

    names = [offset_name(s.offset) for s in specs]
    children = [child(s, capital * s.weight, name) for s, name in zip(specs, names)]
    compare_name = None
    if compare is not None:
        compare_name = offset_name(compare) + ("_compare" if offset_name(compare) in names else "")
    compare_run = child(OffsetSpec(compare), capital, compare_name) if compare is not None else None

    combined = combine_children(specs, [s.weight for s in specs], [_account_rows(r) for r in children],
                                None if compare_run is None else _account_rows(compare_run), capital, bar=bar,
                                rebalance=section.rebalance, compare_offset=0 if compare is None else compare)
    if naive:
        combined["bar_dates"] = list(pd.DatetimeIndex(combined["bar_dates"]).tz_localize(None))
    runs = children + ([compare_run] if compare_run is not None else [])
    combined["core_path"] = next((r.core_path for r in runs if r.core_path != "rust"), "rust")
    combined["core_fallback"] = next((r.core_fallback for r in runs if r.core_fallback), None)
    entries = combined["offsets"] + ([combined["compare"]] if combined["compare"] else [])
    rows = [combined]
    for entry, run, name in zip(entries, runs, names + [compare_name]):
        entry.update(name=offset_name(entry["offset"]), folder=name, rts_results=run.results,
                     artifacts={key: str(value) for key, value in run.artifact_paths.items()})
        role = "compare" if entry is combined["compare"] else "offset"
        rows.append({**entry["result"], "strategy_name": name, "name": name, "report_role": role})
    notes_out = tuple(dict.fromkeys(note for run in runs for note in run.notes))
    return RTSRunResult(mode="test", results=rows, tables={}, artifact_paths={}, data_used=data_used,
                        core_path=combined["core_path"], core_fallback=combined["core_fallback"], notes=notes_out)


def _account_rows(run) -> Any:
    """What ``combine_children`` reads of a child: its result list when it has a PORTFOLIO row, else its one row."""
    rows = run.results
    if any(row.get("strategy_name") == "PORTFOLIO" for row in rows):
        return rows
    if len(rows) != 1:
        raise ValueError("an offset child returned several rows and no PORTFOLIO row")
    return rows[0]


def _unsupported(authored) -> list[tuple[str, str]]:
    """Script features an offset run refuses in v1: they assume the round clock or read files by date, or (Learn)
    would fit and report once per offset."""
    model = authored.source_model
    out = []
    exports = [key for key in model.execution_settings.raw_fields
               if key.casefold().startswith("save") and key.casefold().endswith("as")]
    if exports:
        out.append((f"_portfolio.settings.{exports[0]}",
                    f"Offset runs do not take Save*As exports yet (v1): remove {', '.join(exports)}; "
                    "-test --output DIR writes each offset's summary, trades and equity files"))
    if model.data_value_files or _DATA_VALUE_FILE.search(authored.effective_source):
        out.append(("_portfolio.datavaluefile", "Offset runs do not take DataValueFile yet (v1)"))
    if _ci_get(model.execution_settings.raw_fields, "Calendar") is not None:
        out.append(("_portfolio.settings.Calendar", "Offset runs do not take a named Calendar yet (v1)"))
    if model.sessions:
        out.append(("_portfolio.sessions", "Offset runs do not take named Sessions yet (v1)"))
    scoped = [name for name, _ in authored.data_items if name.casefold() in {"barsize", "session"}]
    fields = [key for block in [*(s.fields for s in authored.strategies), *(t.fields for t in authored.templates)]
              for key in block if key.casefold() in {"barsize", "session"}]
    if scoped or fields or _EXTERN_CLOCK.search(authored.effective_source):
        out.append(("", "Offset runs do not take a second clock yet (v1): no BarSize or Session inside Data or a "
                        "strategy, and no Extern(~Daily, ...)"))
    if authored.learns:
        name = next(iter(authored.learns))
        out.append((f"_portfolio.data.{name}", f"Offset runs do not take Learn items yet: Learn '{name}' would be "
                                               "fitted and reported per offset; run the script without Offsets"))
    return out


def _fine_frame(data: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """The loaded fine bars as ``fold_bars`` takes them: O/H/L/C/V plus funding_rate, UTC stamps."""
    funding = [column for column in data.columns if str(column).casefold() in {"funding_rate", "funding"}]
    if len(funding) > 1:
        raise ValueError(f"Offset runs take one funding column; the data has {funding}")
    if funding and funding[0] != "funding_rate":
        data = data.rename(columns={funding[0]: "funding_rate"})
    columns = list(data.columns)
    extra = [column for column in columns if column not in _PRICES and column != "funding_rate"]
    if extra:
        raise ValueError(f"Offset runs fold O, H, L, C, V and funding_rate only; the data also has {extra} (v1)")
    if not isinstance(data.index, pd.MultiIndex):
        raise ValueError("Offset runs need (date, symbol) bars")
    dates = data.index.levels[0]
    naive = getattr(dates, "tz", None) is None
    if naive:  # local files carry no zone: their stamps are UTC
        data = data.copy(deep=False)
        data.index = data.index.set_levels(pd.DatetimeIndex(dates).tz_localize("UTC"), level=0)
    return data, naive


def _fold(fine: pd.DataFrame, offset: int, bar: str, label: str, naive: bool, fine_minutes: int) -> pd.DataFrame:
    frame = fold_bars(fine, offset, bar, label=label, fine_minutes=fine_minutes)
    attrs = {key: value for key, value in fine.attrs.items()
             if key not in {"timeframe", "bar_label", "flexdata_timeframe", "bar_offset_minutes"}}
    frame.attrs = {**attrs, **frame.attrs}
    if naive:
        frame.index = frame.index.set_levels(frame.index.levels[0].tz_localize(None), level=0)
    return frame


__all__ = ["run_rts_offsets"]
