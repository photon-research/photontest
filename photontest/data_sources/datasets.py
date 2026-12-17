"""Catalog datasets read by ``StoreValue(name, field)``: one binding, one read rule.

A dataset provider is any object with ``datasets()`` (catalog rows: ``name``, ``time_kind`` of
``interval`` / ``point`` / ``event``, ``cadence``, ``max_age``, ``fields``) and ``get_dataset(name,
symbols=None, start=None, end=None, fields=None)`` (a long frame with ``time_end``, ``available_at``,
``symbol`` and the fields, tz-naive UTC). The default provider is the installed ``flexdata`` package.

``bind_datasets`` adds one float column ``sv__<name>__<field>`` per request to a (date, symbol) frame
before the run builds its cache, so both cores read it like any data column. The read rule, per bar
with its UTC ``bar_start`` and ``bar_end`` from ``source_clock.source_bar_intervals``:

- ``interval`` and ``point``: the latest record with ``available_at <= bar_end`` and
  ``available_at > bar_end - max_age``, else NaN.
- ``event`` (signal use): the sum of the events with ``bar_start <= available_at < bar_end``, so a
  settlement exactly at a bar's end is read by the next bar and an event inside a gap between two
  bars is read by neither. 0 on a bar inside the symbol's coverage without an event, NaN outside it.
  The coverage is the provider's ``dataset_coverage(name, symbols)`` (``{symbol: (start, end,
  missing_days)}``; a bar is covered when it overlaps start..end and touches no missing day; a symbol
  absent from it has none); a provider without that method: the symbol's first to last returned event.
- Nothing after a symbol's last real bar (finite close).
- ``event`` (cash use, ``DatasetBinding.cash``: ``Settings Funding: StoreValue(name, field)``): its own column
  ``sv__<name>__<field>__cash``, the sum of the events with ``bar_start < time_end <= bar_end`` (the settlement-bar
  rule of docs/specs/FUNDING_TIMING_2026-11-14.md), NaN outside a symbol's first to last real trade bar (Funding charges
  nothing there); inside it the
  run refuses an uncovered bar, a NaN event and an event between two bars (``_bind_cash``).

``Prices: <name>`` (``DatasetBinding.prices``) swaps each real bar's ``O H L C`` for an ``interval`` dataset's
``open high low close`` before any ``StoreValue`` read; ``V`` and every other column stay. The dataset's cadence
must equal the bars' own size (no aggregation), and a bar takes the record with ``time_end == bar_end`` and
``time_end - cadence == bar_start`` (never as-of), so a bar the clock shortened finds none. A real bar without a
complete record becomes a missing price bar the way both cores already see a missing bar: ``O H L C`` all NaN on the
row (no fill, held at the last mark, the 5-session ``data_ended`` close); ``attrs["prices_missing"]`` counts them.
Deliberately unlike a row absent from the data, the market bar existed: its ``V``, funding rate and every other
column stay on the row, so volume formulas see it and a held position's funding is charged at the carried mark.
``available_at`` is not read (a bar's prices are its own, like trade OHLC).

The frame's bars must have the declared cadence: a Daily clock with more than one bar per symbol on
a day, or intraday bars whose usual spacing is not the timeframe, are refused.

The column is known only at the bar's close, like ``C`` (``engine.compiler.reads_unopened_bar``).

``Settings MinOrder: specs`` binds the ``specs`` fields ``MIN_ORDER_FIELDS`` as ordinary ``StoreValue`` reads (the
same binding, identity and live refusal); the engine option ``min_order`` then makes both cores refuse an entry or
add below the minimum bound at its decision row (``check_min_order`` validates the run's inputs).

A coarser clock (a Daily or Session strategy on hourly bars, ``Extern(~Daily, ...)``, a Data item on another bar
size, ``Daily/Weekly/TF(expr, lag >= 1)``) reads each period from the columns bound on the data's own bars, by
``period_values``: an ``interval`` or ``point`` column is the value at the symbol's last real bar of the period (NaN
included, never an earlier non-NaN value), an ``event`` column the sum over the symbol's real bars of the period
(NaN when any of them is NaN, coverage unknown). ``event_columns`` finds them from the binding's catalog rows.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

COLUMN_PREFIX = "sv__"
TIME_KINDS = ("interval", "point", "event")
_ROW_KEYS = ("name", "time_kind", "cadence", "max_age", "publish_delay", "fields")
PRICE_FIELDS = ("open", "high", "low", "close")  # a Prices: dataset's fields, swapped into O H L C
PRICES_TIMEFRAME_SOURCES = ("Prices: a supplied timeframe source (a CSV Parent recipe or tf_data) would trade on its "
                            "own prices, not the dataset's; this release refuses Prices: with one")
FUNDING_TIMEFRAME_SOURCES = ("Settings Funding: StoreValue charges the settlements bound on the data's own bars; a "
                             "supplied timeframe source (a CSV Parent recipe or tf_data) brings bars, and symbols, "
                             "that binding never sees, so their settlements would not be charged; this release refuses "
                             "Funding: StoreValue with one")
# The offset-daily loaders (offset_bars.aggregate_offset_daily, data.load_binance_vision_offset_daily[_many]) stamp
# each shifted day at its close and record this attr. With a negative offset the close falls on the session's own
# date, which source_bar_intervals reads as the session; with offset 0 the close is the next midnight, read as the
# next day's session (a day of look-ahead): refused.
_CLOSE_STAMPED_ATTR = "bar_offset_minutes"
CLOSE_STAMPED_DAILY = ("StoreValue: these Daily bars come from the offset-daily loader with offset 0, which stamps each "
                       "UTC day at its close (the next day's 00:00); the binder reads a Daily label as the session "
                       "date, so it would read the next day's data on each bar. Bind UTC daily bars labelled with "
                       "their session date (load_flexdata, a daily CSV), or a negative bar_offset_minutes")
DAILY_LABEL_AMBIGUOUS = ("Daily bars labelled at their end or stamped at a time of day are ambiguous for dataset "
                         "reads (StoreValue, Prices:, Funding:): the binder reads a Daily label as the session date, "
                         "so a bar stamped at its close would read data after that close. Label Daily bars by their "
                         "session date at 00:00 (and leave BarTimes out), or keep the offset-daily loader's "
                         "bar_offset_minutes")
# A provider set by the caller (tests use an in-memory one); None reads the installed flexdata.
_PROVIDER: Any = None
# ``Settings MinOrder: specs``: the specs fields the minimum-order rule reads (market orders read market_min_qty when
# present, other orders min_qty; both min_notional). Lot steps are not read: this release checks the minimum only.
MIN_ORDER_DATASET = "specs"
MIN_ORDER_FIELDS = ("min_qty", "market_min_qty", "min_notional")


def column_name(name: str, field: str) -> str:
    """The frame column a ``StoreValue(name, field)`` read becomes."""
    return f"{COLUMN_PREFIX}{str(name).casefold()}__{str(field).casefold()}"


MIN_ORDER_COLUMNS = tuple(column_name(MIN_ORDER_DATASET, field) for field in MIN_ORDER_FIELDS)
MIN_ORDER_FORM = "Settings MinOrder: specs"


def check_min_order(strategies: Any, data: Any, options: Mapping[str, Any] | None) -> None:
    """The engine option ``min_order`` (``Settings MinOrder: specs``), checked once per run before either core runs:
    ``"specs"`` is its only value, the data must carry the bound ``specs`` columns ``MIN_ORDER_COLUMNS``, and
    target (DynamicSizing) strategies and same-bar open entries are refused (their rebalance trades do not run the rule
    yet; an open fill comes before its decision bar's close-only specs). A symbol without a
    spec on one of its bars (neither min_qty nor min_notional: no snapshot yet, not in specs) is not checked there:
    one warning per run names those symbols."""
    import warnings

    value = dict(options or {}).get("min_order")
    if value is None or value is False:
        return
    if str(value).strip().casefold() != MIN_ORDER_DATASET:
        raise ValueError(f"min_order: the only form is {MIN_ORDER_FORM} (engine option min_order='specs'); "
                         f"got {value!r}")
    from photontest.engine.run import coerce_strategies

    items, _ = coerce_strategies(strategies)  # the engine's own strategies (a dict becomes an AdvancedStrategy)
    target = [str(getattr(item, "name", "")) for item in items
              if str(getattr(item, "position_mode", "orders") or "orders").strip().lower() == "target"]
    if target:
        raise ValueError(f"{MIN_ORDER_FORM} does not apply to target (DynamicSizing) strategies in this release: "
                         + ", ".join(target))
    from photontest.engine.options import realtest_bundle_active

    opts = dict(options or {})
    # use_prev_bar_for_entries=False without an entry time fills at the open of the decision row, before that row's
    # close-only specs snapshot is known: the rule would read a minimum published after the order.
    # (read as the engine normalizes it: options.py bool(use_prev_bar_for_entries), so 0 is False)
    if (not bool(opts.get("use_prev_bar_for_entries", True)) and opts.get("entry_time") is None
            and not realtest_bundle_active(opts)):
        same_bar = [str(getattr(item, "name", "")) for item in items if getattr(item, "entry_time", None) is None]
        if same_bar:
            raise ValueError(f"{MIN_ORDER_FORM} does not apply to same-bar open entries (use_prev_bar_for_entries="
                             "False without an entry time): the order fills before its decision bar's specs are "
                             "known; set an entry time or keep use_prev_bar_for_entries=True: " + ", ".join(same_bar))
    if isinstance(data, pd.DataFrame):
        columns = {column: data[column] for column in MIN_ORDER_COLUMNS if column in data.columns}
        close = pd.to_numeric(data["C"], errors="coerce").to_numpy(dtype=np.float64) if "C" in data else None
        symbols = np.asarray(data.index.get_level_values(-1).astype(str))
        values = {column: pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
                  for column, series in columns.items()}
    else:  # a SharedDataCache: (date, symbol) matrices
        extra = dict(getattr(data, "extra_matrices", None) or {})
        values = {column: np.asarray(extra[column], dtype=np.float64).ravel() for column in MIN_ORDER_COLUMNS
                  if column in extra}
        close = np.asarray(getattr(data, "C"), dtype=np.float64).ravel() if getattr(data, "C", None) is not None else None
        names = [str(symbol) for symbol in getattr(data, "symbols", ())]
        symbols = np.tile(np.asarray(names, dtype=object), len(close) // max(len(names), 1)) if close is not None else None
    missing = [column for column in MIN_ORDER_COLUMNS if column not in values]
    if missing:
        raise ValueError(f"{MIN_ORDER_FORM}: the data has no {', '.join(missing)} column; load it through the RTS "
                         "import or load_flexdata(datasets=[('specs', 'min_qty'), ('specs', 'market_min_qty'), "
                         "('specs', 'min_notional')])")
    if close is None or not len(close):
        return
    real = np.isfinite(close)
    # No spec on the bar: neither a minimum quantity nor a minimum notional (market_min_qty alone is optional).
    unknown = real & ~(np.isfinite(values[MIN_ORDER_COLUMNS[0]]) | np.isfinite(values[MIN_ORDER_COLUMNS[2]]))
    if unknown.any():
        named = sorted(set(map(str, symbols[unknown])))
        warnings.warn(f"{MIN_ORDER_FORM}: no exchange minimum (no min_qty and no min_notional) on some bars of "
                      f"{len(named)} symbol(s), so their orders there are not checked: "
                      + ", ".join(named[:20]) + (f", ... ({len(named) - 20} more)" if len(named) > 20 else ""),
                      UserWarning, stacklevel=3)


def cash_column_name(name: str, field: str) -> str:
    """The frame column a ``StoreValue(name, field)`` in ``Settings Funding`` becomes: the cash cutoff."""
    return f"{column_name(name, field)}__cash"


@dataclass(frozen=True)
class DatasetBinding:
    """The resolved dataset reads of one script: part of the run's data identity and the sweep cache key."""

    requests: tuple[tuple[str, str], ...] = ()  # (name, field) in catalog spelling, sorted
    prices: str | None = None  # ``Prices: <name>``: the dataset whose open/high/low/close replace the bars' O H L C
    catalog: str = ""  # hash of the catalog rows the requests read
    cash: tuple[tuple[str, str], ...] = ()  # ``Funding: StoreValue(name, field)``: event sums at the cash cutoff

    @property
    def signal_columns(self) -> tuple[str, ...]:
        return tuple(column_name(name, field) for name, field in self.requests)

    @property
    def cash_columns(self) -> tuple[str, ...]:
        return tuple(cash_column_name(name, field) for name, field in self.cash)

    @property
    def columns(self) -> tuple[str, ...]:
        """Every column the binding adds: the ``StoreValue`` reads, then the ``Funding:`` cash columns."""
        return self.signal_columns + self.cash_columns

    @property
    def empty(self) -> bool:
        return not self.requests and not self.cash and self.prices is None

    def to_dict(self) -> dict[str, Any]:
        out = {"requests": [list(item) for item in self.requests], "prices": self.prices, "catalog": self.catalog}
        if self.cash:  # only when used: a binding without Funding reads keeps its earlier identity
            out["cash"] = [list(item) for item in self.cash]
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "DatasetBinding":
        raw = raw or {}
        return cls(tuple((str(name), str(field)) for name, field in raw.get("requests") or ()),
                   raw.get("prices"), str(raw.get("catalog") or ""),
                   tuple((str(name), str(field)) for name, field in raw.get("cash") or ()))


def default_provider() -> Any:
    if _PROVIDER is not None:
        return _PROVIDER
    try:
        import photondata
    except ImportError as exc:
        raise ValueError("StoreValue reads FlexData's dataset catalog, but flexdata is not installed") from exc
    # FlexData's client holds the catalog (``flexdata.datasets`` is its module, so the methods live on the client).
    provider = photondata._db() if callable(getattr(photondata, "_db", None)) else photondata
    missing = [name for name in ("datasets", "get_dataset") if not callable(getattr(provider, name, None))]
    if missing:
        raise ValueError("StoreValue reads FlexData's dataset catalog, but the installed flexdata has no "
                         + " and no ".join(f"{name}()" for name in missing) + "; update flexdata")
    return provider


def _catalog(provider: Any) -> dict[str, dict[str, Any]]:
    rows = {}
    for raw in provider.datasets():
        row = {key: raw.get(key) for key in _ROW_KEYS}
        # FlexData lists a field as (field, raw CSV column); a plain name works too. Its read-time fields
        # (``derived``: (field, kind, args), for example funding's mark and rate_x_mark) are fields too.
        row["fields"] = [str(field[0] if isinstance(field, (tuple, list)) else field)
                         for field in (*(row.get("fields") or ()), *(raw.get("derived") or ()))]
        rows[str(row["name"]).casefold()] = row
    return rows


def _duration(value: Any, what: str) -> pd.Timedelta:
    try:
        duration = pd.Timedelta(str(value))
    except (TypeError, ValueError):
        duration = pd.Timedelta(pd.tseries.frequencies.to_offset(str(value)).nanos)
    if duration <= pd.Timedelta(0):
        raise ValueError(f"{what} must be positive, got {value!r}")
    return duration


def _prices_row(rows: Mapping[str, dict[str, Any]], name: str) -> dict[str, Any]:
    """The catalog row of a ``Prices:`` dataset: an ``interval`` dataset with open, high, low and close."""
    row = rows.get(str(name).casefold())
    if row is None:
        known = ", ".join(sorted(row["name"] for row in rows.values())) or "no datasets"
        raise ValueError(f"Prices: unknown dataset '{name}'; the catalog has {known}")
    fields = {item.casefold() for item in row["fields"]}
    missing = [field for field in PRICE_FIELDS if field not in fields]
    if row["time_kind"] != "interval" or missing:
        raise ValueError(f"Prices: dataset {row['name']} must be an interval dataset with open, high, low and close; "
                         f"it is {row['time_kind']!r}" + (f" without {', '.join(missing)}" if missing else ""))
    _duration(row["cadence"], f"dataset {row['name']} cadence")
    return row


def bar_size(timeframe: Any) -> pd.Timedelta | None:
    """The length of one bar of a timeframe code (intraday and 1d); None for longer clocks."""
    from photontest.engine.strategy_clock import _INTRADAY_TIMEFRAME_MINUTES, _normalize_timeframe_code

    code = _normalize_timeframe_code(timeframe, field_name="timeframe")
    if code == "1d":
        return pd.Timedelta(days=1)
    minutes = _INTRADAY_TIMEFRAME_MINUTES.get(code)
    return None if minutes is None else pd.Timedelta(minutes=minutes)


def prices_cadence_problem(row: Mapping[str, Any], timeframe: Any) -> str | None:
    """Why a ``Prices:`` dataset cannot be read on bars of ``timeframe``: its cadence must equal the bar size."""
    from photontest.engine.strategy_clock import _normalize_timeframe_code

    cadence = _duration(row["cadence"], f"dataset {row['name']} cadence")
    if bar_size(timeframe) == cadence:
        return None
    return (f"Prices: dataset {row['name']} has {row['cadence']} bars but the execution bars are "
            f"{_normalize_timeframe_code(timeframe, field_name='timeframe')}; the dataset's cadence must equal the "
            "bar size (no aggregation in this release)")


def resolve_binding(requests: Iterable[tuple[str, str]], provider: Any = None, *,
                    prices: str | None = None, cash: Iterable[tuple[str, str]] = ()) -> DatasetBinding:
    """Check each (name, field), the ``Prices:`` dataset and the ``Funding:`` reads ``cash`` against the provider's
    catalog; unknown names and fields list the valid ones. A ``Funding:`` read must be an ``event`` dataset."""
    requests, cash = list(requests), list(cash)
    if not requests and not cash and prices is None:
        return DatasetBinding()
    rows = _catalog(provider if provider is not None else default_provider())
    prices = None if prices is None else str(_prices_row(rows, prices)["name"])

    def resolve(name, field):
        row = rows.get(str(name).casefold())
        if row is None:
            known = ", ".join(sorted(row["name"] for row in rows.values())) or "no datasets"
            raise ValueError(f"StoreValue: unknown dataset '{name}'; the catalog has {known}")
        fields = {item.casefold(): item for item in row["fields"]}
        if str(field).casefold() not in fields:
            raise ValueError(f"StoreValue: dataset {row['name']} has no field '{field}'; its fields are "
                             + ", ".join(row["fields"]))
        if row["time_kind"] not in TIME_KINDS:
            raise ValueError(f"StoreValue: dataset {row['name']} has time_kind {row['time_kind']!r}; "
                             f"expected one of {', '.join(TIME_KINDS)}")
        if row["time_kind"] != "event":
            _duration(row["max_age"] or row["cadence"], f"dataset {row['name']} max_age")
        return row, (str(row["name"]), fields[str(field).casefold()])

    resolved = {resolve(name, field)[1] for name, field in requests}
    charged = set()
    for name, field in cash:
        row, item = resolve(name, field)
        if row["time_kind"] != "event":
            raise ValueError(f"Settings Funding: StoreValue({row['name']}, {item[1]}) reads {row['name']}, whose "
                             f"time_kind is {row['time_kind']}; Funding charges settlements, so it reads only an event "
                             "dataset (for example StoreValue(funding, rate_x_mark))")
        charged.add(item)
    names = ({name.casefold() for name, _ in resolved | charged} | ({prices.casefold()} if prices else set()))
    return DatasetBinding(tuple(sorted(resolved)), prices, _catalog_digest(rows, names), tuple(sorted(charged)))


def _catalog_digest(rows: Mapping[str, Any], names: Iterable[str]) -> str:
    """The binding's ``catalog``: a hash of the catalog rows it reads."""
    return hashlib.sha256(json.dumps([rows[name] for name in sorted(names)], sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]


def test_clock_problem(source: Any, test: Any) -> str:
    """Why ``StoreValue`` cannot run when the data's bars (``source``) are not the test clock (``test``)."""
    return (f"StoreValue: the data's bars are {source} and the test clock is {test}; StoreValue binds on the data's "
            f"own bars and the engine does not build a {test} test clock from them, so both must be the same; read it "
            "on a coarser clock with a strategy BarSize, a Data BarSize or Extern(~clock, ...)")


def frame_clock(frame: pd.DataFrame, options: Mapping[str, Any] | None = None, *,
                default_label: str = "end") -> dict[str, Any]:
    """The clock of a loaded frame's bars, read as the run reads it: options first, then the frame's attrs.

    ``default_label`` is the label of bars that declare none: RealTest's BarTimes default End, or the
    provider's known convention (FlexData's Binance bars are stamped with their open time).
    """
    from photontest.engine.source_clock import resolve_source_timezone
    from photontest.timeframe import resolve_timeframe_options

    options = dict(options or {})
    attrs = dict(getattr(frame, "attrs", {}) or {})
    return {
        "timeframe": attrs.get("timeframe") or options.get("flexdata_timeframe") or options.get("timeframe") or "1d",
        "bar_label": options.get("bar_label") or attrs.get("bar_label") or default_label,
        "timezone": resolve_source_timezone(frame, options)[0],
        "calendar": options.get("calendar") or attrs.get("calendar"),
        # The engine's rule: an explicit option, else the frame's (None never erases the frame's offset).
        "bar_offset_minutes": resolve_timeframe_options(
            {key: value for key, value in options.items() if key == "bar_offset_minutes" and value is not None},
            frame)["bar_offset_minutes"],
    }


def bind_frame(frame: pd.DataFrame, binding: DatasetBinding, options: Mapping[str, Any] | None = None, *,
               flexdata_crypto: bool = False, provider: Any = None) -> pd.DataFrame:
    """The one binding point of a loaded frame: ``frame`` unchanged when it already carries this binding.

    ``options`` are the run's engine options (the test clock and any declared bar clock). A frame from
    FlexData's crypto market (``flexdata_crypto``) has start-labelled bars unless its clock says otherwise.
    """
    from photontest.engine.strategy_clock import _normalize_timeframe_code

    if binding.empty:
        return frame
    options = dict(options or {})
    if binding.prices is not None and options.get("tf_data"):
        raise ValueError(PRICES_TIMEFRAME_SOURCES)
    if binding.cash and options.get("tf_data"):
        raise ValueError(FUNDING_TIMEFRAME_SOURCES)
    clock = frame_clock(frame, options, default_label="start" if flexdata_crypto else "end")
    source = _normalize_timeframe_code(clock["timeframe"], field_name="timeframe")
    test = _normalize_timeframe_code(options.get("timeframe") or source, field_name="timeframe")
    if source != test:  # also for a frame bound earlier (the loader), before it is kept
        if binding.prices is not None:
            raise ValueError(f"Prices: the data's bars are {source} and the test clock is {test}; Prices: swaps the "
                             "prices of the bars the test trades on, so both must be the same (no aggregation)")
        raise ValueError(test_clock_problem(source, test))
    present = [column for column in binding.columns if column in frame.columns]
    if frame.attrs.get("datasets") == binding.to_dict() and len(present) == len(binding.columns):
        if frame.attrs.get("dataset_clock") not in (None, _clock_record(clock)):
            raise ValueError(f"the data was bound to its datasets on the clock {frame.attrs['dataset_clock']} but "
                             f"this run reads its bars on {_clock_record(clock)}; load the data again for this run")
        return frame
    if present:
        raise ValueError(f"StoreValue: the data already has column {present[0]} from another dataset binding")
    if (frame.attrs.get("datasets") or {}).get("prices"):
        raise ValueError(f"Prices: the data already has the prices of dataset {frame.attrs['datasets']['prices']} "
                         "from another dataset binding")
    out = bind_datasets(frame, binding, clock, provider)
    if not options.get("bar_label") and not frame.attrs.get("bar_label"):
        # The label the binder inferred (FlexData's crypto bars are start-labelled): the engine reads the same.
        out.attrs["bar_label"] = clock["bar_label"]
    return out


def _clock_record(clock: Mapping[str, Any]) -> dict[str, Any]:
    """The bound frame's source clock, as recorded in ``attrs["dataset_clock"]`` (a reuse must read the same)."""
    from photontest.engine.strategy_clock import _normalize_timeframe_code

    return {"timeframe": _normalize_timeframe_code(clock["timeframe"], field_name="timeframe"),
            "bar_label": str(clock.get("bar_label") or "").casefold(),
            "bar_offset_minutes": clock.get("bar_offset_minutes"),
            "timezone": None if clock.get("timezone") is None else str(clock["timezone"]),
            "calendar": clock.get("calendar")}


def _check_cadence(dates: pd.DatetimeIndex, symbols: np.ndarray, timeframe: Any, calendar: Any = None) -> None:
    """Refuse bars that are not on the declared clock (the binder would give them the wrong cutoffs)."""
    from photontest.engine.strategy_clock import _INTRADAY_TIMEFRAME_MINUTES, _normalize_timeframe_code

    code = _normalize_timeframe_code(timeframe, field_name="timeframe")
    naive = dates.tz_localize(None) if dates.tz is not None else dates
    if code == "1d":
        # detect_intraday's rule (two bars on one calendar date), per symbol.
        days = pd.MultiIndex.from_arrays([naive.normalize(), symbols])
        if days.has_duplicates:
            day, symbol = days[days.duplicated()][0]
            raise ValueError(f"StoreValue: {symbol} has more than one bar on {day.date()} but the bars are declared "
                             "Daily; declare the bars' real timeframe")
        return
    ns = naive.as_unit("ns").asi8
    order = np.lexsort((ns, symbols))
    same = symbols[order][1:] == symbols[order][:-1]
    spacing = np.diff(ns[order])[same & (np.diff(ns[order]) > 0)]
    if code not in _INTRADAY_TIMEFRAME_MINUTES or calendar:
        return  # other clocks are refused by source_bar_intervals; a calendar's grid checks its own bars
    step = pd.Timedelta(minutes=_INTRADAY_TIMEFRAME_MINUTES[code]).value
    if len(spacing) and int(np.median(spacing)) != step:
        raise ValueError(f"StoreValue: the bars are declared {code} but are usually "
                         f"{pd.Timedelta(int(np.median(spacing)))} apart; declare the bars' real timeframe")


def _covered(bar_start: np.ndarray, bar_end: np.ndarray, start: Any, end: Any, missing_days: Any) -> np.ndarray:
    """Bars overlapping ``start``..``end`` (UTC) that touch no missing day."""
    covered = (bar_end > _utc_ns([start])[0]) & (bar_start <= _utc_ns([end])[0])
    missing = np.unique(_utc_ns(pd.to_datetime(list(missing_days or ()))) // _DAY_NS) if missing_days else None
    if missing is not None and len(missing):
        first_day, last_day = bar_start // _DAY_NS, (bar_end - 1) // _DAY_NS
        covered &= np.searchsorted(missing, last_day, side="right") == np.searchsorted(missing, first_day)
    return covered


_DAY_NS = pd.Timedelta(days=1).value


def _utc_ns(values: Any) -> np.ndarray:
    index = pd.DatetimeIndex(pd.to_datetime(values))
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index.as_unit("ns").asi8


def bind_datasets(frame: pd.DataFrame, binding: DatasetBinding, clock: Mapping[str, Any],
                  provider: Any = None) -> pd.DataFrame:
    """``frame`` with one float column per request of ``binding`` (see the module docstring for the rule)."""
    from photontest.engine.source_clock import source_bar_intervals

    if binding.empty:
        return frame
    if not len(frame):
        out = frame.assign(**{column: np.float64("nan") for column in binding.columns})
        out.attrs.update(datasets=binding.to_dict(), dataset_columns=list(binding.columns))
        if binding.prices is not None:
            out.attrs["prices_missing"] = {"dataset": binding.prices, "total": 0, "by_symbol": {}}
        return out
    provider = provider if provider is not None else default_provider()
    rows = _catalog(provider)
    dates = pd.DatetimeIndex(frame.index.get_level_values(0))
    symbols = frame.index.get_level_values(1).astype(str)
    _check_cadence(dates, np.asarray(symbols), clock["timeframe"], clock.get("calendar"))
    _check_daily_stamps(frame, dates, clock)
    labels = dates.unique().sort_values()
    starts, ends = source_bar_intervals(labels, **dict(clock))
    position = labels.get_indexer(dates)
    bar_start = starts.tz_localize(None).as_unit("ns").asi8[position]
    bar_end = ends.tz_localize(None).as_unit("ns").asi8[position]
    out = frame.copy(deep=False)
    # A trade bar is real for Funding: also when Prices: made it a missing price bar (the market bar existed).
    trade_close = pd.to_numeric(out["C"], errors="coerce").to_numpy(dtype=np.float64) if "C" in out else None
    if binding.prices is not None:  # prices first: the StoreValue reads below see the swapped bars
        _swap_prices(out, binding.prices, rows, provider, clock, np.asarray(symbols), bar_start, bar_end,
                     dates.as_unit("ns").asi8)
    out.attrs["datasets"] = binding.to_dict()
    out.attrs["dataset_columns"] = list(binding.columns)
    out.attrs["dataset_clock"] = _clock_record(clock)
    if binding.cash:
        _bind_cash(out, binding, rows, provider, np.asarray(symbols), trade_close, bar_start, bar_end)
    if not binding.requests:
        return out
    close = pd.to_numeric(out["C"], errors="coerce").to_numpy(dtype=np.float64) if "C" in out else None
    # One time-ordered row list per symbol; rows after the symbol's last real bar read nothing.
    groups = {}
    order = np.lexsort((bar_end, np.asarray(symbols)))
    sorted_symbols = np.asarray(symbols)[order]
    cuts = np.flatnonzero(sorted_symbols[1:] != sorted_symbols[:-1]) + 1
    for part in np.split(order, cuts):
        if not len(part):
            continue
        symbol = str(symbols[part[0]])
        if close is not None:
            real = np.flatnonzero(np.isfinite(close[part]))
            part = part[:real[-1] + 1] if len(real) else part[:0]
        if len(part):
            groups[symbol] = part
    first = pd.Timestamp(int(bar_start.min())) if len(bar_start) else None
    last = pd.Timestamp(int(bar_end.max())) if len(bar_end) else None
    by_name: dict[str, list[str]] = {}
    for name, field in binding.requests:
        by_name.setdefault(name, []).append(field)
    for name, fields in by_name.items():
        row = rows.get(name.casefold())
        if row is None:
            raise ValueError(f"StoreValue: dataset {name} is no longer in the provider's catalog")
        kind = row["time_kind"]
        max_age = None if kind == "event" else _duration(row["max_age"] or row["cadence"], f"dataset {name} max_age")
        # The provider filters on time_end; a record published publish_delay later can still be fresh.
        delay = max(pd.Timedelta(str(row.get("publish_delay") or "0s")), pd.Timedelta(0))
        margin = max(max_age or pd.Timedelta(0), pd.Timedelta(days=7)) + delay
        values = {field: np.full(len(frame), np.nan) for field in fields}
        records = provider.get_dataset(row["name"], symbols=sorted(groups), fields=list(fields),
                                       start=None if first is None else first - margin, end=last)
        coverage = None
        if kind == "event" and callable(getattr(provider, "dataset_coverage", None)):
            coverage = {str(symbol).casefold(): bounds for symbol, bounds in
                        (provider.dataset_coverage(row["name"], symbols=sorted(groups)) or {}).items()}
        missing = [column for column in ("time_end", "available_at", "symbol", *fields) if column not in records]
        if missing:
            raise ValueError(f"dataset {name}: the provider's rows have no {', '.join(missing)} column")
        records = records[pd.notna(records["available_at"])]
        available = _utc_ns(records["available_at"])
        record_symbols = records["symbol"].astype(str).to_numpy()
        numbers = {field: pd.to_numeric(records[field], errors="coerce").to_numpy(dtype=np.float64)
                   for field in fields}
        record_order = np.lexsort((available, record_symbols))  # stable: equal times keep the provider's order
        record_sorted = record_symbols[record_order]
        record_cuts = np.flatnonzero(record_sorted[1:] != record_sorted[:-1]) + 1
        parts = {record_symbols[part[0]].casefold(): part for part in np.split(record_order, record_cuts) if len(part)}
        for symbol, rows_at in groups.items():
            part = parts.get(symbol.casefold(), record_order[:0])
            if kind == "event" and close is not None:
                rows_at = rows_at[np.isfinite(close[rows_at])]  # a row without a real bar is a missing bar
            at, start, end = available[part], bar_start[rows_at], bar_end[rows_at]
            if kind == "event":
                if coverage is not None:
                    bounds = coverage.get(symbol.casefold())
                    covered = (_covered(start, end, *bounds) if bounds is not None
                               else np.zeros(len(end), dtype=bool))
                elif len(at):
                    covered = (end > at[0]) & (start <= at[-1])
                else:
                    continue
                target = np.searchsorted(end, at, side="right")
                lands = (target < len(end)) & (at >= start[np.minimum(target, len(end) - 1)])
                for field in fields:
                    total = np.bincount(target[lands], weights=numbers[field][part][lands], minlength=len(end))
                    values[field][rows_at] = np.where(covered, total[:len(end)], np.nan)
            elif len(at):
                latest = np.searchsorted(at, end, side="right") - 1
                fresh = (latest >= 0) & (at[np.maximum(latest, 0)] > end - max_age.value)
                for field in fields:
                    values[field][rows_at] = np.where(fresh, numbers[field][part][np.maximum(latest, 0)], np.nan)
        for field in fields:
            out[column_name(name, field)] = values[field]
    # The bound columns and their binding (set above): the run treats exactly these as known at the close.
    return out


def _check_daily_stamps(frame: pd.DataFrame, dates: pd.DatetimeIndex, clock: Mapping[str, Any]) -> None:
    """A Daily clock reads each label as its session date. Accepted: a known shifted day (a nonzero offset, from the
    options or the offset loader's attrs; offset 0 from that loader is close-stamped and refused), or every stamp at
    00:00. A stamp at a time of day (an offset export that lost its offset, a close stamp) is refused. A calendar
    reads each label's own session, so calendared bars are not checked here."""
    from photontest.engine.strategy_clock import _normalize_timeframe_code

    if _normalize_timeframe_code(clock["timeframe"], field_name="timeframe") != "1d" or clock.get("calendar"):
        return
    if _CLOSE_STAMPED_ATTR in frame.attrs and not int(frame.attrs[_CLOSE_STAMPED_ATTR] or 0):
        raise ValueError(CLOSE_STAMPED_DAILY)
    if int(clock.get("bar_offset_minutes") or 0):
        return
    wall = dates.tz_localize(None) if dates.tz is not None else dates
    off = wall[wall != wall.normalize()]
    if len(off):
        raise ValueError(f"{DAILY_LABEL_AMBIGUOUS}; the first is stamped {off[0]}")


def _cash_covered(bar_start: np.ndarray, bar_end: np.ndarray, start: Any, end: Any, missing_days: Any) -> np.ndarray:
    """Bars whose whole right-closed interval ``(bar_start, bar_end]`` lies on covered days: the days from
    ``start``'s to ``end``'s (UTC), none of them missing. Coverage is whole days, as FlexData states it: a day inside
    the stored span and not missing has every settlement of the day, so its quiet hours are a real zero."""
    first_day, last_day = bar_start // _DAY_NS, bar_end // _DAY_NS  # an end at 00:00 needs that new day
    covered = (first_day >= _utc_ns([start])[0] // _DAY_NS) & (last_day <= _utc_ns([end])[0] // _DAY_NS)
    missing = np.unique(_utc_ns(pd.to_datetime(list(missing_days))) // _DAY_NS) if missing_days else None
    if missing is not None and len(missing):
        covered &= np.searchsorted(missing, last_day, side="right") == np.searchsorted(missing, first_day)
    return covered


def _bind_cash(out: pd.DataFrame, binding: DatasetBinding, rows: Mapping[str, dict[str, Any]], provider: Any,
               symbols: np.ndarray, close: np.ndarray | None, bar_start: np.ndarray, bar_end: np.ndarray) -> None:
    """The ``Funding:`` cash columns on ``out`` in place: per row the sum of the events with ``time_end`` in
    ``(bar_start, bar_end]`` (the settlement-bar rule, docs/specs/FUNDING_TIMING_2026-11-14.md).

    Only rows from a symbol's first to its last real trade bar (finite ``close``) can hold a position; they are
    charged, every other row is NaN (the lifetime mask ``Funding`` applies to its evaluated rate). On those rows the run refuses, naming the symbol and dates, when a bar is not
    covered (no record of whether it had a settlement), an event's value is NaN (for example a missing mark), or an
    event falls between two of the symbol's rows (no bar to charge it on): each would be charged as zero.
    """
    problems: list[str] = []
    codes, names = pd.factorize(symbols)
    order = np.lexsort((bar_end, codes))
    cuts = np.flatnonzero(codes[order][1:] != codes[order][:-1]) + 1
    spans = {}
    for part in np.split(order, cuts) if len(order) else ():
        real = np.flatnonzero(np.isfinite(close[part])) if close is not None else np.arange(len(part))
        if len(real):
            spans[str(names[codes[part[0]]])] = part[real[0]:real[-1] + 1]
    when = lambda ns: str(pd.Timestamp(int(ns)))  # noqa: E731
    for name, field in binding.cash:
        row = rows.get(name.casefold())
        if row is None:
            raise ValueError(f"Settings Funding: dataset {name} is no longer in the provider's catalog")
        values = np.full(len(out), np.nan)  # missing outside every symbol's trade lifetime: Funding charges nothing
        if spans:
            first = pd.Timestamp(int(min(bar_start[part[0]] for part in spans.values())))
            last = pd.Timestamp(int(max(bar_end[part[-1]] for part in spans.values())))
            records = provider.get_dataset(row["name"], symbols=sorted(spans), fields=[field], start=first, end=last)
            missing = [column for column in ("time_end", "symbol", field) if column not in records]
            if missing:
                raise ValueError(f"dataset {name}: the provider's rows have no {', '.join(missing)} column")
            records = records[pd.notna(records["time_end"])]
            times = _utc_ns(records["time_end"])
            amounts = pd.to_numeric(records[field], errors="coerce").to_numpy(dtype=np.float64)
            record_symbols = records["symbol"].astype(str).str.casefold().to_numpy()
            coverage = None
            if callable(getattr(provider, "dataset_coverage", None)):
                coverage = {str(symbol).casefold(): bounds for symbol, bounds in
                            (provider.dataset_coverage(row["name"], symbols=sorted(spans)) or {}).items()}
            for symbol, part in spans.items():
                mine = record_symbols == symbol.casefold()
                at, amount = times[mine], amounts[mine]
                start, end = bar_start[part], bar_end[part]
                if coverage is not None:
                    bounds = coverage.get(symbol.casefold())
                elif len(at):
                    bounds = (pd.Timestamp(int(at.min())), pd.Timestamp(int(at.max())), ())
                else:
                    bounds = None
                covered = (_cash_covered(start, end, *bounds) if bounds is not None
                           else np.zeros(len(end), dtype=bool))
                if not covered.all():
                    gap = np.flatnonzero(~covered)
                    problems.append(f"{symbol}: {len(gap)} bar(s) ending {when(end[gap[0]])} to {when(end[gap[-1]])} "
                                    f"are outside the stored coverage of {row['name']} (or on a missing day)")
                inside = (at > start[0]) & (at <= end[-1])
                at, amount = at[inside], amount[inside]
                target = np.searchsorted(end, at, side="left")  # the first bar ending at or after the event
                lands = start[target] < at
                if not lands.all():
                    stray = at[~lands]
                    problems.append(f"{symbol}: {len(stray)} {row['name']} settlement(s) fall between two of its "
                                    f"bars ({when(stray[0])}" + (f" to {when(stray[-1])}" if len(stray) > 1 else "")
                                    + "), so no bar can charge them")
                unknown = ~np.isfinite(amount)
                if unknown.any():
                    bad = at[unknown]
                    problems.append(f"{symbol}: {len(bad)} {row['name']} settlement(s) without a {field} value "
                                    f"({when(bad[0])}" + (f" to {when(bad[-1])}" if len(bad) > 1 else "")
                                    + "), for example a missing mark record")
                ok = lands & ~unknown
                values[part] = np.bincount(target[ok], weights=amount[ok], minlength=len(part))
        out[cash_column_name(name, field)] = values
    if problems:
        shown = problems[:10] + ([f"... and {len(problems) - 10} more"] if len(problems) > 10 else [])
        raise ValueError("Settings Funding: StoreValue cannot charge every settlement, so a real charge would be "
                         "dropped; load the dataset for these spans or move the test dates:\n  " + "\n  ".join(shown))


def event_columns(source: Any) -> frozenset[str]:
    """The ``event`` columns among the StoreValue columns of a bound frame (``attrs["datasets"]``) or its cache
    (``build_metadata["datasets"]``), lower-cased. Read from the binding's catalog rows (``time_kind``), never from
    a stored list, so a frame bound by an earlier release reads the same; a dataset the catalog no longer lists
    stops the run (bind the data again)."""
    metadata = (getattr(source, "attrs", None) if isinstance(source, pd.DataFrame) else getattr(
        source, "build_metadata", None)) or {}
    binding = DatasetBinding.from_dict(metadata.get("datasets"))
    if not binding.requests and not binding.cash:
        if metadata.get("dataset_columns"):
            # A cache built before it kept its binding: the run cannot tell its event columns.
            raise ValueError("StoreValue: this data has StoreValue columns but no record of their datasets (it was "
                             "built by an earlier release); load the data again")
        return frozenset()
    rows = _catalog(default_provider())
    names = {name.casefold() for name, _ in (*binding.requests, *binding.cash)} | (
        {binding.prices.casefold()} if binding.prices else set())
    if all(name in rows for name in names) and _catalog_digest(rows, names) != binding.catalog:
        raise ValueError("StoreValue: the dataset catalog differs from the one this data was bound with (a changed "
                         "catalog or another provider), so the run cannot tell how a coarser clock reads it; load the "
                         "data again")
    events = set()
    for name, field in binding.requests:
        row = rows.get(name.casefold())
        if row is None:
            raise ValueError(f"StoreValue: dataset {name} is no longer in the provider's catalog, so the run cannot "
                             "tell how a coarser clock reads it; load the data again")
        if row["time_kind"] == "event":
            events.add(column_name(name, field).lower())
    return frozenset(events)


def period_values(values: np.ndarray, real: np.ndarray, period: np.ndarray, periods: int, *,
                  event: bool) -> np.ndarray:
    """One bound column read on a coarser clock: the value of each of ``periods`` periods.

    ``values``, ``real`` (the row is a real bar of its symbol) and ``period`` (the row's period, -1 for none) are
    flat arrays of one symbol's rows or of several symbols' rows with one period number per (period, symbol); the
    rows of one period are in time order. An ``interval`` or ``point`` column takes the value at the period's last
    real bar, NaN included; an ``event`` column the sum over its real bars, NaN when any of them is NaN. A period
    without a real bar is NaN.
    """
    values = np.asarray(values, dtype=np.float64)
    rows = np.flatnonzero(np.asarray(real, dtype=bool) & (np.asarray(period) >= 0))
    owner = np.asarray(period)[rows].astype(np.int64)
    out = np.full(periods, np.nan)
    if not len(rows):
        return out
    if event:
        known = np.isfinite(values[rows])
        total = np.bincount(owner, weights=np.where(known, values[rows], 0.0), minlength=periods)
        unknown = np.bincount(owner, weights=~known, minlength=periods)
        seen = np.bincount(owner, minlength=periods)
        return np.where((seen > 0) & (unknown == 0), total, np.nan)
    last = np.full(periods, -1, dtype=np.int64)
    np.maximum.at(last, owner, rows)
    out[last >= 0] = values[last[last >= 0]]
    return out


def _swap_prices(out: pd.DataFrame, name: str, rows: Mapping[str, dict[str, Any]], provider: Any,
                 clock: Mapping[str, Any], symbols: np.ndarray, bar_start: np.ndarray, bar_end: np.ndarray,
                 labels: np.ndarray) -> None:
    """``Prices: <name>`` on ``out`` in place (a shallow copy): each real bar's O H L C from the record covering
    exactly the bar, else NaN (a missing bar); ``out.attrs["prices_missing"]`` counts the bars made missing and
    lists them (``bars``: (symbol, label ns) pairs, so a run can count only the rows it keeps)."""
    row = rows.get(name.casefold())
    if row is None:
        raise ValueError(f"Prices: dataset {name} is no longer in the provider's catalog")
    row = _prices_row(rows, name)
    problem = prices_cadence_problem(row, clock["timeframe"])
    if problem:
        raise ValueError(problem)
    cadence = _duration(row["cadence"], f"dataset {name} cadence").value
    fields = {item.casefold(): item for item in row["fields"]}
    wanted = [fields[field] for field in PRICE_FIELDS]
    prices = {key: pd.to_numeric(out[key], errors="coerce").to_numpy(dtype=np.float64) for key in "OHLC"}
    # A row without a real trade bar stays one; only real bars take the dataset's prices.
    real = np.isfinite(prices["C"])
    records = provider.get_dataset(row["name"], symbols=sorted(set(symbols[real].tolist())), fields=wanted,
                                   start=pd.Timestamp(int(bar_end[real].min())) if real.any() else None,
                                   end=pd.Timestamp(int(bar_end[real].max())) if real.any() else None)
    # available_at is not read: a bar's prices are its own, like trade OHLC.
    missing = [column for column in ("time_end", "symbol", *wanted) if column not in records]
    if missing:
        raise ValueError(f"dataset {name}: the provider's rows have no {', '.join(missing)} column")
    ends = _utc_ns(records["time_end"])
    record_symbols = records["symbol"].astype(str).str.casefold().to_numpy()
    numbers = np.column_stack([pd.to_numeric(records[field], errors="coerce").to_numpy(dtype=np.float64)
                               for field in wanted]) if len(records) else np.zeros((0, 4))
    order = np.lexsort((ends, record_symbols))
    by_symbol = {}
    if len(order):
        cuts = np.flatnonzero(record_symbols[order][1:] != record_symbols[order][:-1]) + 1
        by_symbol = {record_symbols[part[0]]: part for part in np.split(order, cuts)}
    swapped = np.full((len(out), 4), np.nan)
    matched = np.zeros(len(out), dtype=bool)
    codes, names = pd.factorize(symbols)
    row_order = np.lexsort((bar_end, codes))
    row_cuts = np.flatnonzero(codes[row_order][1:] != codes[row_order][:-1]) + 1
    for part in np.split(row_order, row_cuts) if len(row_order) else ():
        part = part[real[part]]
        records_at = by_symbol.get(str(names[codes[part[0]]]).casefold()) if len(part) else None
        if records_at is None:
            continue
        record_end = ends[records_at]
        twin = np.flatnonzero(record_end[1:] == record_end[:-1])
        if len(twin):
            raise ValueError(f"Prices: dataset {name} has two records for {symbols[part[0]]} ending "
                             f"{pd.Timestamp(int(record_end[twin[0]]))}")
        at = np.searchsorted(record_end, bar_end[part])
        found = at < len(record_end)
        found[found] &= record_end[at[found]] == bar_end[part][found]
        # Exact grid: the record covers the bar from its start to its end (a shortened bar finds none).
        found &= bar_end[part] - cadence == bar_start[part]
        hits, used = part[found], records_at[at[found]]
        swapped[hits] = numbers[used]
        matched[hits] = True
    complete = matched & np.isfinite(swapped).all(axis=1)
    swapped[~complete] = np.nan
    for column, key in enumerate("OHLC"):
        # Rows without a real trade bar keep their (missing) prices; every real bar takes the dataset's or NaN.
        out[key] = np.where(real, swapped[:, column], prices[key])
    made_missing = real & ~complete
    counts = pd.Series(symbols[made_missing]).value_counts()
    out.attrs["prices_missing"] = {"dataset": str(row["name"]), "total": int(made_missing.sum()),
                                   "by_symbol": {str(symbol): int(n) for symbol, n in sorted(counts.items())},
                                   "bars": tuple(zip(map(str, symbols[made_missing]),
                                                     map(int, labels[made_missing])))}
