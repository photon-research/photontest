"""Local, explicit RealTest symbol information without provider inference."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd


_FIELD_NAMES = {
    name.casefold(): name for name in (
        "Symbol", "Sector", "Industry", "Name", "Exchange", "Currency", "Type",
        "Shares", "Float", "GICS", "DelistDate", "PointValue", "TickSize",
        "PriceMult", "Margin", "Expiry",
    )
}
_ECONOMICS_FIELDS = {"PointValue", "TickSize", "PriceMult", "Margin"}
_STOCK_FIELDS = {"Sector", "Industry", "Name", "Exchange", "Currency", "Type",
                 "Shares", "Float", "GICS", "DelistDate"}


def _blank(value: Any) -> bool:
    return value is None or pd.isna(value) or str(value).strip() == ""


def merge_sym_info_tables(tables: Iterable[pd.DataFrame]) -> dict[str, dict[str, Any]]:
    """Merge authored columns in table order, retaining unrecognized fields.

    Later nonblank stock fields override in authored file and row order. Stock
    blanks and absent columns leave an earlier value intact. Economics blanks
    and zero leave an earlier value intact, as native import does.
    Values retain their supplied representation for each consuming field's owner.
    Native controls settle both stock and instrument fields.
    """
    # Import at use time: RTS import and execution consume this same reader.
    from photontest.realtest_execution import normalize_csv_symbol

    merged: dict[str, dict[str, Any]] = {}
    for table_number, table in enumerate(tables, start=1):
        columns = [str(column).strip() for column in table.columns]
        keys = [column.casefold() for column in columns]
        if len(set(keys)) != len(keys):
            raise ValueError(f"SymInfo table {table_number} has a duplicate column")
        if "symbol" not in keys:
            raise ValueError(f"SymInfo table {table_number} requires a Symbol column")
        symbol_column = keys.index("symbol")
        fields = [_FIELD_NAMES.get(key, column) for key, column in zip(keys, columns)]
        rows: dict[str, pd.Series] = {}
        for row_number, values in enumerate(table.itertuples(index=False, name=None), start=1):
            raw_symbol = values[symbol_column]
            if pd.isna(raw_symbol) or not str(raw_symbol).strip():
                raise ValueError(f"SymInfo table {table_number} row {row_number} has an empty Symbol")
            symbol = normalize_csv_symbol(raw_symbol)
            authored = pd.Series({field: value for field, value in zip(fields, values)
                                  if field != "Symbol"}, dtype=object)
            unsettled = authored.drop(labels=list(_STOCK_FIELDS | _ECONOMICS_FIELDS), errors="ignore")
            if symbol in rows and not rows[symbol].equals(unsettled):
                raise ValueError(f"SymInfo table {table_number} row {row_number}: conflicting repeated Symbol {symbol}; native precedence is pending")
            rows[symbol] = unsettled
            metadata = merged.setdefault(symbol, {})
            for field, value in authored.items():
                if field in _ECONOMICS_FIELDS:
                    if _blank(value):
                        metadata.setdefault(field, value)
                        continue
                    try:
                        if float(value) == 0:
                            metadata.setdefault(field, value)
                            continue
                    except (TypeError, ValueError):
                        pass  # The economic consumer reports malformed authored values.
                if field not in _STOCK_FIELDS or field not in metadata or not _blank(value):
                    metadata[field] = value
    return merged


def read_sym_info_files(
    paths: Iterable[str | Path],
) -> dict[str, dict[str, Any]]:
    """Read explicit local CSV files and merge their authored fields in order.

    Dates remain authored text. Encoding and missing defaults belong to the
    consuming binding.
    """
    import csv

    tables = []
    for path in paths:
        with open(path, encoding="utf-8-sig", newline="") as stream:
            header = next((row for row in csv.reader(stream) if any(column.strip() for column in row)), [])
            keys = [column.strip().casefold() for column in header]
            if len(set(keys)) != len(keys):
                raise ValueError(f"SymInfo file {path} has a duplicate column")
            stream.seek(0)
            tables.append(pd.read_csv(stream, dtype=str, keep_default_na=False))
    return merge_sym_info_tables(tables)


def attach_sym_info_columns(
    panel: pd.DataFrame,
    metadata: Mapping[str, Mapping[str, Any]],
    bindings: Iterable[Mapping[str, Any]],
) -> pd.DataFrame:
    """Attach only requested metadata predicates, grouping labels or numbers.

    Sector/industry text is emitted only for SharedDataCache's existing grouping
    encoding. Ordinary string-valued expression requests remain unsupported.
    """
    from photontest.realtest_execution import normalize_csv_symbol

    result = panel.copy()
    symbols = panel.index.get_level_values("symbol").map(normalize_csv_symbol)
    unique_symbols = symbols.unique()
    for binding in bindings:
        column = str(binding["column"])
        if column in result:
            raise ValueError(f"RealTest binding column collides with supplied input: {column}")
        field = _FIELD_NAMES.get(str(binding["field"]).casefold(), str(binding["field"]))
        kind = binding.get("kind")
        values = {symbol: metadata.get(symbol, {}).get(field) for symbol in unique_symbols}
        if kind == "group":
            if field not in {"Sector", "Industry"} or column != field.lower():
                raise ValueError("SymInfo grouping supports only lower-case sector/industry columns")
            for symbol, value in values.items():
                if _blank(value):
                    raise ValueError(f"SymInfo {symbol} has missing supplied {field}; native missing-group behavior is unsupported")
                values[symbol] = str(value).lstrip().casefold()
        elif kind == "number":
            if field not in {"Shares", "Float", "GICS", "DelistDate"}:
                raise ValueError(f"Unsupported SymInfo numeric field {field}")
            for symbol, value in values.items():
                if _blank(value):
                    values[symbol] = 0.0
                    continue
                if field == "DelistDate":
                    from photontest.rts_import import _normalize_rts_date
                    text = str(value).strip()
                    if text in {"0", "0.0"}:
                        values[symbol] = 0.0
                        continue
                    day = _normalize_rts_date(text) if re.fullmatch(r"\d{8}|\d{4}-\d{2}-\d{2}", text) else None
                    if day is None:
                        raise ValueError(f"SymInfo {symbol} DelistDate requires an ISO date or YYYYMMDD")
                    values[symbol] = float(day.replace("-", ""))
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    raise ValueError(f"SymInfo {symbol} {field} must be a finite number") from None
                if not np.isfinite(number):
                    raise ValueError(f"SymInfo {symbol} {field} must be a finite number")
                if field == "GICS" and not number.is_integer():
                    raise ValueError(f"SymInfo {symbol} must supply an integer GICS code")
                values[symbol] = number
        elif kind is None and binding.get("op") in {"==", "!="}:
            if field not in {"Sector", "Industry", "Name", "Exchange", "Currency", "Type"}:
                raise ValueError(f"Unsupported SymInfo literal predicate field {field}")
            literal = binding["value"]
            if not isinstance(literal, str):
                raise ValueError("SymInfo predicates require a literal string value")
            for symbol, value in values.items():
                text = "n/a" if _blank(value) else str(value).lstrip()
                equal = text.casefold() == literal.casefold()
                values[symbol] = float(equal if binding["op"] == "==" else not equal)
        else:
            raise ValueError(f"Unsupported SymInfo binding for {field}")
        result[column] = symbols.map(values).to_numpy()
    return result


def foreign_currency_line(marked: Mapping[str, Any]) -> str | None:
    """The symbols of a run whose facts name another currency than the dollar (or a coin that stands for it)."""
    named = {symbol: str(facts.get("price_currency") or facts.get("currency") or "USD").upper() for symbol, facts in marked.items() if isinstance(facts, Mapping)}
    foreign = [f"{symbol} ({currency})" for symbol, currency in named.items() if currency not in ("USD", "USDT", "USDC")]
    return (f"Prices are taken as they are, without conversion, and counted as dollars: {', '.join(foreign[:3])}"
            + (f" and {len(foreign) - 3} more" if len(foreign) > 3 else "")) if foreign else None


def normalize_sym_info_economics(metadata: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Normalize supplied units; Margin remains descriptive dollars per contract."""
    from photontest.data_sources.rates import currency_code

    result = {}
    for symbol, fields in metadata.items():
        kind = str(fields.get("Type") or "").strip()
        facts = {"type": kind}
        if not _blank(fields.get("Currency")):
            facts["currency"] = currency_code(fields["Currency"])
        for authored, name, default in (("PointValue", "point_value", 1.0),
                                       ("TickSize", "tick_size", 0.0),
                                       ("PriceMult", "price_mult", 1.0),
                                       ("Margin", "margin", 0.0)):
            value = fields.get(authored)
            try:
                number = default if _blank(value) or float(value) == 0 else float(value)
            except (TypeError, ValueError):
                raise ValueError(f"SymInfo {symbol} {authored} must be a finite nonnegative number") from None
            if not np.isfinite(number) or number < 0:
                raise ValueError(f"SymInfo {symbol} {authored} must be a finite nonnegative number")
            facts[name] = number
        if not kind.casefold().startswith("fut") and facts["point_value"] != 1:
            raise ValueError(f"SymInfo {symbol} non-unit PointValue requires Type beginning Fut")
        result[symbol] = facts
    return result
