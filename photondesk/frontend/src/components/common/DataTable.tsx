// One results table for the comparison workbench (Phase 1), generalised from
// the former StatsTable: sticky header, multi-level sort (Shift+click adds a level),
// per-column polarity gradient, "—" for missing and "∞" for infinite values,
// and keyboard row focus (Up/Down). Copy/CSV use `tableMatrix`.

import { useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import { gradientBg } from "@/utils/gradient";
import type { XlsxSheet } from "@/utils/xlsx";
import type { MetricUnit } from "@/types/compare";

export type Polarity = "higher" | "lower" | "neutral";

export interface DataColumn<R> {
  key: string;
  label: string;
  /** Header tooltip (metric definition). */
  title?: string;
  align?: "left" | "right";
  /** Numeric value for sort and gradient; null when missing, ±Infinity allowed. */
  value?: (row: R) => number | null;
  /** Display text (also used for copy/CSV and for sorting text columns). */
  text: (row: R) => string;
  /** Header and text of a copied or saved table where they differ from the screen. */
  fileLabel?: string;
  fileText?: (row: R) => string;
  /** Optional rich cell content; defaults to `text`. */
  render?: (row: R) => ReactNode;
  /** Gradient direction; "neutral" or undefined means no gradient. */
  polarity?: Polarity;
  /** Extra classes for the cells of this column. */
  className?: string;
  /** Excel number format for XLSX export (see `numFmtForUnit`). */
  numFmt?: string;
  /** Extra header content after the label (e.g. a button); clicks on it do not sort. */
  headerExtra?: ReactNode;
}

export interface SortLevel {
  key: string;
  desc: boolean;
}

interface Props<R> {
  columns: DataColumn<R>[];
  rows: R[];
  rowKey: (row: R) => string;
  ariaLabel: string;
  focusedKey?: string | null;
  onFocusChange?: (key: string) => void;
  /** Keys other than Up/Down while a row is focused (Space, B, F2, ...). */
  onRowKeyDown?: (row: R, event: KeyboardEvent<HTMLDivElement>) => void;
  rowClassName?: (row: R) => string;
  onRowDoubleClick?: (row: R) => void;
  /** Single click on a row (in addition to focusing it). */
  onRowClick?: (row: R) => void;
  emptyText?: string;
  /** Sort applied before the user clicks a header. */
  initialSort?: SortLevel[];
  /** Rows pinned below the sorted rows (e.g. a bold portfolio total); not sorted, no gradient. */
  footerRows?: R[];
}

/** The comparable value of a cell: number, ±Infinity, or null when missing. */
function cellNumber<R>(column: DataColumn<R>, row: R): number | null {
  if (!column.value) return null;
  const v = column.value(row);
  return typeof v === "number" && !Number.isNaN(v) ? v : null;
}

export function sortRows<R>(rows: R[], columns: DataColumn<R>[], levels: SortLevel[]): R[] {
  if (levels.length === 0) return rows;
  const byKey = new Map(columns.map((c) => [c.key, c]));
  return [...rows].sort((a, b) => {
    for (const level of levels) {
      const column = byKey.get(level.key);
      if (!column) continue;
      let cmp = 0;
      if (column.value) {
        const va = cellNumber(column, a);
        const vb = cellNumber(column, b);
        // Missing values sort last whatever the direction.
        if (va === null || vb === null) {
          if (va === vb) continue;
          return va === null ? 1 : -1;
        }
        cmp = va === vb ? 0 : va < vb ? -1 : 1;
      } else {
        cmp = column.text(a).localeCompare(column.text(b), undefined, { numeric: true });
      }
      if (cmp !== 0) return level.desc ? -cmp : cmp;
    }
    return 0;
  });
}

/** Per-column 0..1 "goodness" for the gradient, or null (missing / neutral). */
export function gradientNorms<R>(rows: R[], column: DataColumn<R>): (number | null)[] {
  if (!column.value || !column.polarity || column.polarity === "neutral") return rows.map(() => null);
  const values = rows.map((row) => cellNumber(column, row));
  const finite = values.filter((v): v is number => v !== null && Number.isFinite(v));
  if (values.filter((v) => v !== null).length < 2) return values.map(() => null);
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  return values.map((v) => {
    if (v === null) return null;
    let raw: number;
    if (v === Infinity) raw = 1;
    else if (v === -Infinity) raw = 0;
    else raw = max === min ? 0.5 : (v - min) / (max - min);
    return column.polarity === "higher" ? raw : 1 - raw;
  });
}

/** Header row plus text rows, for clipboard (TSV) and CSV export. */
export function tableMatrix<R>(columns: DataColumn<R>[], rows: R[]): string[][] {
  return [columns.map((c) => c.fileLabel ?? c.label), ...rows.map((row) => columns.map((c) => (c.fileText ?? c.text)(row)))];
}

/** Excel number format for a metric registry unit (values stay as stored). */
export function numFmtForUnit(unit: MetricUnit | undefined): string | undefined {
  switch (unit) {
    case "fraction": return "0.00%";
    case "pct": return '0.00"%"';
    case "money": return "#,##0.00";
    case "ratio": return "0.00";
    case "int": return "0";
    case "count": return "0.0";
    default: return undefined;
  }
}

/**
 * One XLSX sheet from DataTable columns and rows: finite `value`s become
 * numeric cells (with the column's `numFmt`), everything else (text columns,
 * missing, ±Infinity) is written as the column's display text.
 */
export function tableXlsxSheet<R>(name: string, columns: DataColumn<R>[], rows: R[]): XlsxSheet {
  return {
    name,
    columns: columns.map((c) => ({ header: c.fileLabel ?? c.label, numFmt: c.numFmt })),
    rows: rows.map((row) =>
      columns.map((c) => {
        const v = c.value?.(row);
        return typeof v === "number" && Number.isFinite(v) ? v : (c.fileText ?? c.text)(row);
      }),
    ),
  };
}

export default function DataTable<R>({
  columns,
  rows,
  rowKey,
  ariaLabel,
  focusedKey,
  onFocusChange,
  onRowKeyDown,
  rowClassName,
  onRowDoubleClick,
  onRowClick,
  emptyText = "No rows",
  initialSort = [],
  footerRows = [],
}: Props<R>) {
  const [sort, setSort] = useState<SortLevel[]>(initialSort);
  const containerRef = useRef<HTMLDivElement>(null);
  const sorted = useMemo(() => sortRows(rows, columns, sort), [rows, columns, sort]);
  const norms = useMemo(
    () => new Map(columns.map((c) => [c.key, gradientNorms(sorted, c)])),
    [columns, sorted],
  );

  const handleSort = (key: string, additive: boolean) => {
    setSort((current) => {
      const existing = current.find((s) => s.key === key);
      if (additive) {
        if (!existing) return [...current, { key, desc: true }];
        return current.map((s) => (s.key === key ? { ...s, desc: !s.desc } : s));
      }
      if (existing && current.length === 1) return [{ key, desc: !existing.desc }];
      return [{ key, desc: true }];
    });
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (sorted.length === 0) return;
    const index = sorted.findIndex((row) => rowKey(row) === focusedKey);
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      const next = index < 0 ? 0 : Math.min(sorted.length - 1, Math.max(0, index + step));
      onFocusChange?.(rowKey(sorted[next]));
      return;
    }
    if (index >= 0) onRowKeyDown?.(sorted[index], event);
  };

  if (rows.length === 0 && footerRows.length === 0) {
    return <div className="flex items-center justify-center py-6 text-tiny text-slate-500">{emptyText}</div>;
  }

  return (
    <div
      ref={containerRef}
      tabIndex={0}
      onKeyDown={handleKeyDown}
      className="overflow-auto outline-none focus-visible:ring-1 focus-visible:ring-indigo-500/50"
    >
      <table role="grid" aria-label={ariaLabel} className="w-full border-collapse text-tiny">
        <thead className="sticky top-0 z-10">
          <tr className="bg-slate-900 border-b border-slate-700">
            {columns.map((column) => {
              const level = sort.findIndex((s) => s.key === column.key);
              const active = level >= 0 ? sort[level] : null;
              return (
                <th
                  key={column.key}
                  scope="col"
                  title={column.title ? `${column.title}\n\nClick to sort, Shift+click to add a sort level.` : "Click to sort, Shift+click to add a sort level."}
                  aria-sort={active ? (active.desc ? "descending" : "ascending") : "none"}
                  onClick={(e) => handleSort(column.key, e.shiftKey)}
                  className={`px-2.5 py-1.5 font-semibold text-slate-300 whitespace-nowrap cursor-pointer select-none hover:text-white ${
                    column.align === "left" ? "text-left" : "text-right"
                  }`}
                >
                  {column.label}
                  {active && (
                    <span className="ml-0.5 inline-flex items-center align-middle text-indigo-300" data-testid="sort-indicator">
                      {active.desc ? <ChevronDown size={11} /> : <ChevronUp size={11} />}
                      {sort.length > 1 && <span className="text-nano">{level + 1}</span>}
                    </span>
                  )}
                  {column.headerExtra && (
                    <span onClick={(e) => e.stopPropagation()} className="ml-1 inline-flex align-middle">
                      {column.headerExtra}
                    </span>
                  )}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {sorted.map((row, rowIndex) => {
            const key = rowKey(row);
            const focused = key === focusedKey;
            return (
              <tr
                key={key}
                data-row-key={key}
                aria-selected={focused}
                onClick={() => {
                  onFocusChange?.(key);
                  containerRef.current?.focus();
                  onRowClick?.(row);
                }}
                onDoubleClick={onRowDoubleClick ? () => onRowDoubleClick(row) : undefined}
                className={`border-b border-slate-800 ${focused ? "outline outline-1 -outline-offset-1 outline-indigo-400/70 bg-indigo-500/5" : "hover:bg-slate-800/40"} ${rowClassName?.(row) ?? ""}`}
              >
                {columns.map((column) => {
                  const norm = norms.get(column.key)?.[rowIndex] ?? null;
                  const missing = column.value ? cellNumber(column, row) === null : false;
                  return (
                    <td
                      key={column.key}
                      className={`px-2.5 py-1 whitespace-nowrap ${column.align === "left" ? "text-left" : "text-right font-mono tabular-nums"} ${
                        missing ? "text-slate-500" : "text-slate-200"
                      } ${column.className ?? ""}`}
                      style={norm === null ? undefined : { backgroundColor: gradientBg(norm) }}
                    >
                      {column.render ? column.render(row) : column.text(row)}
                    </td>
                  );
                })}
              </tr>
            );
          })}
          {footerRows.map((row) => {
            const key = rowKey(row);
            const focused = key === focusedKey;
            return (
              <tr
                key={key}
                data-row-key={key}
                data-footer-row="true"
                aria-selected={focused}
                onClick={() => {
                  onFocusChange?.(key);
                  containerRef.current?.focus();
                  onRowClick?.(row);
                }}
                onDoubleClick={onRowDoubleClick ? () => onRowDoubleClick(row) : undefined}
                className={`border-t border-slate-600 font-semibold ${focused ? "outline outline-1 -outline-offset-1 outline-indigo-400/70 bg-indigo-500/5" : "hover:bg-slate-800/40"} ${rowClassName?.(row) ?? ""}`}
              >
                {columns.map((column) => {
                  const missing = column.value ? cellNumber(column, row) === null : false;
                  return (
                    <td
                      key={column.key}
                      className={`px-2.5 py-1 whitespace-nowrap ${column.align === "left" ? "text-left" : "text-right font-mono tabular-nums"} ${
                        missing ? "text-slate-500" : "text-slate-100"
                      } ${column.className ?? ""}`}
                    >
                      {column.render ? column.render(row) : column.text(row)}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
