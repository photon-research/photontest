// One engine metric as a table column, the same in the comparison, strategy and sweep tables. On screen it has the
// app's name and rounding; copied or saved, the name and format such files always had.

import { numFmtForUnit, type DataColumn } from "@/components/common/DataTable";
import { metricMeta, type ResolvedRegistry } from "@/utils/metricRegistry";

const shown = (v: number | null, format: (v: number) => string) =>
  v === null ? "—" : v === Infinity ? "∞" : v === -Infinity ? "-∞" : format(v);

export function metricColumn<R>(
  registry: ResolvedRegistry, key: string, value: (row: R) => number | null, extra: Partial<DataColumn<R>> = {},
): DataColumn<R> {
  const meta = metricMeta(registry, key);
  return {
    key,
    label: meta.label,
    fileLabel: meta.fileLabel,
    title: meta.description || undefined,
    numFmt: numFmtForUnit(meta.unit),
    value,
    polarity: meta.polarity,
    text: (row) => shown(value(row), meta.format),
    fileText: (row) => shown(value(row), meta.fileFormat),
    ...extra,
  };
}
