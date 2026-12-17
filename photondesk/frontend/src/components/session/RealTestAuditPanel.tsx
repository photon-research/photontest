import { useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import {
  auditRealTestScript,
  type RealTestAuditReport,
  type RealTestCompatibilityClass,
} from "@/api/realtest";

const CLASS_ORDER: RealTestCompatibilityClass[] = [
  "first-class",
  "translated",
  "recipe-required",
  "live-rejected",
  "unsupported",
];

// Semantic colours (shared tokens), one per compatibility class.
const CLASS_STYLE: Record<RealTestCompatibilityClass, string> = {
  "first-class": "border-positive/30 bg-positive/10 text-positive",
  translated: "border-accent/40 bg-accent/10 text-indigo-300",
  "recipe-required": "border-warning/30 bg-warning/10 text-warning",
  "live-rejected": "border-warning/30 bg-warning/5 text-orange-300",
  unsupported: "border-negative/30 bg-negative/10 text-negative",
};

type Finding = RealTestAuditReport["findings"][number];

const FINDING_COLUMNS: DataColumn<Finding & { index: number }>[] = [
  {
    key: "class",
    label: "Class",
    align: "left",
    text: (f) => f.compatibility_class,
    value: (f) => CLASS_ORDER.indexOf(f.compatibility_class as RealTestCompatibilityClass),
    render: (f) => (
      <span className={`rounded border px-1 py-px text-mini ${CLASS_STYLE[f.compatibility_class as RealTestCompatibilityClass] ?? "border-line text-muted"}`}>
        {f.compatibility_class}
      </span>
    ),
  },
  { key: "code", label: "Code", align: "left", text: (f) => f.code ?? "", className: "font-mono text-muted" },
  { key: "construct", label: "Construct", align: "left", text: (f) => f.construct, className: "font-medium" },
  { key: "path", label: "Path", align: "left", text: (f) => f.path, className: "text-muted" },
  {
    key: "message",
    label: "Message",
    align: "left",
    text: (f) => {
      const next = f.replacement_or_recipe || f.suggested_alternative;
      return next ? `${f.message} Supported next step: ${next}` : f.message;
    },
    render: (f) => {
      const next = f.replacement_or_recipe || f.suggested_alternative;
      return (
        <div className="min-w-[280px] whitespace-normal">
          <div>{f.message}</div>
          {next ? <div className="mt-0.5 text-indigo-300">Supported next step: {next}</div> : null}
        </div>
      );
    },
  },
];

interface Props {
  initialSource?: string;
  initialSourceName?: string;
}

export default function RealTestAuditPanel({
  initialSource = "",
  initialSourceName = "inline.rts",
}: Props) {
  const [source, setSource] = useState(initialSource);
  const [sourceName, setSourceName] = useState(initialSourceName);
  const [report, setReport] = useState<RealTestAuditReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleAudit() {
    if (!source.trim() || loading) return;
    setLoading(true);
    setError(null);
    try {
      const result = await auditRealTestScript({
        script_text: source,
        source_name: sourceName.trim() || "inline.rts",
      });
      setReport(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Audit failed");
    } finally {
      setLoading(false);
    }
  }

  const inputClass = "rounded border border-line-strong bg-surface-0 px-1.5 text-tiny text-fg focus:border-accent focus:outline-none";

  return (
    // Natural height: the findings table shows every row; the box around the
    // panel scrolls when the report is taller than the screen.
    <section className="flex flex-col gap-2 text-tiny text-fg">
      <div className="flex flex-wrap items-end gap-2">
        <label className="flex min-w-48 flex-1 flex-col gap-0.5">
          <span className="text-micro font-medium uppercase tracking-wider text-muted">Source name</span>
          <input
            className={`h-6 ${inputClass}`}
            value={sourceName}
            onChange={(event) => setSourceName(event.target.value)}
          />
        </label>
        <button
          type="button"
          className="h-6 rounded bg-indigo-600 px-3 text-mini font-medium text-white hover:bg-indigo-500 cursor-pointer disabled:cursor-not-allowed disabled:opacity-40"
          disabled={!source.trim() || loading}
          onClick={handleAudit}
        >
          {loading ? "Auditing" : "Audit"}
        </button>
      </div>

      <label className="flex flex-col gap-0.5">
        <span className="text-micro font-medium uppercase tracking-wider text-muted">RealTest source</span>
        <textarea
          className={`${report ? "h-28" : "h-56"} resize-y py-1.5 font-mono leading-5 ${inputClass}`}
          value={source}
          placeholder="Paste a RealTest .rts script to see what PhotonTest supports"
          onChange={(event) => setSource(event.target.value)}
        />
      </label>

      {error && (
        <div className="rounded border border-negative/40 bg-negative/10 px-2 py-1 text-negative">
          {error}
        </div>
      )}

      {report && (
        <div className="flex shrink-0 flex-col gap-2">
          <div className="flex flex-wrap gap-1.5">
            {CLASS_ORDER.map((name) => (
              <span
                key={name}
                className={`rounded border px-1.5 py-0.5 text-mini ${CLASS_STYLE[name]}`}
              >
                {name}: {report.summary[name] ?? 0}
              </span>
            ))}
          </div>

          {report.reconciliation_status && (
            <div className="rounded border border-line bg-surface-1 px-2 py-1 text-mini">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-medium text-fg">R0-R6 reconciliation</span>
                {Object.entries(report.reconciliation_status.levels).map(([level, status]) => (
                  <span key={level} className="rounded bg-surface-2 px-1.5 py-px text-muted">
                    {level}: {status}
                  </span>
                ))}
              </div>
              <div className="mt-0.5 text-muted">{report.reconciliation_status.reason}</div>
            </div>
          )}

          <div className="overflow-x-auto rounded border border-line">
            <DataTable
              columns={FINDING_COLUMNS}
              rows={report.findings.map((f, index) => ({ ...f, index }))}
              rowKey={(f) => `${f.path}-${f.construct}-${f.index}`}
              ariaLabel="RealTest audit findings"
              emptyText="No findings"
            />
          </div>
        </div>
      )}
    </section>
  );
}
