import { useEffect, useState } from "react";
import { getExecutionPreview } from "@/api/runs";
import type { ExecutionPreview, RunResult } from "@/types/run";

type AnyRecord = Record<string, unknown>;

const PROVENANCE_LABELS: Record<string, string> = {
  loader_fact: "Loader fact",
  explicit_configuration: "Explicit configuration",
  unavailable: "Unavailable",
};

const ASSUMPTION_GROUPS: Array<{ label: string; keys: string[] }> = [
  {
    label: "Timing family",
    keys: ["entry_time", "use_prev_bar_for_entries", "session_boundary_time", "bars_per_session"],
  },
  {
    label: "Order creation bars",
    keys: ["entry_order_days", "entry_order_calendar_days", "fill_latency_bars"],
  },
  {
    label: "Slippage model",
    keys: ["slippage_bps", "open_slip_bps", "close_slip_bps", "stop_slip_bps", "limit_slip_bps"],
  },
  {
    label: "Commission model",
    keys: ["fee_model", "commission_fixed", "commission_rate", "entry_fee_rate", "exit_fee_rate", "fee_bps"],
  },
  {
    label: "Carrying and roll",
    keys: [
      "idle_cash", "account_interest_model", "cash_interest_rate_annual", "short_proceeds_interest_rate_annual",
      "margin_interest_rate_annual", "short_borrow_interest_rate_annual", "long_financing_rate_annual",
      "short_borrow_rate_annual", "financing_periods_per_year", "futures_roll_cost", "attribute_roll_per_trade",
    ],
  },
  {
    label: "Per-strategy fees",
    keys: [],
  },
  {
    label: "Ambiguity policy",
    keys: ["ambiguity_mode", "same_bar_exit_priority", "intrabar_policy"],
  },
  {
    label: "Rounding",
    keys: ["price_round_step", "fill_price_round_step", "qty_round_step", "qty_round_mode", "qty_lot_size"],
  },
];

function asRecord(value: unknown): AnyRecord {
  return value && typeof value === "object" && !Array.isArray(value)
    ? value as AnyRecord
    : {};
}

function formatValue(value: unknown): string {
  if (value === undefined || value === null || value === "") return "unavailable";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

const BPS_KEYS = new Set([
  "slippage_bps", "open_slip_bps", "close_slip_bps", "stop_slip_bps", "limit_slip_bps",
  "fee_bps", "commission_rate", "entry_fee_rate", "exit_fee_rate",
  "entry_commission_rate", "exit_commission_rate",
]);

const CURRENCY_PER_FILL_KEYS = new Set(["commission", "commission_fixed"]);

const ANNUAL_FRACTION_KEYS = new Set([
  "cash_interest_rate_annual", "short_proceeds_interest_rate_annual", "margin_interest_rate_annual",
  "short_borrow_interest_rate_annual", "long_financing_rate_annual", "short_borrow_rate_annual",
]);

function formatAssumption(key: string, value: unknown): string {
  const suffix = BPS_KEYS.has(key)
    ? " bps"
    : CURRENCY_PER_FILL_KEYS.has(key)
      ? " (account currency per fill)"
    : ANNUAL_FRACTION_KEYS.has(key)
      ? " (annual fraction)"
      : "";
  return `${key}=${formatValue(value)}${suffix}`;
}

function formatEntries(record: AnyRecord, keys?: Set<string>): string {
  const values = Object.entries(record)
    .filter(([key, value]) => value !== undefined && value !== null && (!keys || keys.has(key)))
    .map(([key, value]) => formatAssumption(key, value));
  return values.length > 0 ? values.join(", ") : "unavailable";
}

function groupedOptions(receipt: AnyRecord, keys: string[]): string {
  const engine = asRecord(receipt.engine);
  const options = asRecord(engine.options);
  return formatEntries(options, new Set(keys));
}

function groupedFinancialModel(receipt: AnyRecord, group: "fees" | "carrying_and_roll"): string {
  const financial = asRecord(receipt.financial_model);
  const model = asRecord(financial[group]);
  const engine = asRecord(receipt.engine);
  const options = asRecord(engine.options);
  const keys = group === "fees"
    ? new Set(["fee_model", "slippage_bps", "fee_bps", "commission", "commission_rate", "entry_fee_rate", "exit_fee_rate", "commission_fixed"])
    : new Set([
      "idle_cash", "account_interest_model", "cash_interest_rate_annual", "short_proceeds_interest_rate_annual",
      "margin_interest_rate_annual", "short_borrow_interest_rate_annual", "long_financing_rate_annual",
      "short_borrow_rate_annual", "financing_periods_per_year", "futures_roll_cost", "attribute_roll_per_trade",
    ]);
  // Prefer the frozen engine option where the same value is present, while
  // retaining receipt-only fields from the canonical financial model summary.
  const merged: AnyRecord = {};
  for (const [key, value] of Object.entries(model)) {
    if (keys.has(key) && value !== undefined && value !== null) merged[key] = value;
  }
  for (const [key, value] of Object.entries(options)) {
    if (keys.has(key) && value !== undefined && value !== null) merged[key] = value;
  }
  return formatEntries(merged);
}

function perStrategyFees(receipt: AnyRecord): string {
  const financial = asRecord(receipt.financial_model);
  const fees = asRecord(financial.fees);
  const rows = Array.isArray(fees.per_strategy) ? fees.per_strategy : [];
  const formatted = rows
    .map((row) => {
      const strategy = asRecord(row);
      const name = formatValue(strategy.name);
      const costs = formatEntries(strategy, new Set([
        "commission", "commission_fixed", "commission_rate",
        "entry_commission_rate", "exit_commission_rate",
      ]));
      return costs === "unavailable" ? null : `${name}: ${costs}`;
    })
    .filter((row): row is string => row !== null);
  return formatted.length > 0 ? formatted.join("; ") : "unavailable";
}

function compact(value: unknown): string {
  return formatValue(value);
}

function readableClock(value: unknown): string {
  const clock = asRecord(value);
  return formatValue(clock.bar_size ?? clock.timeframe ?? value);
}

function readableTiming(value: unknown): string {
  if (typeof value !== "string") return formatValue(value);
  return value.replace(/_/g, " ");
}

function temporalSessionSummary(contract: AnyRecord, sourceClock: AnyRecord): string {
  const policy = asRecord(contract.session_policy);
  const values = [
    sourceClock.session ?? policy.session ?? policy.kind,
    sourceClock.calendar ?? policy.calendar,
    sourceClock.timezone ?? policy.timezone,
    sourceClock.session_boundary_time ?? policy.boundary_time ?? policy.boundary,
  ]
    .filter((value) => value !== undefined && value !== null && value !== "")
    .map((value) => formatValue(value));
  return values.length > 0 ? values.join(" · ") : "unavailable";
}

function temporalStrategySummary(contract: AnyRecord): string {
  const clocks = asRecord(contract.strategy_clocks);
  const values = Object.entries(clocks).map(([name, clock]) => `${name}: ${readableClock(clock)}`);
  return values.length > 0 ? values.join("; ") : "unavailable";
}

function temporalExecutionSummary(contract: AnyRecord): string {
  const execution = asRecord(contract.execution_sources);
  const symbols = asRecord(execution.symbols);
  const values = Object.entries(symbols).map(([symbol, source]) => {
    const details = asRecord(source);
    const timing = details.timing ?? details.open_close_timing ?? details.range_timing;
    const suffix = timing === undefined ? "" : ` (${readableTiming(timing)})`;
    return `${symbol}: ${readableClock(details)}${suffix}`;
  });
  if (values.length === 0) return "unavailable";
  const visible = values.slice(0, 8);
  return visible.join("; ") + (values.length > visible.length ? `; +${values.length - visible.length} more` : "");
}

interface Props {
  run: RunResult;
}

export default function ExecutionAssumptionPanel({ run }: Props) {
  const [preview, setPreview] = useState<ExecutionPreview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [absent, setAbsent] = useState(false);

  useEffect(() => {
    if (run.status !== "completed") {
      setPreview(null);
      setError(null);
      setAbsent(false);
      return;
    }
    let cancelled = false;
    setPreview(null);
    setError(null);
    setAbsent(false);
    void getExecutionPreview(run.session_id, run.id)
      .then((value) => {
        if (cancelled) return;
        setPreview(value);
        setAbsent(value === null);
      })
      .catch(() => {
        if (!cancelled) setError("Stored execution preview is not available for this run.");
      });
    return () => {
      cancelled = true;
    };
  }, [run.status, run.session_id, run.id]);

  const receipt = asRecord(run.receipt);
  const temporalContract = asRecord(receipt.temporal_contract);
  const sourceClock = asRecord(temporalContract.source_clock);
  const testClock = asRecord(temporalContract.test_clock);
  const timingTrace = asRecord(receipt.timing_trace);
  const traceCounts = asRecord(timingTrace.phase_value_counts);
  const trust = asRecord(preview?.data_trust);
  const provenance = preview?.semantic_field_provenance ?? {};

  return (
    <section className="border-t border-slate-800 px-3 py-3" aria-label="Execution assumptions">
      <div className="flex items-center gap-2">
        <h2 className="text-sm font-medium text-slate-200">Execution assumptions</h2>
        {preview && (
          <span className="rounded border border-indigo-500/40 bg-indigo-500/10 px-1.5 py-0.5 text-mini text-indigo-300">
            {preview.stage}
          </span>
        )}
      </div>
      <p className="mt-1 text-tiny text-slate-500">
        Stored with the completed run and sealed with its receipt. Compare these values with the intent you configured;
        missing evidence is shown as unavailable, never inferred.
      </p>
      {error && <p className="mt-2 text-tiny text-amber-300">{error}</p>}
      {absent && <p className="mt-2 text-tiny text-slate-500">This run stored no execution preview.</p>}
      {!preview && !error && !absent && <p className="mt-2 text-tiny text-slate-500">Loading stored preview...</p>}
      {Object.keys(temporalContract).length > 0 && (
        <div
          className="mt-3 rounded border border-slate-800 bg-slate-950/40 p-2"
          aria-label="Executed clocks"
          data-testid="temporal-contract-summary"
        >
          <h3 className="text-tiny font-medium text-slate-300">Executed clocks</h3>
          <dl className="mt-1 grid gap-x-3 gap-y-1 text-tiny sm:grid-cols-2">
            <div className="flex justify-between gap-2">
              <dt className="text-slate-500">Source / test</dt>
              <dd className="text-right text-slate-300">
                {readableClock({ timeframe: sourceClock.source_timeframe ?? temporalContract.timeframe })}
                {" → "}
                {readableClock({ timeframe: sourceClock.test_timeframe ?? testClock.bar_size ?? temporalContract.timeframe })}
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-slate-500">Session</dt>
              <dd className="text-right text-slate-300">{temporalSessionSummary(temporalContract, sourceClock)}</dd>
            </div>
            <div className="flex justify-between gap-2 sm:col-span-2">
              <dt className="text-slate-500">Strategy clocks</dt>
              <dd className="text-right text-slate-300">{temporalStrategySummary(temporalContract)}</dd>
            </div>
            <div className="flex justify-between gap-2 sm:col-span-2">
              <dt className="text-slate-500">Execution sources</dt>
              <dd className="text-right text-slate-300">{temporalExecutionSummary(temporalContract)}</dd>
            </div>
          </dl>
        </div>
      )}
      {preview && (
        <>
          <div className="mt-3 overflow-x-auto rounded border border-slate-800">
            <table className="w-full text-left text-tiny">
              <thead className="bg-slate-900 text-slate-500">
                <tr>
                  <th className="px-2 py-1.5 font-medium">Assumption</th>
                  <th className="px-2 py-1.5 font-medium">Stored value</th>
                  <th className="px-2 py-1.5 font-medium">Evidence</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800 text-slate-300">
                {ASSUMPTION_GROUPS.map((group) => (
                  <tr key={group.label}>
                    <td className="px-2 py-1.5 align-top">{group.label}</td>
                    <td className="px-2 py-1.5 align-top font-mono text-slate-200">
                      {group.label === "Commission model"
                        ? groupedFinancialModel(receipt, "fees")
                        : group.label === "Carrying and roll"
                          ? groupedFinancialModel(receipt, "carrying_and_roll")
                          : group.label === "Per-strategy fees"
                            ? perStrategyFees(receipt)
                            : groupedOptions(receipt, group.keys)}
                    </td>
                    <td className="px-2 py-1.5 align-top text-slate-500">
                      {group.label === "Timing family" || group.label === "Order creation bars"
                        ? "Frozen engine options"
                        : "Frozen financial model / engine options"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-3 grid gap-3 md:grid-cols-2">
            <div className="rounded border border-slate-800 bg-slate-950/40 p-2">
              <h3 className="text-tiny font-medium text-slate-300">Data trust</h3>
              <dl className="mt-1 space-y-1 text-tiny">
                <div className="flex justify-between gap-2"><dt className="text-slate-500">PIT status</dt><dd className="text-slate-300">{compact(trust.pit_status)}</dd></div>
                <div className="flex justify-between gap-2"><dt className="text-slate-500">Statement</dt><dd className="text-right text-slate-300">{compact(trust.statement)}</dd></div>
                <div className="flex justify-between gap-2"><dt className="text-slate-500">Manifest digest</dt><dd className="max-w-[70%] truncate font-mono text-slate-300" title={preview.manifest_sha256 ?? undefined}>{compact(preview.manifest_sha256)}</dd></div>
              </dl>
            </div>
            <div className="rounded border border-slate-800 bg-slate-950/40 p-2">
              <h3 className="text-tiny font-medium text-slate-300">Observed timing trace</h3>
              <p className="mt-1 text-tiny text-slate-500">Stored receipt evidence, not a replay.</p>
              <dl className="mt-1 space-y-1 text-tiny">
                <div className="flex justify-between gap-2"><dt className="text-slate-500">Samples</dt><dd className="text-slate-300">{compact(timingTrace.sample_count)}</dd></div>
                <div className="flex justify-between gap-2"><dt className="text-slate-500">Phases</dt><dd className="text-right text-slate-300">{compact(traceCounts)}</dd></div>
              </dl>
            </div>
          </div>
          <div className="mt-3 rounded border border-slate-800 p-2">
            <h3 className="text-tiny font-medium text-slate-300">Semantic provenance</h3>
            <div className="mt-1 grid gap-x-3 gap-y-1 text-tiny sm:grid-cols-2">
              {Object.entries(provenance).map(([field, state]) => (
                <div key={field} className="flex items-center justify-between gap-2">
                  <span className="truncate font-mono text-slate-500" title={field}>{field}</span>
                  <span className={`rounded px-1.5 py-0.5 ${state === "unavailable" ? "bg-slate-800 text-slate-400" : "bg-emerald-500/10 text-emerald-300"}`}>
                    {PROVENANCE_LABELS[state] ?? "Unavailable"}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
