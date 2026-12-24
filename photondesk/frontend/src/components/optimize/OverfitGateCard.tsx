import type { OverfitResult } from "@/types/optimize";
import { fixed } from "@/utils/metricFormat";

interface Props {
  overfit: OverfitResult | null;
}

// Badge tone for the Deflated Sharpe Ratio (§4.e): high DSR survives the
// multiple-testing deflation, so green ≥ 0.9, amber in the middle, red below.
function dsrTone(dsr: number | null): string {
  if (dsr === null) return "neutral";
  if (dsr >= 0.9) return "green";
  if (dsr >= 0.5) return "amber";
  return "red";
}

// Probability of Backtest Overfitting (§4.e): LOW is good, so green ≤ 0.1,
// red ≥ 0.5, amber in between.
function pboTone(pbo: number | null): string {
  if (pbo === null) return "neutral";
  if (pbo <= 0.1) return "green";
  if (pbo >= 0.5) return "red";
  return "amber";
}

const TONE_CLASS: Record<string, string> = {
  green: "bg-green-500/15 text-green-400 border-green-500/30",
  amber: "bg-amber-500/15 text-amber-400 border-amber-500/30",
  red: "bg-red-500/15 text-red-400 border-red-500/30",
  neutral: "bg-slate-700/30 text-slate-400 border-slate-700",
};

// The core gate (overfitting_gate.py::_verdict) emits exactly three verdicts:
// "robust" (passes), "suspect" (did NOT validate — catch-all), "overfit" (fails
// hard). Only "robust" is reassuring; "suspect" and "overfit" are warnings and
// MUST NOT fall through to the benign neutral/grey treatment. `borderline`/
// `fragile` are kept as defensive aliases in case the backend renames.
const VERDICT_TONE: Record<string, string> = {
  robust: "green",
  borderline: "amber",
  suspect: "amber",
  fragile: "red",
  overfit: "red",
};

// Plain-English reading of the gate verdict (§4.e). Falls back to an explicit
// CAUTION line (not a benign "result computed" message) for any unknown verdict,
// so a not-robust verdict can never read as reassuring.
const VERDICT_TEXT: Record<string, string> = {
  robust: "Survives multiple-testing deflation. OOS performance is unlikely to be a selection artifact.",
  borderline: "Marginal. The edge partly survives deflation but is sensitive to the number of trials.",
  suspect:
    "Caution: not validated as robust. The best trial did not survive multiple-testing deflation — treat the result as unreliable.",
  fragile: "Likely overfit. The best trial does not survive multiple-testing deflation.",
  overfit:
    "Warning: likely overfit. The best trial did not survive multiple-testing deflation — do not trust this result out-of-sample.",
};

// Color of the verdict line follows the verdict tone, so a warning verdict reads
// as a warning rather than benign body text.
const TEXT_TONE_CLASS: Record<string, string> = {
  green: "text-slate-500",
  amber: "text-amber-400",
  red: "text-red-400",
  neutral: "text-amber-400",
};

function fmtNum(v: number | null): string {
  return v === null || v === undefined ? "—" : fixed(v, 2);
}

function fmtP(v: number | null): string {
  return v === null || v === undefined ? "—" : fixed(v, 3);
}

function Badge({ label, value, tone, title }: { label: string; value: string; tone: string; title?: string }) {
  return (
    <div
      className={`flex flex-col items-center rounded-md border px-3 py-1.5 ${TONE_CLASS[tone] ?? TONE_CLASS.neutral}`}
      title={title}
    >
      <span className="text-micro uppercase tracking-wide opacity-80">{label}</span>
      <span className="text-tiny font-semibold tabular-nums">{value}</span>
    </div>
  );
}

/**
 * Overfitting-gate verdict card (§4.e): DSR / PBO badges (color-coded by
 * robustness thresholds), Reality-Check / SPA p-values, and a plain-English
 * verdict line. Renders nothing when no gate result is present.
 */
export default function OverfitGateCard({ overfit }: Props) {
  if (!overfit) return null;

  const verdict = (overfit.verdict ?? "").toLowerCase();
  const isOos = overfit.scope === "oos";
  // Default to a warning, never a benign neutral: an unrecognized verdict is one
  // we cannot confirm is robust, so it should read as caution, not reassurance.
  const verdictTone = isOos ? (VERDICT_TONE[verdict] ?? "amber") : "amber";
  const verdictText = isOos
    ? (VERDICT_TEXT[verdict] ??
      "Caution: this gate result was not recognized as robust — treat the result as unvalidated.")
    : "In-sample diagnostic only. It adjusts for the search but does not validate performance out-of-sample.";

  return (
    <div className="border border-slate-800 rounded-lg p-3 bg-slate-900/50" data-testid="overfit-gate-card">
      <div className="flex items-center justify-between mb-2">
        <h4 className="text-tiny font-semibold text-slate-300">
          Overfitting Gate <span className="font-normal text-slate-500">({isOos ? "OOS" : "in-sample diagnostic"})</span>
        </h4>
        <span
          className={`text-mini font-semibold px-2 py-0.5 rounded-full border ${TONE_CLASS[verdictTone] ?? TONE_CLASS.neutral}`}
          data-testid="overfit-verdict"
        >
          {overfit.verdict ?? "—"}
        </span>
      </div>
      <div className="flex flex-wrap gap-2 mb-2">
        <Badge label="DSR" value={fmtNum(overfit.dsr)} tone={dsrTone(overfit.dsr)} title="Deflated Sharpe Ratio (≥0.9 robust)" />
        <Badge label="PBO" value={fmtNum(overfit.pbo)} tone={pboTone(overfit.pbo)} title="Probability of Backtest Overfitting (≤0.1 robust)" />
        <Badge label="RC p" value={fmtP(overfit.reality_check_p)} tone="neutral" title="White's Reality Check p-value" />
        <Badge label="SPA p" value={fmtP(overfit.spa_p)} tone="neutral" title="Hansen's SPA p-value" />
      </div>
      <p
        className={`text-mini ${TEXT_TONE_CLASS[verdictTone] ?? TEXT_TONE_CLASS.neutral}`}
        data-testid="overfit-verdict-text"
      >
        {verdictText}
      </p>
    </div>
  );
}
