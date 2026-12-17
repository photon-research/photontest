import { useState, useEffect, useRef } from "react";
import { getExpressionReference, type ExpressionReferenceData, type ExpressionVariable } from "@/api/expressions";

interface Props {
  visible: boolean;
  /**
   * X3: when provided, every token (variable / function / indicator) and the
   * "Common patterns" snippets become click-to-insert. The handler receives the
   * insertable text and drops it into the focused editor, returning false when
   * there was no editor to insert into (the panel then nudges the user). When
   * omitted the panel stays read-only (its original behavior).
   */
  onInsert?: (text: string) => boolean | void;
}

/** Ready-made expression snippets keyed by what a beginner is trying to express. */
const COMMON_PATTERNS: { label: string; insert: string; description: string }[] = [
  { label: "Cross(C, MA(50))", insert: "Cross(C, MA(50))", description: "Price crosses above its 50-bar MA" },
  { label: "Cross(MA(50), MA(200))", insert: "Cross(MA(50), MA(200))", description: "Golden cross (50 over 200)" },
  { label: "RSI(14) < 30", insert: "RSI(14) < 30", description: "RSI oversold (mean-reversion entry)" },
  { label: "C > Highest(H, 20)", insert: "C > Highest(H, 20)", description: "20-bar high breakout" },
  { label: "bars_held >= 10", insert: "bars_held >= 10", description: "Time-based exit after 10 bars" },
  { label: "C < C - 2 * ATR(14)", insert: "C - 2 * ATR(14)", description: "ATR trailing-stop level" },
];

export default function ExpressionReference({ visible, onInsert }: Props) {
  const [data, setData] = useState<ExpressionReferenceData | null>(null);
  const [loading, setLoading] = useState(false);
  const [noTargetHint, setNoTargetHint] = useState(false);
  const fetched = useRef(false);

  const handleInsert = (text: string) => {
    const ok = onInsert?.(text);
    // void/undefined return means "inserted" (test fakes); only an explicit
    // false (no focused editor) shows the nudge.
    setNoTargetHint(ok === false);
  };

  useEffect(() => {
    if (visible && !fetched.current) {
      fetched.current = true;
      setLoading(true);
      getExpressionReference()
        .then(setData)
        .catch(() => {})
        .finally(() => setLoading(false));
    }
  }, [visible]);

  if (!visible) return null;

  if (loading) {
    return (
      <div className="px-3 py-2 text-mini text-slate-500 animate-pulse">
        Loading expression reference...
      </div>
    );
  }

  if (!data) return null;

  const grouped = data.variables.reduce<Record<string, ExpressionVariable[]>>((acc, v) => {
    (acc[v.category] ??= []).push(v);
    return acc;
  }, {});

  const insertable = !!onInsert;

  // A token renders as a button (click-to-insert) when onInsert is wired,
  // otherwise as the original read-only span.
  const Token = ({
    children,
    insert,
    title,
    className,
  }: {
    children: React.ReactNode;
    insert: string;
    title?: string;
    className: string;
  }) =>
    insertable ? (
      <button
        type="button"
        title={title ? `${title} — click to insert` : "Click to insert"}
        onClick={() => handleInsert(insert)}
        className={`${className} cursor-pointer hover:ring-1 hover:ring-indigo-400/70`}
      >
        {children}
      </button>
    ) : (
      <span title={title} className={`${className} cursor-default`}>
        {children}
      </span>
    );

  return (
    <div className="border-t border-slate-800 bg-slate-900/30 px-3 py-2 overflow-y-auto max-h-[300px] space-y-3">
      {insertable && (
        <div className={`text-micro italic ${noTargetHint ? "text-amber-400" : "text-slate-500"}`}>
          {noTargetHint
            ? "Click into an expression or source editor first, then pick a token."
            : "Click any token to insert it into the focused editor."}
        </div>
      )}

      {/* Common patterns (insert-only) */}
      {insertable && (
        <div>
          <h4 className="text-mini font-semibold text-slate-400 mb-1">Common patterns</h4>
          <div className="flex flex-wrap gap-1">
            {COMMON_PATTERNS.map((p) => (
              <button
                key={p.label}
                type="button"
                title={`${p.description} — click to insert`}
                onClick={() => handleInsert(p.insert)}
                className="px-1.5 py-0.5 bg-slate-800 rounded text-mini text-emerald-300 font-mono cursor-pointer hover:ring-1 hover:ring-emerald-400/70"
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Variables */}
      <div>
        <h4 className="text-mini font-semibold text-slate-400 mb-1">Variables</h4>
        {Object.entries(grouped).map(([category, vars]) => (
          <div key={category} className="mb-1">
            <div className="text-micro text-slate-500 uppercase tracking-wider mb-0.5">{category}</div>
            <div className="flex flex-wrap gap-1">
              {(vars ?? []).map((v) => (
                <Token
                  key={v.name}
                  insert={v.name}
                  title={v.description}
                  className="px-1.5 py-0.5 bg-slate-800 rounded text-mini text-indigo-300 font-mono"
                >
                  {v.name}
                </Token>
              ))}
            </div>
          </div>
        ))}
      </div>

      {/* Functions */}
      <div>
        <h4 className="text-mini font-semibold text-slate-400 mb-1">Functions</h4>
        <div className="space-y-0.5">
          {data.functions.map((f) => (
            <Token
              key={f.name}
              insert={`${f.name}()`}
              title={f.description}
              className="flex items-baseline gap-1 text-mini rounded px-0.5"
            >
              <span className="font-mono text-indigo-300">{f.name}</span>
              <span className="text-slate-500">{f.args}</span>
              <span className="text-slate-500 text-micro">— {f.description}</span>
            </Token>
          ))}
        </div>
      </div>

      {/* Indicators */}
      <div>
        <h4 className="text-mini font-semibold text-slate-400 mb-1">Indicators</h4>
        <div className="space-y-0.5">
          {data.indicators.map((ind) => (
            <Token
              key={ind.pattern}
              insert={ind.example}
              title={ind.description}
              className="flex items-baseline gap-1 text-mini rounded px-0.5"
            >
              <span className="font-mono text-indigo-300">{ind.pattern}</span>
              <span className="text-slate-500 font-mono">{ind.example}</span>
              <span className="text-slate-500 text-micro">— {ind.description}</span>
            </Token>
          ))}
        </div>
      </div>

      {/* Operators */}
      <div>
        <h4 className="text-mini font-semibold text-slate-400 mb-1">Operators</h4>
        <div className="flex flex-wrap gap-1">
          {data.operators.map((op) => (
            <Token
              key={op}
              insert={op}
              className="px-1 py-0.5 bg-slate-800 rounded text-mini text-slate-300 font-mono"
            >
              {op}
            </Token>
          ))}
        </div>
      </div>
    </div>
  );
}
