import { useMemo, useState } from "react";
import { Search, Sparkles, Database } from "lucide-react";
import { TEMPLATE_CATALOG } from "@/templates/catalog";
import type { BuiltInTemplate, BuiltInTemplateComplexity } from "@/templates/types";
import { EmptyState } from "@/components/common/Loading";

interface Props {
  /** Create a session from the selected template (by id). */
  onUseTemplate: (templateId: string) => void;
}

// Complexity → badge styling. Kept token-light (semantic slate/indigo) so it
// reads correctly in both themes without a per-theme branch.
const COMPLEXITY_STYLE: Record<BuiltInTemplateComplexity, string> = {
  starter: "border-emerald-500/40 text-emerald-300",
  intermediate: "border-sky-500/40 text-sky-300",
  advanced: "border-amber-500/40 text-amber-300",
};

function TemplateCard({
  template,
  onUse,
}: {
  template: BuiltInTemplate;
  onUse: () => void;
}) {
  const strategyCount = template.session.portfolio_config.strategies.length;
  return (
    <div
      data-testid="template-card"
      className="flex flex-col rounded-xl border border-slate-800 bg-slate-900/60 p-4 transition-colors hover:border-slate-700"
    >
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <span className="text-sm font-medium text-slate-100">{template.title}</span>
          {template.recommended && (
            <span className="inline-flex items-center gap-0.5 rounded border border-indigo-500/40 px-1 text-micro font-semibold uppercase tracking-wide text-indigo-300">
              <Sparkles size={9} aria-hidden="true" />
              recommended
            </span>
          )}
        </div>
        <span
          className={`shrink-0 rounded border px-1.5 text-micro font-semibold uppercase tracking-wide capitalize ${COMPLEXITY_STYLE[template.complexity]}`}
        >
          {template.complexity}
        </span>
      </div>

      <p className="mt-1.5 text-tiny leading-relaxed text-slate-400">
        {template.description}
      </p>

      <div className="mt-3 flex flex-wrap items-center gap-1.5">
        {template.tags.map((tag) => (
          <span
            key={tag}
            className="rounded-full bg-slate-800/80 px-2 py-0.5 text-micro text-slate-400"
          >
            {tag}
          </span>
        ))}
      </div>

      <div className="mt-3 flex items-center justify-between gap-2 border-t border-slate-800 pt-3">
        <div className="flex items-center gap-2 text-mini text-slate-500">
          <span className="inline-flex items-center gap-1">
            <Database size={10} aria-hidden="true" />
            <span className="font-mono">{template.data_source}</span>
          </span>
          <span>·</span>
          <span>
            {strategyCount} {strategyCount === 1 ? "strategy" : "strategies"}
          </span>
          <span>·</span>
          <span className="capitalize">{template.instrument_scope}</span>
        </div>
        <button
          type="button"
          onClick={onUse}
          className="shrink-0 rounded border border-indigo-500/50 px-3 py-1 text-tiny font-medium text-indigo-200 hover:border-indigo-400 hover:bg-indigo-500/10 cursor-pointer"
        >
          Use
        </button>
      </div>
    </div>
  );
}

/**
 * X4: a browsable gallery of the built-in strategy templates. Before this,
 * templates were only reachable as a flat list inside the New-Portfolio menu /
 * command palette — discoverable but not browsable. The gallery surfaces each
 * template's description, style tags, complexity, data source, and strategy
 * count as a card, with a search box, so a beginner can pick a worked example
 * (momentum, mean-reversion, RSI, ATR breakout) and open it in one click.
 */
export default function TemplateGallery({ onUseTemplate }: Props) {
  const [query, setQuery] = useState("");

  // Substring match on title + tags (case-insensitive). A subsequence fuzzy
  // matcher over a small catalog matches almost everything (e.g. "atr" is a
  // subsequence of "starter"), which makes a gallery search feel broken;
  // substring keeps results tight and intuitive for browsing.
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (q.length === 0) return TEMPLATE_CATALOG;
    return TEMPLATE_CATALOG.filter((t) => {
      const haystack = [t.title, ...t.tags].join(" ").toLowerCase();
      return haystack.includes(q);
    });
  }, [query]);

  return (
    <div className="flex h-full flex-col bg-slate-950/40">
      <div className="border-b border-slate-800 px-5 py-4">
        <h1 className="text-base font-semibold text-slate-100">Template Gallery</h1>
        <p className="mt-1 text-tiny text-slate-500">
          Worked strategy examples to start from. Pick one to open it as a new,
          runnable portfolio test, then edit and iterate.
        </p>
        <div className="relative mt-3 max-w-sm">
          <Search
            size={13}
            aria-hidden="true"
            className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-slate-500"
          />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search templates…"
            aria-label="Search templates"
            className="w-full rounded-lg border border-slate-800 bg-slate-900/70 py-1.5 pl-8 pr-3 text-cozy text-slate-200 placeholder:text-slate-500 focus:border-indigo-500/60 focus:outline-none"
          />
        </div>
      </div>

      <div className="flex-1 overflow-auto p-5">
        {filtered.length === 0 ? (
          <EmptyState
            title="No matching templates"
            description="Try a different search term, or clear the search to see every built-in example."
            action={{ label: "Clear search", onClick: () => setQuery("") }}
          />
        ) : (
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
            {filtered.map((template) => (
              <TemplateCard
                key={template.id}
                template={template}
                onUse={() => onUseTemplate(template.id)}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
