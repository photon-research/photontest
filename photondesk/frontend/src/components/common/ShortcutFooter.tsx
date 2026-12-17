import { useEffect, useState } from "react";
import { checkHealth, type EngineWarmup } from "@/api/client";
import { useShortcutStore, formatKeysForDisplay } from "@/stores/shortcutStore";
import { NAV_LEADER } from "@/constants/navChords";

interface Props {
  onOpenGettingStarted: () => void;
  onOpenShortcuts: () => void;
  showAgent?: boolean;
}

// Curated set of the most useful bindings to surface in the always-visible
// footer. Each entry reads its keys live from shortcutStore so the hints can
// never drift from the actual (rebindable) keybinding.
const FOOTER_HINTS: Array<{ id: string; label: string }> = [
  { id: "palette", label: "Commands" },
  { id: "run", label: "Run" },
  { id: "agent", label: "Agent" },
  { id: "nextTab", label: "Next Tab" },
];

const WARMUP_POLL_MS = 5000;
const RETRY_POLL_MS = 15000;

function Kbd({ keys }: { keys: string }) {
  const display = formatKeysForDisplay(keys);
  if (!display) return null;
  return (
    <kbd className="font-mono text-mini text-slate-400 bg-slate-800 border border-slate-700 px-1 py-px rounded">
      {display}
    </kbd>
  );
}

/**
 * X2: persistent shortcut footer. A slim status bar pinned to the bottom of
 * the app that surfaces the most useful keybindings (live from shortcutStore)
 * plus always-discoverable entry points to Getting Started and the full
 * keyboard cheatsheet — so onboarding affordances are never more than one
 * glance away.
 */
export default function ShortcutFooter({ onOpenGettingStarted, onOpenShortcuts, showAgent = false }: Props) {
  const getKeys = useShortcutStore((s) => s.getKeys);
  // B18: the photontest version of the code the backend runs.
  const [version, setVersion] = useState<string | null>(null);
  // Phase 3: the backend compiles the engine core at startup; say so while it does.
  const [warmup, setWarmup] = useState<EngineWarmup | null>(null);
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const poll = () => {
      checkHealth()
        .then((h) => {
          if (cancelled) return;
          setVersion(h.version);
          setWarmup(h.engine_warmup ?? null);
          if (h.engine_warmup?.state === "running") timer = setTimeout(poll, WARMUP_POLL_MS);
        })
        .catch(() => {
          // A failed call (backend restarting, network blip) never freezes the
          // label: keep asking, more slowly, until the backend answers.
          if (!cancelled) timer = setTimeout(poll, RETRY_POLL_MS);
        });
    };
    poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, []);
  const footerHints = showAgent
    ? FOOTER_HINTS
    : FOOTER_HINTS.filter((hint) => hint.id !== "agent");

  return (
    <footer className="h-6 shrink-0 flex items-center gap-3 px-3 bg-slate-900 border-t border-slate-800 text-tiny text-slate-500 select-none">
      <button
        type="button"
        onClick={onOpenGettingStarted}
        className="flex items-center gap-1 text-slate-400 hover:text-slate-200 cursor-pointer transition-colors"
      >
        <svg viewBox="0 0 16 16" fill="currentColor" className="w-3 h-3">
          <path d="M8 0a8 8 0 100 16A8 8 0 008 0zm.9 12H7.1v-1.8h1.8V12zm0-3.1H7.1c0-2 2-1.9 2-3.2 0-.6-.5-1-1.1-1s-1.1.4-1.1 1.2H5.1C5.1 4.3 6.4 3.4 8 3.4c1.6 0 2.9 1 2.9 2.4 0 1.9-2 1.8-2 3.1z" />
        </svg>
        Getting Started
      </button>
      <span className="text-slate-700">|</span>
      <div className="flex items-center gap-3">
        {footerHints.map((hint) => {
          const keys = getKeys(hint.id);
          if (!keys) return null;
          return (
            <span key={hint.id} className="flex items-center gap-1" title={hint.id === "run" ? "Ctrl+Enter in a script editor, or the Run key anywhere" : undefined}>
              <span>{hint.label}</span>
              {/* One Run everywhere: Ctrl+Enter in an editor and the global key. */}
              {hint.id === "run" && <><Kbd keys="ctrl+enter" /><span>/</span></>}
              <Kbd keys={keys} />
            </span>
          );
        })}
        {/* L7: leader-key chord discoverability. */}
        <span className="flex items-center gap-1" title="Press G then a key (1–9 / R / D / T / H)">
          <span>Go to</span>
          <kbd className="font-mono text-mini text-slate-400 bg-slate-800 border border-slate-700 px-1 py-px rounded">
            {NAV_LEADER.toUpperCase()} …
          </kbd>
        </span>
      </div>
      <div className="flex-1" />
      {/* With the Rust core the compile runs in the background and runs do not wait for it. */}
      {warmup?.state === "running" && !warmup.background && (
        <span role="status" className="text-indigo-300" title="The backend is compiling the backtest engine once (photontest warmup), so runs start fast.">
          Preparing the engine…
        </span>
      )}
      {warmup?.state === "failed" && (
        <span className="text-amber-400" title={warmup.detail ?? undefined}>
          Engine warm-up failed: the first run may be slow
        </span>
      )}
      {version && <span title="photontest version">v{version}</span>}
      <button
        type="button"
        onClick={onOpenShortcuts}
        className="flex items-center gap-1 text-slate-400 hover:text-slate-200 cursor-pointer transition-colors"
      >
        Shortcuts
        <kbd className="font-mono text-mini text-slate-400 bg-slate-800 border border-slate-700 px-1 py-px rounded">
          Shift+?
        </kbd>
      </button>
    </footer>
  );
}
