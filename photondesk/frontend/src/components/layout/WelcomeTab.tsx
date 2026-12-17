/**
 * Getting Started / Welcome landing (X12).
 *
 * Default landing surface. Beyond the orientation copy it offers a "Browse
 * Recent Runs" CTA so a returning user with existing runs can jump straight to
 * the cross-session Recent Runs table (their de-facto home) without hunting in
 * the sidebar. The CTA dispatches the same `photondesk:open-recent-runs` event
 * the activity bar uses — AppShell owns the FlexLayout ref and opens the tab.
 */
import { NEW_RTS_EVENT } from "@/templates/rtsTemplate";

export default function WelcomeTab() {
  const openRecentRuns = () => {
    window.dispatchEvent(new CustomEvent("photondesk:open-recent-runs"));
  };
  const newScript = () => window.dispatchEvent(new CustomEvent(NEW_RTS_EVENT));
  const openLibrary = () => {
    window.dispatchEvent(new CustomEvent("photondesk:switch-sidebar", { detail: { mode: "library" } }));
  };

  return (
    <div className="h-full flex items-center justify-center p-8">
      <div className="max-w-2xl w-full rounded-2xl border border-slate-800 bg-slate-950/80 p-8 shadow-2xl shadow-black/20">
        <div className="mb-6">
          <div className="text-tiny uppercase tracking-[0.24em] text-indigo-400 mb-3">
            Research Workspace
          </div>
          <h1 className="text-3xl font-semibold text-slate-100">
            PhotonDesk
          </h1>
          <p className="mt-3 text-sm leading-6 text-slate-400">
            Write an RTS script, test it, inspect the results, and iterate.
            After <code className="text-slate-300">photontest quickstart</code>, a fresh install opens its Classic ETF Portfolio on real daily ETF prices: press Ctrl+Enter to run it. Without those prices it opens a starter script on a small synthetic dataset, not real prices. Both are saved in your scripts folder. Point a script at your own data, or set default data in Settings for scripts without their own. Existing workspaces reopen their saved scripts, tabs, and layouts automatically.
          </p>
        </div>

        <div className="grid gap-3 sm:grid-cols-3">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="text-sm font-medium text-slate-200">1. Edit</div>
            <p className="mt-2 text-xs leading-5 text-slate-500">
              Adjust data, dates, and one or more strategies in guided or source-oriented form.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="text-sm font-medium text-slate-200">2. Run</div>
            <p className="mt-2 text-xs leading-5 text-slate-500">
              Test the script and keep every run in its history.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="text-sm font-medium text-slate-200">3. Compare</div>
            <p className="mt-2 text-xs leading-5 text-slate-500">
              Compare metrics, equity curves, trades, and sweeps as you refine the idea.
            </p>
          </div>
        </div>

        <div className="mt-6 flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={newScript}
            className="rounded-lg bg-indigo-500 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-400 cursor-pointer"
          >
            New script
          </button>
          <button
            type="button"
            onClick={openLibrary}
            className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-300 hover:border-slate-500 hover:text-white cursor-pointer"
          >
            Add scripts folder
          </button>
          <button
            type="button"
            onClick={openRecentRuns}
            className="rounded-lg border border-indigo-500/60 bg-indigo-500/10 px-3 py-1.5 text-xs font-medium text-indigo-200 hover:border-indigo-400 hover:bg-indigo-500/20 hover:text-white cursor-pointer"
          >
            Browse Recent Runs
          </button>
          <span className="text-xs text-slate-500">
            Jump to every run across your sessions — search, filter, sort, and compare.
          </span>
        </div>

        <div className="mt-6 flex flex-wrap gap-2 text-xs text-slate-500">
          <span className="rounded-full border border-slate-800 px-3 py-1">RTS examples in the Library</span>
          <span className="rounded-full border border-slate-800 px-3 py-1">Ctrl+K command palette</span>
          <span className="rounded-full border border-slate-800 px-3 py-1">Alt+1..4 workspaces</span>
          <span className="rounded-full border border-slate-800 px-3 py-1">Use the sidebar to open data and live tabs</span>
        </div>
      </div>
    </div>
  );
}
