// The results view in the address bar (G5, G3, G4): `session`, `run`, `tab`,
// `baseline`, `period` and `view`, so a link opens the same screen. Written with
// history.replaceState: switching runs or tabs adds no history entries.
// Writing replaces the whole query: once a run is on screen, a link the page
// was opened with (for example a live digest link) no longer describes it.

export interface UrlView {
  session: string | null;
  run: string | null;
  tab: string | null;
  baseline: string | null;
  /** The results period: "3y", "1y", "ytd" or "2021-01-04..2022-06-30" (absent: the whole run). */
  period?: string | null;
  /** The breakdown view: "long", "short", "group:X", "strategy:X", "residual" (absent: the portfolio). */
  view?: string | null;
}

const KEYS = ["session", "run", "tab", "baseline", "period", "view"] as const;

export function readUrlView(search: string = window.location.search): UrlView {
  const params = new URLSearchParams(search);
  const get = (key: string) => params.get(key) || null;
  return { session: get("session"), run: get("run"), tab: get("tab"), baseline: get("baseline"), period: get("period"), view: get("view") };
}

export function writeUrlView(view: UrlView): void {
  const url = new URL(window.location.href);
  url.search = "";
  for (const key of KEYS) {
    const value = view[key];
    if (value) url.searchParams.set(key, value);
  }
  if (url.href !== window.location.href) {
    window.history.replaceState(window.history.state, "", url);
  }
}
