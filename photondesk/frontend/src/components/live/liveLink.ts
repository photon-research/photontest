// The daily digest's GUI link: ?view=live&deployment=ID&tab=account&date=YYYY-MM-DD.
// Only this small allowed set is read; a link never carries a token.

/** Deployment view tabs a link may name (DeploymentDetail's TABS). */
export const LINK_TABS: Record<string, string> = {
  today: "Today",
  positions: "Positions",
  problems: "Problems",
  log: "Log",
  // Links of older messages: where each view is now (these three are in Today's Details).
  reconciliation: "Today",
  "paper-results": "Today",
  sleeves: "Today",
  account: "Positions",
  status: "Problems",
  faults: "Problems",
  "audit-log": "Log",
};

const SAFE_ID = /^[A-Za-z0-9._:-]+$/;

export function isCalendarDate(value: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const day = new Date(`${value}T00:00:00Z`);
  return !Number.isNaN(day.getTime()) && day.toISOString().slice(0, 10) === value;
}

export type LiveLink =
  | { deploymentId: string; tab: string | null; date: string | null }
  | { error: string };

/** null when the query does not ask for the live view. */
export function parseLiveLink(search: string): LiveLink | null {
  const params = new URLSearchParams(search);
  if (params.get("view") !== "live") return null;
  const deploymentId = params.get("deployment");
  const tabSlug = params.get("tab");
  const date = params.get("date");
  if (!deploymentId || !SAFE_ID.test(deploymentId) || deploymentId === "." || deploymentId === "..") {
    return { error: "The link does not name a valid deployment." };
  }
  if (tabSlug !== null && !(tabSlug in LINK_TABS)) {
    return { error: `The link names an unknown deployment view "${tabSlug}".` };
  }
  if (date !== null && !isCalendarDate(date)) {
    return { error: `The link's date "${date}" is not a calendar day (YYYY-MM-DD).` };
  }
  return {
    deploymentId,
    tab: tabSlug !== null ? LINK_TABS[tabSlug] : date !== null ? "Positions" : null,
    date,
  };
}
