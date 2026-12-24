/** "just now", "5m ago", "12h ago", "3d ago", then the date. */
export function relativeTime(iso: string, now: number = Date.now()): string {
  const then = new Date(iso).getTime();
  if (!Number.isFinite(then)) return "";
  const mins = Math.floor((now - then) / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  const days = Math.floor(hrs / 24);
  if (days < 30) return `${days}d ago`;
  return new Date(iso).toLocaleDateString();
}

/** A length of time to expect: "about 40 seconds", "about 3 minutes". */
export function aboutTime(ms: number): string {
  const seconds = Math.max(Math.round(ms / 1000), 1);
  const [n, unit] = seconds < 90 ? [seconds, "second"] : [Math.round(seconds / 60), "minute"];
  return `about ${n} ${unit}${n === 1 ? "" : "s"}`;
}
