import { useEffect, useRef } from "react";
import { TriangleAlert, XCircle } from "lucide-react";
import type { RunLogEntry } from "@/types/run";

interface Props {
  logs: RunLogEntry[];
  /**
   * L10: the live/persisted log buffer is capped at 500 lines (both client and
   * backend). When that cap was exceeded, surface a footer so the user knows the
   * console is showing only the first 500 lines rather than silently dropping.
   */
  truncated?: boolean;
}

function formatTime(ts: number): string {
  const d = new Date(ts);
  return d.toLocaleTimeString("en-GB", { hour12: false });
}

/**
 * FF6(c): internal framework warnings (websocket/event-loop plumbing such as
 * "ws_handler") leak in from the Python `warnings` machinery but are not
 * actionable for the user. Drop them from the user-facing console; genuine
 * strategy/data warnings (and all errors) pass through untouched.
 */
const INTERNAL_WARNING_PATTERNS = [/ws_handler/i];

function isInternalFrameworkLog(entry: RunLogEntry): boolean {
  if (entry.level !== "warning") return false;
  return INTERNAL_WARNING_PATTERNS.some((re) => re.test(entry.message));
}

// Absolute local paths (POSIX or Windows) with at least one folder; not URLs.
const LOCAL_PATH = /(?<![\w:/.\\])(?:[A-Za-z]:\\|\/)(?:[^\s/\\:'"]+[/\\])+([^\s/\\:'",;)]+)/g;

/** The console shows file names, not local folder paths (full text on hover). */
export function shortenLocalPaths(message: string): string {
  return message.replace(LOCAL_PATH, "$1");
}

const levelStyle: Record<string, string> = {
  info: "text-slate-400",
  warning: "text-amber-400",
  error: "text-red-400",
};

// L6 — level marker as a lucide icon (fixed-width slot to keep the mono console
// aligned). `info` has no marker; the slot keeps subsequent text aligned.
function LevelMarker({ level }: { level: string }) {
  return (
    <span className="inline-flex w-3 justify-center align-middle" aria-label={level}>
      {level === "warning" && <TriangleAlert size={11} aria-hidden="true" />}
      {level === "error" && <XCircle size={11} aria-hidden="true" />}
    </span>
  );
}

export default function RunLogConsole({ logs, truncated = false }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const autoScrollRef = useRef(true);

  const handleScroll = () => {
    const el = containerRef.current;
    if (!el) return;
    autoScrollRef.current = el.scrollTop + el.clientHeight >= el.scrollHeight - 4;
  };

  // FF6(c): hide internal framework warnings from the user-facing console.
  const visibleLogs = logs.filter((entry) => !isInternalFrameworkLog(entry));

  useEffect(() => {
    const el = containerRef.current;
    if (el && autoScrollRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [visibleLogs.length]);

  if (visibleLogs.length === 0) return null;

  return (
    <div
      ref={containerRef}
      onScroll={handleScroll}
      className="max-h-[200px] overflow-y-auto border-b border-slate-800 bg-slate-950 px-3 py-1"
    >
      {visibleLogs.map((entry, i) => {
        const isTraceback = entry.type === "error" && entry.message.includes("\n");
        return (
          <div
            key={i}
            className={`font-mono text-mini leading-4 ${levelStyle[entry.level] ?? "text-slate-400"}`}
            title={shortenLocalPaths(entry.message) !== entry.message ? entry.message : undefined}
          >
            {isTraceback ? (
              <pre className="whitespace-pre-wrap break-all">{shortenLocalPaths(entry.message)}</pre>
            ) : (
              <>
                <span className="text-slate-500">{formatTime(entry.ts)}</span>
                {" "}
                <LevelMarker level={entry.level} />
                {" "}
                {shortenLocalPaths(entry.message)}
              </>
            )}
          </div>
        );
      })}
      {truncated && (
        <div className="font-mono text-mini leading-4 text-slate-500 italic">
          <TriangleAlert size={11} aria-hidden="true" className="inline align-middle" />
          {" "}
          Log truncated — showing first {visibleLogs.length} lines.
        </div>
      )}
    </div>
  );
}
