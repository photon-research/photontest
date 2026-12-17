// frontend/src/components/common/Loading.tsx
//
// Shared loading + empty-state primitives (X21). Before this module, every
// panel hand-rolled its own "Loading…" text and ad-hoc empty placeholders, so
// the look was inconsistent (different copy, no skeletons, dead-end voids).
// These three primitives standardize the three states:
//   - <Skeleton> / <SkeletonList>  — content-shaped shimmer while data loads
//   - <Spinner>                    — inline activity indicator for actions/runs
//   - <EmptyState>                 — a non-dead-end "nothing here yet" panel
//
// All are theme-agnostic (slate utilities matched to the existing dark/light
// token surfaces) and accessible (role="status" / aria-label on activity,
// aria-hidden on purely decorative shimmer).

import type { ReactNode } from "react";
import { Loader2 } from "lucide-react";

interface SkeletonProps {
  /** Width in px (number) or any CSS length (string). */
  width?: number | string;
  /** Height in px (number) or any CSS length (string). */
  height?: number | string;
  className?: string;
  "data-testid"?: string;
}

function toCssLength(v: number | string | undefined): string | undefined {
  if (v === undefined) return undefined;
  return typeof v === "number" ? `${v}px` : v;
}

/**
 * A single shimmering placeholder block. Purely decorative (aria-hidden) — wrap
 * groups of skeletons in a role="status" region (see SkeletonList) so assistive
 * tech announces "loading" exactly once.
 */
export function Skeleton({ width, height, className = "", ...rest }: SkeletonProps) {
  return (
    <div
      aria-hidden="true"
      data-testid={rest["data-testid"]}
      className={`animate-pulse rounded bg-slate-700/40 ${className}`}
      style={{ width: toCssLength(width), height: toCssLength(height ?? 10) }}
    />
  );
}

interface SkeletonListProps {
  /** Number of placeholder rows. */
  rows?: number;
  className?: string;
  "data-testid"?: string;
}

/**
 * A vertical stack of skeleton rows for list/table loading states. Announces
 * itself as a single loading status region.
 */
export function SkeletonList({ rows = 5, className = "", ...rest }: SkeletonListProps) {
  return (
    <div
      role="status"
      aria-label="Loading"
      data-testid={rest["data-testid"]}
      className={`flex flex-col gap-2 ${className}`}
    >
      {Array.from({ length: rows }).map((_, i) => (
        <Skeleton key={i} height={12} className="w-full" />
      ))}
    </div>
  );
}

interface SpinnerProps {
  /** Visible + accessible label. Defaults to "Loading" (accessible only). */
  label?: string;
  /** Icon size in px. */
  size?: number;
  className?: string;
}

/**
 * Inline activity spinner for in-flight actions (running a backtest, sending an
 * agent turn, scanning data). When `label` is given it is shown next to the
 * spinner; otherwise the spinner is announced via aria-label only.
 */
export function Spinner({ label, size = 14, className = "" }: SpinnerProps) {
  return (
    <span
      role="status"
      aria-label={label ?? "Loading"}
      className={`inline-flex items-center gap-2 text-tiny text-slate-400 ${className}`}
    >
      <Loader2 size={size} className="animate-spin text-slate-500" />
      {label && <span>{label}</span>}
    </span>
  );
}

interface EmptyStateAction {
  label: string;
  onClick: () => void;
}

interface EmptyStateProps {
  /** Optional decorative icon (e.g. a lucide icon element). */
  icon?: ReactNode;
  title: string;
  description?: string;
  /** Optional primary call-to-action so the empty state is never a dead end. */
  action?: EmptyStateAction;
  /** Extra content rendered below the action (e.g. example chips). */
  children?: ReactNode;
  className?: string;
}

/**
 * A centered "nothing here yet" panel with a title, optional description, and an
 * optional call-to-action — turning empty voids into onboarding affordances.
 */
export function EmptyState({
  icon,
  title,
  description,
  action,
  children,
  className = "",
}: EmptyStateProps) {
  return (
    <div
      data-testid="empty-state"
      className={`flex h-full flex-col items-center justify-center gap-2 px-6 py-8 text-center ${className}`}
    >
      {icon && <div className="text-slate-500">{icon}</div>}
      <div className="text-cozy font-medium text-slate-300">{title}</div>
      {description && (
        <div className="max-w-[260px] text-tiny leading-relaxed text-slate-500">
          {description}
        </div>
      )}
      {action && (
        <button
          type="button"
          onClick={action.onClick}
          className="mt-1 rounded border border-slate-700 px-3 py-1 text-tiny font-medium text-slate-300 hover:border-indigo-500/70 hover:text-white cursor-pointer"
        >
          {action.label}
        </button>
      )}
      {children}
    </div>
  );
}
