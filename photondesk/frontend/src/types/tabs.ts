export const TAB_TYPES = {
  SESSION: "session",
  COMPARE: "compare",
  DATA_EXPLORER: "data-explorer",
  WELCOME: "welcome",
  LIVE_DASHBOARD: "live-dashboard",
  SWEEP_RESULTS: "sweep-results",
  OPTIMIZE: "optimize",
  RECENT_RUNS: "recent-runs",
  TEMPLATE_GALLERY: "template-gallery",
  RECONCILIATION: "reconciliation",
  EVENING: "evening",
} as const;

export type TabType = (typeof TAB_TYPES)[keyof typeof TAB_TYPES];

export interface TabConfig {
  type: TabType;
  id: string;
  name: string;
  sessionId?: string;
  sweepId?: string;
  optimizationId?: string;
}
