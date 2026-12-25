import { lazy, Suspense } from "react";
import type { TabNode } from "flexlayout-react";
import { TAB_TYPES } from "@/types/tabs";
import WelcomeTab from "@/components/layout/WelcomeTab";
import ErrorBoundary from "@/components/common/ErrorBoundary";

// Keep the application shell and Welcome surface independent from the editor
// graph. SessionTab is central once opened, but its CodeMirror dependencies
// should not delay an empty workspace's first render.
const SessionTab = lazy(() => import("@/components/session/SessionTab"));
const CompareTab = lazy(() => import("@/components/compare/CompareTab"));
const DataExplorerTab = lazy(() => import("@/components/data/DataExplorerTab"));
const LiveDashboard = lazy(() => import("@/components/live/LiveDashboard"));
const SweepResultsTab = lazy(() => import("@/components/sweep/SweepResultsTab"));
const OptimizeTab = lazy(() => import("@/components/optimize/OptimizeTab"));
const TemplateGallery = lazy(() => import("@/components/templates/TemplateGallery"));
const EveningPage = lazy(() => import("@/components/settings/EveningPage"));
const ReconciliationArtifactPanel = lazy(() => import("@/components/results/ReconciliationArtifactPanel"));

function TabLoading() {
  return (
    <div className="h-full flex items-center justify-center text-tiny text-slate-500">
      Loading…
    </div>
  );
}

export default function TabContent({ node }: { node: TabNode }) {
  const type = node.getConfig()?.type ?? node.getComponent();
  const name = node.getName();

  return (
    <ErrorBoundary fallbackLabel={name}>
      <Suspense fallback={<TabLoading />}>
        {renderTab(type, node)}
      </Suspense>
    </ErrorBoundary>
  );
}

function renderTab(type: string | undefined, node: TabNode) {
  switch (type) {
    case TAB_TYPES.SESSION:
      return (
        <SessionTab
          sessionId={node.getConfig()?.sessionId ?? ""}
          name={node.getName()}
        />
      );
    case TAB_TYPES.COMPARE:
      return <CompareTab initialSessionId={node.getConfig()?.sessionId} />;
    case TAB_TYPES.DATA_EXPLORER:
      return <DataExplorerTab />;
    case TAB_TYPES.LIVE_DASHBOARD:
      return <LiveDashboard />;
    case TAB_TYPES.RECENT_RUNS:
      // Persisted Recent Runs tabs open the merged Compare surface.
      return <CompareTab />;
    case TAB_TYPES.EVENING:
      return <EveningPage />;
    case TAB_TYPES.RECONCILIATION:
      return <div className="h-full overflow-y-auto"><ReconciliationArtifactPanel /></div>;
    case TAB_TYPES.TEMPLATE_GALLERY:
      return (
        <TemplateGallery
          onUseTemplate={(templateId) => {
            window.dispatchEvent(
              new CustomEvent("photondesk:create-from-template", {
                detail: { templateId },
              }),
            );
          }}
        />
      );
    case TAB_TYPES.SWEEP_RESULTS: {
      const sweepSessionId = node.getConfig()?.sessionId ?? "";
      return (
        <SweepResultsTab
          sessionId={sweepSessionId}
          sweepId={node.getConfig()?.sweepId ?? ""}
          onNavigateToRun={(runId) => {
            window.dispatchEvent(
              new CustomEvent("photondesk:open-session", {
                detail: { sessionId: sweepSessionId, name: node.getName(), runId },
              }),
            );
          }}
          onOpenCompare={(runIds) => {
            window.dispatchEvent(
              new CustomEvent("photondesk:compare-runs", {
                detail: { sessionId: sweepSessionId, selectedRunIds: runIds },
              }),
            );
          }}
        />
      );
    }
    case TAB_TYPES.OPTIMIZE:
      return (
        <OptimizeTab
          sessionId={node.getConfig()?.sessionId ?? ""}
          optimizationId={node.getConfig()?.optimizationId ?? ""}
        />
      );
    case TAB_TYPES.WELCOME:
    default:
      return <WelcomeTab />;
  }
}
