import { useCallback, useRef, forwardRef, useImperativeHandle, useEffect, useState } from "react";
import { Layout, Model, Actions, DockLocation, type IJsonModel, type Node, type TabNode } from "flexlayout-react";
import TabContent from "./TabContent";
import ContextMenu, { type MenuItem } from "./ContextMenu";
import { TAB_TYPES, type TabType } from "@/types/tabs";
import { liveTradingEnabled } from "@/constants/featureFlags";

const DEFAULT_MODEL: IJsonModel = {
  global: {
    tabEnableClose: true,
    tabSetEnableMaximize: true,
    splitterSize: 4,
    // tabSetTabStripHeight is not in flexlayout-react's typed global attributes
    // (it is silently ignored by Model.fromJson); cast to preserve the existing
    // runtime input shape without a type error.
    tabSetTabStripHeight: 28,
  } as IJsonModel["global"],
  layout: {
    type: "row",
    children: [
      {
        type: "tabset",
        weight: 100,
        children: [
          {
            type: "tab",
            name: "Welcome",
            component: TAB_TYPES.WELCOME,
            config: { type: TAB_TYPES.WELCOME },
            enableClose: false,
          },
        ],
      },
    ],
  },
};

function getStorageKey(workspaceKey: string): string {
  return `flexlayout:${workspaceKey}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function hasUsableLayoutTree(node: unknown): boolean {
  if (!isRecord(node)) {
    return false;
  }
  const nodeType = node.type;
  if (nodeType === "tabset") {
    return Array.isArray(node.children) && node.children.some((child) => hasUsableLayoutTree(child));
  }
  if (nodeType === "tab") {
    return typeof node.component === "string";
  }
  if (nodeType === "row" || nodeType === "column") {
    return Array.isArray(node.children) && node.children.some((child) => hasUsableLayoutTree(child));
  }
  return false;
}

export function isValidLayoutModelJson(value: unknown): value is IJsonModel {
  if (!isRecord(value)) {
    return false;
  }
  return hasUsableLayoutTree(value.layout);
}

export function listSessionIdsInLayoutJson(value: unknown): string[] {
  const sessionIds = new Set<string>();

  const visit = (node: unknown) => {
    if (!isRecord(node)) {
      return;
    }
    if (
      node.type === "tab"
      && isRecord(node.config)
      && node.config.type === TAB_TYPES.SESSION
      && typeof node.config.sessionId === "string"
    ) {
      sessionIds.add(node.config.sessionId);
      return;
    }

    const children = Array.isArray(node.children) ? node.children : [];
    for (const child of children) {
      visit(child);
    }
  };

  if (isRecord(value)) {
    visit(value.layout);
  }

  return [...sessionIds];
}

/**
 * True for a SESSION tab of the given session. Other tab types (Compare,
 * Sweep, Optimize) also carry a `sessionId`, so matching on the id alone
 * focused a session's Compare tab instead of its editor (B2).
 */
export function isSessionTabConfig(config: unknown, sessionId: string): boolean {
  return isRecord(config) && config.type === TAB_TYPES.SESSION && config.sessionId === sessionId;
}

/** A persisted tab that can no longer render: its session was deleted, or its feature is off (B15). */
function isStaleTab(node: Record<string, unknown>, validSessionIds: Set<string>): boolean {
  const config = isRecord(node.config) ? node.config : undefined;
  const configuredType = config?.type ?? node.component;
  if (configuredType === "agent" || node.component === "agent") {
    return true;
  }
  if (configuredType === TAB_TYPES.LIVE_DASHBOARD && !liveTradingEnabled()) {
    return true;
  }
  return typeof config?.sessionId === "string" && config.sessionId !== "" && !validSessionIds.has(config.sessionId);
}

function layoutHasStaleTabs(node: unknown, validSessionIds: Set<string>): boolean {
  if (!isRecord(node)) {
    return false;
  }
  if (node.type === "tab") {
    return isStaleTab(node, validSessionIds);
  }
  const children = Array.isArray(node.children) ? node.children : [];
  return children.some((child) => layoutHasStaleTabs(child, validSessionIds));
}

function pruneInvalidSessionTabs(node: unknown, validSessionIds: Set<string>): Record<string, unknown> | null {
  if (!isRecord(node)) {
    return null;
  }

  if (node.type === "tab") {
    return isStaleTab(node, validSessionIds) ? null : { ...node };
  }

  const children = Array.isArray(node.children) ? node.children : [];
  const nextChildren = children
    .map((child) => pruneInvalidSessionTabs(child, validSessionIds))
    .filter((child): child is Record<string, unknown> => child !== null);

  if ((node.type === "tabset" || node.type === "row" || node.type === "column") && nextChildren.length === 0) {
    return null;
  }

  if (node.type === "tabset") {
    const selected = typeof node.selected === "number" ? node.selected : 0;
    return {
      ...node,
      children: nextChildren,
      selected: Math.min(selected, nextChildren.length - 1),
    };
  }

  if (node.type === "row" || node.type === "column") {
    return {
      ...node,
      children: nextChildren,
    };
  }

  return { ...node };
}

export function pruneInvalidSessionTabsFromLayoutJson(
  value: IJsonModel,
  validSessionIds: string[],
): IJsonModel {
  const prunedLayout = pruneInvalidSessionTabs(value.layout, new Set(validSessionIds));
  if (!prunedLayout || !hasUsableLayoutTree(prunedLayout)) {
    return DEFAULT_MODEL;
  }
  return {
    ...value,
    layout: prunedLayout as unknown as IJsonModel["layout"],
  };
}

function cloneModelJson(value: IJsonModel): IJsonModel {
  return JSON.parse(JSON.stringify(value)) as IJsonModel;
}

function insertSessionTabIntoLayoutJson(value: IJsonModel, sessionId: string, name: string): IJsonModel {
  const nextValue = cloneModelJson(value);
  let firstTabset: Record<string, unknown> | null = null;

  const visit = (node: unknown): boolean => {
    if (!isRecord(node)) {
      return false;
    }
    if (node.type === "tabset") {
      firstTabset = node;
      return true;
    }
    const children = Array.isArray(node.children) ? node.children : [];
    for (const child of children) {
      if (visit(child)) {
        return true;
      }
    }
    return false;
  };

  visit(nextValue.layout);

  const sessionTab = {
    type: "tab",
    name,
    component: TAB_TYPES.SESSION,
    config: { type: TAB_TYPES.SESSION, sessionId },
  };

  if (firstTabset) {
    const tabset = firstTabset as Record<string, unknown>;
    const children = Array.isArray(tabset.children) ? [...tabset.children] : [];
    tabset.children = [...children, sessionTab];
    tabset.selected = children.length;
    return nextValue;
  }

  return {
    ...DEFAULT_MODEL,
    layout: {
      type: "row",
      children: [
        {
          type: "tabset",
          selected: 0,
          children: [sessionTab],
        },
      ],
    },
  };
}

function createModel(modelJson?: IJsonModel): Model {
  return Model.fromJson(modelJson ?? DEFAULT_MODEL);
}

function normalizeModel(model: Model): Model {
  const welcomeTabIds: string[] = [];
  let hasNonWelcomeTab = false;

  model.visitNodes((node) => {
    if (node.getType() !== "tab") {
      return;
    }
    const tabNode = node as TabNode;
    const config = tabNode.getConfig();
    if (config?.type === TAB_TYPES.WELCOME) {
      // Only the default boot Welcome (pinned, !enableClose) is auto-stripped
      // once real tabs exist. An explicitly re-opened Welcome (X2) is closable
      // and must survive normalization so it behaves like any other tab.
      if (!tabNode.isEnableClose()) {
        welcomeTabIds.push(tabNode.getId());
      }
      return;
    }
    hasNonWelcomeTab = true;
  });

  if (hasNonWelcomeTab) {
    for (const tabId of welcomeTabIds) {
      model.doAction(Actions.deleteTab(tabId));
    }
  }

  return model;
}

function loadModel(
  workspaceKey: string,
  initialModelJson?: Record<string, unknown> | null,
  validSessionIds?: string[],
): Model {
  const storageKey = getStorageKey(workspaceKey);
  const fallbackModelJson = isValidLayoutModelJson(initialModelJson)
    ? (validSessionIds ? pruneInvalidSessionTabsFromLayoutJson(initialModelJson, validSessionIds) : initialModelJson)
    : undefined;
  try {
    const raw = localStorage.getItem(storageKey);
    if (!raw) {
      return normalizeModel(createModel(fallbackModelJson));
    }

    const parsed = JSON.parse(raw);
    if (!isValidLayoutModelJson(parsed)) {
      localStorage.removeItem(storageKey);
      return normalizeModel(createModel(fallbackModelJson));
    }

    const sanitized = validSessionIds ? pruneInvalidSessionTabsFromLayoutJson(parsed, validSessionIds) : parsed;
    return normalizeModel(createModel(sanitized));
  } catch {
    localStorage.removeItem(storageKey);
    return normalizeModel(createModel(fallbackModelJson));
  }
}

function saveModel(workspaceKey: string, model: Model): void {
  try {
    localStorage.setItem(getStorageKey(workspaceKey), JSON.stringify(model.toJson()));
  } catch {
    // ignore storage errors
  }
}

function getWelcomeTabIdIfOnlyTab(model: Model): string | null {
  let welcomeTabId: string | null = null;
  let tabCount = 0;

  model.visitNodes((node) => {
    if (node.getType() !== "tab") {
      return;
    }
    tabCount += 1;
    const tabNode = node as TabNode;
    const config = tabNode.getConfig();
    if (config?.type === TAB_TYPES.WELCOME) {
      welcomeTabId = tabNode.getId();
    }
  });

  if (welcomeTabId && tabCount === 1) {
    return welcomeTabId;
  }

  return null;
}

export interface FlexLayoutHandle {
  selectNextTab: () => void;
  selectPrevTab: () => void;
  selectTabByIndex: (index: number) => void;
  addWelcomeTab: () => void;
  addSessionTab: (sessionId: string, name: string) => void;
  addCompareTab: (sessionId?: string) => void;
  addDataExplorerTab: () => void;
  addLiveDashboardTab: () => void;
  addRecentRunsTab: () => void;
  addTemplateGalleryTab: () => void;
  /** The RealTest reconciliation / ratchet artifact viewer (a tool, not a run tab). */
  addReconciliationTab: () => void;
  /** The last page of the evening run. */
  addEveningTab: () => void;
  addSweepResultsTab: (sessionId: string, sweepId: string) => void;
  addOptimizeTab: (sessionId: string, optimizationId: string) => void;
  saveCurrentLayout: () => void;
  resetToDefault: () => void;
  updateTabName: (sessionId: string, newName: string) => void;
}

interface TabContextMenuState {
  x: number;
  y: number;
  items: MenuItem[];
}

interface Props {
  workspaceKey: string;
  initialModelJson?: Record<string, unknown> | null;
  validSessionIds?: string[];
  fallbackSessionTab?: { id: string; name: string } | null;
  onReady?: () => void;
  onModelJsonChange?: (modelJson: IJsonModel) => void;
  onSessionFocusChange?: (sessionId: string | null) => void;
  onLiveFocusChange?: (open: boolean) => void;
}

function findSelectedSessionIdInLayout(node: unknown): string | null {
  if (!isRecord(node)) {
    return null;
  }

  if (node.type === "tab") {
    if (isRecord(node.config) && node.config.type === "agent") {
      return null;
    }
    if (!isRecord(node.config)) {
      return null;
    }
    if (node.config.type !== TAB_TYPES.SESSION || typeof node.config.sessionId !== "string") {
      return null;
    }
    return node.config.sessionId;
  }

  const children = Array.isArray(node.children) ? node.children : [];
  if (node.type === "tabset") {
    const selectedIndex = typeof node.selected === "number" ? node.selected : 0;
    const selectedChild = children[selectedIndex];
    if (selectedChild) {
      return findSelectedSessionIdInLayout(selectedChild);
    }
    return null;
  }

  if (node.type === "row" || node.type === "column") {
    const activeChildren = children.filter((child) => branchContainsActiveTabset(child));
    const searchChildren = activeChildren.length > 0 ? activeChildren : children;
    for (const child of searchChildren) {
      const sessionId = findSelectedSessionIdInLayout(child);
      if (sessionId) {
        return sessionId;
      }
    }
  }

  return null;
}

function branchContainsActiveTabset(node: unknown): boolean {
  if (!isRecord(node)) {
    return false;
  }

  if (node.type === "tabset") {
    return node.active === true;
  }

  if (node.type === "row" || node.type === "column") {
    const children = Array.isArray(node.children) ? node.children : [];
    return children.some((child) => branchContainsActiveTabset(child));
  }

  return false;
}

/** The Live page is the selected tab where the person works (the active tabset, or the only one). */
function isLiveInFront(layout: unknown): boolean {
  const anyActive = branchContainsActiveTabset(layout);
  const inFront = (node: unknown): boolean => {
    if (!isRecord(node)) return false;
    const children = Array.isArray(node.children) ? node.children : [];
    if (node.type !== "tabset") return children.some(inFront);
    const tab = children[typeof node.selected === "number" ? node.selected : 0];
    return (node.active === true || !anyActive) && isRecord(tab) && isRecord(tab.config) && tab.config.type === TAB_TYPES.LIVE_DASHBOARD;
  };
  return inFront(layout);
}

function getFocusedSessionId(model: Model): string | null {
  return findSelectedSessionIdInLayout(model.toJson().layout);
}

function isTabNode(node: Node): node is TabNode {
  return node.getType() === "tab";
}

function getTabsetTabs(tabNode: TabNode): TabNode[] {
  const parent = tabNode.getParent();
  if (!parent) {
    return [];
  }
  return parent.getChildren().filter(isTabNode);
}

function getClosableTabs(tabNode: TabNode): TabNode[] {
  return getTabsetTabs(tabNode).filter((candidate) => candidate.isEnableClose());
}

function getClosableTabsToRight(tabNode: TabNode): TabNode[] {
  const siblings = getTabsetTabs(tabNode);
  const index = siblings.findIndex((candidate) => candidate.getId() === tabNode.getId());
  if (index < 0) {
    return [];
  }
  return siblings.slice(index + 1).filter((candidate) => candidate.isEnableClose());
}

/**
 * Select the tab `delta` positions away from the currently selected tab in
 * the active tabset (wrapping around). Used for keyboard tab navigation.
 */
function cycleTabInActiveTabset(model: Model, delta: number): void {
  const activeTabset = model.getActiveTabset() ?? model.getMaximizedTabset();
  if (!activeTabset) {
    return;
  }
  const tabs = activeTabset.getChildren().filter(isTabNode);
  if (tabs.length <= 1) {
    return;
  }
  const selectedIndex = activeTabset.getSelected();
  const current = selectedIndex >= 0 ? selectedIndex : 0;
  const nextIndex = (current + delta + tabs.length) % tabs.length;
  const nextTab = tabs[nextIndex];
  if (nextTab) {
    model.doAction(Actions.selectTab(nextTab.getId()));
  }
}

/**
 * Select the tab at the given 0-based `index` in the active (or maximized)
 * tabset. Returns true if a tab was selected, false for an out-of-range index
 * or when there is no active tabset. The `makeSelectAction` indirection keeps
 * this unit-testable without the (mocked) flexlayout `Actions` namespace.
 * Used for L7 jump-to-tab-N (leader `g` + 1-9).
 */
export function selectTabInActiveTabset(
  model: Model,
  index: number,
  makeSelectAction: (tabId: string) => ReturnType<typeof Actions.selectTab> = Actions.selectTab,
): boolean {
  const activeTabset = model.getActiveTabset() ?? model.getMaximizedTabset();
  if (!activeTabset) {
    return false;
  }
  const tabs = activeTabset.getChildren().filter(isTabNode);
  if (index < 0 || index >= tabs.length) {
    return false;
  }
  const target = tabs[index];
  model.doAction(makeSelectAction(target.getId()));
  return true;
}

const FlexLayoutContainer = forwardRef<FlexLayoutHandle, Props>(({
  workspaceKey,
  initialModelJson = null,
  validSessionIds,
  fallbackSessionTab = null,
  onReady,
  onModelJsonChange,
  onSessionFocusChange,
  onLiveFocusChange,
}, ref) => {
  const [model, setModel] = useState<Model>(() => loadModel(workspaceKey, initialModelJson, validSessionIds));
  const [layoutInstanceKey, setLayoutInstanceKey] = useState(0);
  const [tabContextMenu, setTabContextMenu] = useState<TabContextMenuState | null>(null);
  const modelRef = useRef<Model>(model);
  const hasUserChangesRef = useRef(false);
  const workspaceKeyRef = useRef(workspaceKey);

  useEffect(() => {
    modelRef.current = model;
  }, [model]);

  useEffect(() => {
    onReady?.();
  }, [onReady]);

  useEffect(() => {
    if (!tabContextMenu) {
      return;
    }

    const handleEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setTabContextMenu(null);
      }
    };

    document.addEventListener("keydown", handleEscape);
    return () => document.removeEventListener("keydown", handleEscape);
  }, [tabContextMenu]);

  // When workspaceKey changes: save old layout, load new one
  useEffect(() => {
    if (workspaceKeyRef.current !== workspaceKey) {
      saveModel(workspaceKeyRef.current, modelRef.current);
      workspaceKeyRef.current = workspaceKey;
      hasUserChangesRef.current = false;
      const nextModel = loadModel(workspaceKey, initialModelJson, validSessionIds);
      modelRef.current = nextModel;
      setModel(nextModel);
    }
  }, [workspaceKey, initialModelJson, validSessionIds]);

  const reportFocus = useCallback((current: Model) => {
    onSessionFocusChange?.(getFocusedSessionId(current));
    onLiveFocusChange?.(isLiveInFront(current.toJson().layout));
  }, [onSessionFocusChange, onLiveFocusChange]);

  useEffect(() => {
    reportFocus(model);
  }, [model, reportFocus]);

  useEffect(() => {
    if (!isValidLayoutModelJson(initialModelJson)) {
      return;
    }
    if (localStorage.getItem(getStorageKey(workspaceKey))) {
      return;
    }
    if (hasUserChangesRef.current) {
      return;
    }

    const nextJson = validSessionIds
      ? pruneInvalidSessionTabsFromLayoutJson(initialModelJson, validSessionIds)
      : initialModelJson;
    const nextModel = normalizeModel(createModel(nextJson));
    modelRef.current = nextModel;
    setModel(nextModel);
    setLayoutInstanceKey((value) => value + 1);
  }, [initialModelJson, validSessionIds, workspaceKey]);

  // Auto-save on model changes
  const handleModelChange = useCallback((model: Model) => {
    hasUserChangesRef.current = true;
    saveModel(workspaceKeyRef.current, model);
    onModelJsonChange?.(model.toJson());
    reportFocus(model);
  }, [onModelJsonChange, reportFocus]);

  const commitModelMutation = useCallback((nextJson: IJsonModel) => {
    const nextModel = normalizeModel(createModel(nextJson));
    hasUserChangesRef.current = true;
    modelRef.current = nextModel;
    setModel(nextModel);
    saveModel(workspaceKeyRef.current, nextModel);
    onModelJsonChange?.(nextJson);
    reportFocus(nextModel);
  }, [onModelJsonChange, reportFocus]);

  useEffect(() => {
    if (validSessionIds === undefined) {
      return;
    }

    const currentJson = modelRef.current.toJson();
    if (!layoutHasStaleTabs(currentJson.layout, new Set(validSessionIds))) {
      return;
    }
    commitModelMutation(pruneInvalidSessionTabsFromLayoutJson(currentJson, validSessionIds));
  }, [validSessionIds, commitModelMutation]);

  useEffect(() => {
    if (!fallbackSessionTab) {
      return;
    }

    const currentJson = modelRef.current.toJson();
    if (listSessionIdsInLayoutJson(currentJson).includes(fallbackSessionTab.id)) {
      return;
    }

    commitModelMutation(insertSessionTabIntoLayoutJson(
      currentJson,
      fallbackSessionTab.id,
      fallbackSessionTab.name,
    ));
  }, [fallbackSessionTab?.id, fallbackSessionTab?.name, commitModelMutation]);

  // Selecting a tab mutates the live model in place. Rebuilding the model from
  // JSON (commitModelMutation) would remount every tab and reset its view, e.g.
  // re-opening an already open portfolio dropped its results sub-tab.
  const persistInPlace = useCallback((current: Model) => {
    hasUserChangesRef.current = true;
    saveModel(workspaceKeyRef.current, current);
    onModelJsonChange?.(current.toJson());
    reportFocus(current);
  }, [onModelJsonChange, reportFocus]);

  // A tool that opens once: select its tab when open, else add it (replacing a lone Welcome tab).
  const addSingletonTab = useCallback((type: TabType, name: string) => {
    const model = modelRef.current;
    let existingTabId: string | null = null;
    model.visitNodes((node) => {
      if (node.getType() === "tab" && (node as TabNode).getConfig()?.type === type) existingTabId = node.getId();
    });
    if (existingTabId) {
      model.doAction(Actions.selectTab(existingTabId));
      persistInPlace(model);
      return;
    }
    let tabsetId: string | null = null;
    model.visitNodes((node) => {
      if (!tabsetId && node.getType() === "tabset") tabsetId = node.getId();
    });
    if (!tabsetId) return;
    const welcomeTabId = getWelcomeTabIdIfOnlyTab(model);
    model.doAction(
      Actions.addNode({ type: "tab", name, component: type, config: { type } }, tabsetId, DockLocation.CENTER, -1, true),
    );
    if (welcomeTabId) {
      model.doAction(Actions.deleteTab(welcomeTabId));
    }
    commitModelMutation(model.toJson());
  }, [commitModelMutation, persistInPlace]);

  useImperativeHandle(ref, () => ({
    selectNextTab() {
      const model = modelRef.current;
      cycleTabInActiveTabset(model, 1);
      persistInPlace(model);
    },

    selectPrevTab() {
      const model = modelRef.current;
      cycleTabInActiveTabset(model, -1);
      persistInPlace(model);
    },

    // L7: jump directly to the Nth tab in the active tabset (0-based).
    selectTabByIndex(index: number) {
      const model = modelRef.current;
      if (selectTabInActiveTabset(model, index)) {
        persistInPlace(model);
      }
    },

    // X2: reopenable Getting Started. Focus an existing Welcome tab if one is
    // already open, otherwise add a fresh one. Unlike the default boot Welcome
    // (which is pinned open), an explicitly re-opened Welcome is user-closable.
    addWelcomeTab() {
      const model = modelRef.current;
      let existingTabId: string | null = null;
      model.visitNodes((node) => {
        if (node.getType() === "tab") {
          const tabNode = node as TabNode;
          const config = tabNode.getConfig();
          if (config?.type === TAB_TYPES.WELCOME) {
            existingTabId = tabNode.getId();
          }
        }
      });
      if (existingTabId) {
        model.doAction(Actions.selectTab(existingTabId));
        persistInPlace(model);
        return;
      }
      let tabsetId: string | null = null;
      model.visitNodes((node) => {
        if (!tabsetId && node.getType() === "tabset") {
          tabsetId = node.getId();
        }
      });
      if (!tabsetId) return;
      model.doAction(
        Actions.addNode(
          { type: "tab", name: "Getting Started", component: TAB_TYPES.WELCOME, config: { type: TAB_TYPES.WELCOME } },
          tabsetId, DockLocation.CENTER, -1, true,
        ),
      );
      commitModelMutation(model.toJson());
    },

    addSessionTab(sessionId: string, name: string) {
      const model = modelRef.current;
      let existingTabId: string | null = null;
      model.visitNodes((node) => {
        if (node.getType() === "tab") {
          const tabNode = node as TabNode;
          if (isSessionTabConfig(tabNode.getConfig(), sessionId)) {
            existingTabId = tabNode.getId();
          }
        }
      });
      if (existingTabId) {
        model.doAction(Actions.selectTab(existingTabId));
        persistInPlace(model);
        return;
      }
      let tabsetId: string | null = null;
      model.visitNodes((node) => {
        if (!tabsetId && node.getType() === "tabset") {
          tabsetId = node.getId();
        }
      });
      if (!tabsetId) return;
      const welcomeTabId = getWelcomeTabIdIfOnlyTab(model);
      model.doAction(
        Actions.addNode(
          { type: "tab", name, component: TAB_TYPES.SESSION, config: { type: TAB_TYPES.SESSION, sessionId } },
          tabsetId, DockLocation.CENTER, -1, true,
        ),
      );
      if (welcomeTabId) {
        model.doAction(Actions.deleteTab(welcomeTabId));
      }
      commitModelMutation(model.toJson());
    },

    addCompareTab(sessionId?: string) {
      // One global Compare tab (Phase 1): it replaces the per-session Compare
      // tabs and the Recent Runs tab. Reuse it when it is already open.
      const model = modelRef.current;
      let existingTabId: string | null = null;
      model.visitNodes((node) => {
        if (node.getType() === "tab") {
          const type = (node as TabNode).getConfig()?.type;
          if (type === TAB_TYPES.COMPARE || type === TAB_TYPES.RECENT_RUNS) {
            existingTabId = node.getId();
          }
        }
      });
      if (existingTabId) {
        model.doAction(Actions.selectTab(existingTabId));
        persistInPlace(model);
        return;
      }
      let tabsetId: string | null = null;
      model.visitNodes((node) => {
        if (!tabsetId && node.getType() === "tabset") tabsetId = node.getId();
      });
      if (!tabsetId) return;
      const welcomeTabId = getWelcomeTabIdIfOnlyTab(model);
      model.doAction(
        Actions.addNode(
          { type: "tab", name: "Compare", component: TAB_TYPES.COMPARE, config: { type: TAB_TYPES.COMPARE, sessionId } },
          tabsetId, DockLocation.CENTER, -1, true,
        ),
      );
      if (welcomeTabId) {
        model.doAction(Actions.deleteTab(welcomeTabId));
      }
      commitModelMutation(model.toJson());
    },

    addDataExplorerTab() {
      addSingletonTab(TAB_TYPES.DATA_EXPLORER, "Data Explorer");
    },

    addLiveDashboardTab() {
      addSingletonTab(TAB_TYPES.LIVE_DASHBOARD, "Live Trading");
    },

    addRecentRunsTab() {
      this.addCompareTab();
    },

    addTemplateGalleryTab() {
      addSingletonTab(TAB_TYPES.TEMPLATE_GALLERY, "Template Gallery");
    },

    addReconciliationTab() {
      addSingletonTab(TAB_TYPES.RECONCILIATION, "Reconciliation");
    },

    addEveningTab() {
      addSingletonTab(TAB_TYPES.EVENING, "Evening run");
    },

    addSweepResultsTab(sessionId: string, sweepId: string) {
      const model = modelRef.current;
      // As for optimizations: reopening a sweep selects its existing tab.
      let existingTabId: string | null = null;
      model.visitNodes((node) => {
        if (node.getType() === "tab") {
          const config = (node as TabNode).getConfig();
          if (config?.type === TAB_TYPES.SWEEP_RESULTS && config?.sweepId === sweepId) {
            existingTabId = node.getId();
          }
        }
      });
      if (existingTabId) {
        model.doAction(Actions.selectTab(existingTabId));
        persistInPlace(model);
        return;
      }
      let tabsetId: string | null = null;
      model.visitNodes((node) => {
        if (!tabsetId && node.getType() === "tabset") tabsetId = node.getId();
      });
      if (!tabsetId) return;
      const welcomeTabId = getWelcomeTabIdIfOnlyTab(model);
      model.doAction(
        Actions.addNode(
          {
            type: "tab",
            name: `Sweep ${sweepId.slice(0, 6)}`,
            component: TAB_TYPES.SWEEP_RESULTS,
            config: { type: TAB_TYPES.SWEEP_RESULTS, sessionId, sweepId },
          },
          tabsetId, DockLocation.CENTER, -1, true,
        ),
      );
      if (welcomeTabId) {
        model.doAction(Actions.deleteTab(welcomeTabId));
      }
      commitModelMutation(model.toJson());
    },

    addOptimizeTab(sessionId: string, optimizationId: string) {
      const model = modelRef.current;
      // Reopening the same optimization selects its existing tab instead of
      // stacking a duplicate.
      let existingTabId: string | null = null;
      model.visitNodes((node) => {
        if (node.getType() === "tab") {
          const tabNode = node as TabNode;
          const config = tabNode.getConfig();
          if (config?.type === TAB_TYPES.OPTIMIZE && config?.optimizationId === optimizationId) {
            existingTabId = tabNode.getId();
          }
        }
      });
      if (existingTabId) {
        model.doAction(Actions.selectTab(existingTabId));
        persistInPlace(model);
        return;
      }
      let tabsetId: string | null = null;
      model.visitNodes((node) => {
        if (!tabsetId && node.getType() === "tabset") tabsetId = node.getId();
      });
      if (!tabsetId) return;
      const welcomeTabId = getWelcomeTabIdIfOnlyTab(model);
      model.doAction(
        Actions.addNode(
          {
            type: "tab",
            name: `Optimize ${optimizationId.slice(0, 6)}`,
            component: TAB_TYPES.OPTIMIZE,
            config: { type: TAB_TYPES.OPTIMIZE, sessionId, optimizationId },
          },
          tabsetId, DockLocation.CENTER, -1, true,
        ),
      );
      if (welcomeTabId) {
        model.doAction(Actions.deleteTab(welcomeTabId));
      }
      commitModelMutation(model.toJson());
    },

    saveCurrentLayout() {
      saveModel(workspaceKeyRef.current, modelRef.current);
    },

    resetToDefault() {
      const nextModel = createModel();
      hasUserChangesRef.current = false;
      modelRef.current = nextModel;
      localStorage.removeItem(getStorageKey(workspaceKeyRef.current));
      setModel(nextModel);
      setLayoutInstanceKey((value) => value + 1);
      onModelJsonChange?.(nextModel.toJson());
    },

    updateTabName(sessionId: string, newName: string) {
      const model = modelRef.current;
      model.visitNodes((node) => {
        if (node.getType() === "tab") {
          const tabNode = node as TabNode;
          if (isSessionTabConfig(tabNode.getConfig(), sessionId)) {
            model.doAction(Actions.renameTab(tabNode.getId(), newName));
          }
        }
      });
      commitModelMutation(model.toJson());
    },
  }), [addSingletonTab, commitModelMutation, onModelJsonChange, persistInPlace]);

  const factory = useCallback((node: TabNode) => {
    return <TabContent node={node} />;
  }, []);

  const closeTabs = useCallback((tabIds: string[]) => {
    if (tabIds.length === 0) {
      return;
    }

    const currentModel = modelRef.current;
    for (const tabId of tabIds) {
      currentModel.doAction(Actions.deleteTab(tabId));
    }
    commitModelMutation(currentModel.toJson());
  }, [commitModelMutation]);

  const handleContextMenu = useCallback((node: Node, event: React.MouseEvent<Element>) => {
    if (!isTabNode(node)) {
      return;
    }

    event.preventDefault();

    const closableTabs = getClosableTabs(node);
    const closableOthers = closableTabs.filter((candidate) => candidate.getId() !== node.getId());
    const closableRight = getClosableTabsToRight(node);

    setTabContextMenu({
      x: event.clientX,
      y: event.clientY,
      items: [
        {
          label: "Close",
          disabled: !node.isEnableClose(),
          onClick: () => closeTabs([node.getId()]),
        },
        {
          label: `Close Others${closableOthers.length > 0 ? ` (${closableOthers.length})` : ""}`,
          disabled: closableOthers.length === 0,
          onClick: () => closeTabs(closableOthers.map((candidate) => candidate.getId())),
        },
        {
          label: `Close to the Right${closableRight.length > 0 ? ` (${closableRight.length})` : ""}`,
          disabled: closableRight.length === 0,
          onClick: () => closeTabs(closableRight.map((candidate) => candidate.getId())),
        },
        {
          label: `Close All${closableTabs.length > 0 ? ` (${closableTabs.length})` : ""}`,
          separatorAbove: true,
          disabled: closableTabs.length === 0,
          onClick: () => closeTabs(closableTabs.map((candidate) => candidate.getId())),
        },
      ],
    });
  }, [closeTabs]);

  return (
    <div className="relative h-full min-h-0">
      <Layout
        key={layoutInstanceKey}
        model={model}
        factory={factory}
        onModelChange={handleModelChange}
        onContextMenu={handleContextMenu}
      />
      {tabContextMenu && (
        <ContextMenu
          x={tabContextMenu.x}
          y={tabContextMenu.y}
          items={tabContextMenu.items}
          onClose={() => setTabContextMenu(null)}
        />
      )}
    </div>
  );
});

FlexLayoutContainer.displayName = "FlexLayoutContainer";

export default FlexLayoutContainer;
export { Model, Actions };
export type { IJsonModel };
