import { useState, useCallback, useRef, useEffect, useMemo } from "react";
import ActivityBar, { type SidebarMode } from "./ActivityBar";
import SidebarPanel from "./SidebarPanel";
import FlexLayoutContainer, {
  isValidLayoutModelJson,
  listSessionIdsInLayoutJson,
  type FlexLayoutHandle,
  type IJsonModel,
} from "./FlexLayoutContainer";
import AgentPanel from "./AgentPanel";
import CommandPalette from "@/components/common/CommandPalette";
import SourceDiffDialog from "@/components/compare/SourceDiffDialog";
import NewRtsScriptDialog from "@/components/session/NewRtsScriptDialog";
import { NEW_RTS_EVENT } from "@/templates/rtsTemplate";
import KeyboardCheatsheet from "@/components/common/KeyboardCheatsheet";
import RunQueueIndicator from "@/components/common/RunQueueIndicator";
import ShortcutFooter from "@/components/common/ShortcutFooter";
import type { Command } from "@/hooks/useCommandRegistry";
import { useAgentStore } from "@/stores/agentStore";
import { useSessionStore } from "@/stores/sessionStore";
import { useSweepStore } from "@/stores/sweepStore";
import { useOptimizeStore } from "@/stores/optimizeStore";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import { GLOBAL_SCOPE, useCompareStore } from "@/stores/compareStore";
import type { SweepSummary } from "@/types/sweep";
import type { OptimizationOut } from "@/types/optimize";
import { useUrlViewRestore } from "@/hooks/useUrlViewRestore";
import { useRunAnnouncements } from "@/hooks/useRunAnnouncements";
import { useLiveInstalled } from "@/hooks/useLiveInstalled";
import { useKeyboardShortcuts } from "@/hooks/useKeyboardShortcuts";
import { useChordShortcuts } from "@/hooks/useChordShortcuts";
import { useShortcutStore, formatKeysForDisplay } from "@/stores/shortcutStore";
import { NAV_LEADER, NAV_TAB_DIGITS } from "@/constants/navChords";
import { getSession, listSessions } from "@/api/sessions";
import { TEMPLATE_CATALOG } from "@/templates/catalog";
import { buildSessionCreateFromTemplate } from "@/templates/sessionFactory";
import { createWorkingSessionDraft } from "@/utils/sessionSeeds";
import { createStarterScriptSession } from "@/utils/starterScript";
import { errorText, listOwnFiles, openLibraryFile, wholePath, type LibraryFile } from "@/utils/libraryFiles";
import { liveTradingEnabled } from "@/constants/featureFlags";
import { parseLiveLink } from "@/components/live/liveLink";
import { useLiveStore } from "@/stores/liveStore";
import { getEmbeddedAgentCapability } from "@/api/agent";
import { useIsPhone } from "@/hooks/useIsPhone";
import { useGuiStateReporter } from "@/hooks/useGuiStateReporter";
import { useAgentFollow } from "@/hooks/useAgentFollow";
import PhoneShell from "./PhoneShell";
import AgentConnectButton from "@/components/agent/AgentConnectButton";
import AgentConnectDialog from "@/components/agent/AgentConnectDialog";
import AgentFollowPrompt from "@/components/agent/AgentFollowPrompt";
import { UNTITLED_SCRIPT } from "@/constants/words";

export default function AppShell() {
  const isPhone = useIsPhone();
  const [liveOpen, setLiveOpen] = useState(false);
  const [embeddedAgentAvailable, setEmbeddedAgentAvailable] = useState(false);
  const [sidebarMode, setSidebarMode] = useState<SidebarMode>("sessions");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(true);
  const [agentVisible, setAgentVisible] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  // The user's strategy files, for the palette's "Open file…"; read again each time it opens.
  const [ownFiles, setOwnFiles] = useState<LibraryFile[]>([]);
  useEffect(() => {
    if (paletteOpen) listOwnFiles().then(setOwnFiles).catch(() => setOwnFiles([]));
  }, [paletteOpen]);
  const [cheatsheetOpen, setCheatsheetOpen] = useState(false);
  const [layoutReady, setLayoutReady] = useState(false);
  const [loadedWorkspaceSessionsIndex, setLoadedWorkspaceSessionsIndex] = useState<number | null>(null);
  const [currentDataSource, setCurrentDataSource] = useState<string | null>(null);
  // X11: the active session's sweeps, surfaced as a command-palette submenu so
  // a finished sweep's results are reachable from the keyboard.
  const [sessionSweeps, setSessionSweeps] = useState<SweepSummary[]>([]);
  // The active session's optimizations, surfaced in the command palette so a
  // finished run's Research/Optimize workspace is reachable from the keyboard.
  const [sessionOptimizations, setSessionOptimizations] = useState<OptimizationOut[]>([]);

  const activeIndex = useWorkspaceStore((s) => s.activeIndex);
  const workspacesLoaded = useWorkspaceStore((s) => s.loaded);
  const setActive = useWorkspaceStore((s) => s.setActive);
  const loadFromServer = useWorkspaceStore((s) => s.loadFromServer);
  const workspaceNames = useWorkspaceStore((s) => s.names);
  const workspaceLayouts = useWorkspaceStore((s) => s.layouts);
  const renameWorkspace = useWorkspaceStore((s) => s.renameWorkspace);
  const setWorkspaceLayout = useWorkspaceStore((s) => s.setWorkspaceLayout);
  const saveToServer = useWorkspaceStore((s) => s.saveToServer);

  const activeSessionId = useSessionStore((s) => s.activeSessionId);
  const sessions = useSessionStore((s) => s.sessions);
  const sessionsLoading = useSessionStore((s) => s.loading);
  const setActiveSession = useSessionStore((s) => s.setActiveSession);
  const fetchSessions = useSessionStore((s) => s.fetchSessions);
  const cloneSession = useSessionStore((s) => s.cloneSession);
  const bindAgentSession = useAgentStore((s) => s.setActiveSession);
  const listSweeps = useSweepStore((s) => s.listSweeps);
  const listOptimizations = useOptimizeStore((s) => s.list);

  const flexRef = useRef<FlexLayoutHandle>(null);
  const initialInstallProbeRef = useRef(false);
  const workspaceSaveTimeoutRef = useRef<number | null>(null);
  const activeSessionIdRef = useRef<string | null>(activeSessionId);
  const openedSessionTabRef = useRef<string | null>(null);

  useEffect(() => {
    activeSessionIdRef.current = activeSessionId;
  }, [activeSessionId]);

  useEffect(() => {
    if (embeddedAgentAvailable) {
      bindAgentSession(activeSessionId);
    }
  }, [activeSessionId, bindAgentSession, embeddedAgentAvailable]);

  // The server is the single enablement authority. A failed capability request
  // intentionally leaves the optional panel absent without affecting PhotonDesk.
  useEffect(() => {
    let active = true;
    void getEmbeddedAgentCapability()
      .then((capability) => { if (active) setEmbeddedAgentAvailable(capability.status === "ready"); })
      .catch(() => { if (active) setEmbeddedAgentAvailable(false); });
    return () => { active = false; };
  }, []);

  // X11: keep the active session's sweep list fresh so the command palette can
  // surface "Open Sweep Results…" without a stale snapshot. Refreshes when a
  // sweep finishes elsewhere (sweep-completed) so a just-finished sweep appears.
  useEffect(() => {
    if (!activeSessionId) {
      setSessionSweeps([]);
      return;
    }
    let cancelled = false;
    const load = () => {
      void listSweeps(activeSessionId)
        .then((sweeps) => {
          if (!cancelled) setSessionSweeps(sweeps);
        })
        .catch(() => {
          if (!cancelled) setSessionSweeps([]);
        });
    };
    load();
    window.addEventListener("photondesk:sweep-completed", load);
    return () => {
      cancelled = true;
      window.removeEventListener("photondesk:sweep-completed", load);
    };
  }, [activeSessionId, listSweeps]);

  // Keep the active session's optimizations fresh for the command palette,
  // refreshing when one finishes elsewhere (optimization-completed).
  useEffect(() => {
    if (!activeSessionId) {
      setSessionOptimizations([]);
      return;
    }
    let cancelled = false;
    const load = () => {
      void listOptimizations(activeSessionId)
        .then((opts) => {
          if (!cancelled) setSessionOptimizations(opts);
        })
        .catch(() => {
          if (!cancelled) setSessionOptimizations([]);
        });
    };
    load();
    window.addEventListener("photondesk:optimization-completed", load);
    return () => {
      cancelled = true;
      window.removeEventListener("photondesk:optimization-completed", load);
    };
  }, [activeSessionId, listOptimizations]);

  useEffect(() => {
    const handler = (e: Event) => {
      const mode = (e as CustomEvent<{ mode: SidebarMode }>).detail?.mode;
      if (mode) {
        setSidebarMode(mode);
        setSidebarCollapsed(false); // a request to show a panel shows it
      }
    };
    window.addEventListener("photondesk:switch-sidebar", handler);
    return () => window.removeEventListener("photondesk:switch-sidebar", handler);
  }, []);

  useEffect(() => {
    const handler = () => flexRef.current?.addEveningTab();
    window.addEventListener("photondesk:open-evening", handler);
    return () => window.removeEventListener("photondesk:open-evening", handler);
  }, []);

  useEffect(() => {
    const handler = () => setPaletteOpen(true);
    window.addEventListener("photondesk:open-palette", handler);
    return () => window.removeEventListener("photondesk:open-palette", handler);
  }, []);

  useEffect(() => {
    if (!activeSessionId) {
      openedSessionTabRef.current = null;
    }
  }, [activeSessionId]);

  const scheduleWorkspaceSave = useCallback(() => {
    if (workspaceSaveTimeoutRef.current !== null) {
      window.clearTimeout(workspaceSaveTimeoutRef.current);
    }
    workspaceSaveTimeoutRef.current = window.setTimeout(() => {
      workspaceSaveTimeoutRef.current = null;
      void saveToServer();
    }, 400);
  }, [saveToServer]);

  useEffect(() => {
    return () => {
      if (workspaceSaveTimeoutRef.current !== null) {
        window.clearTimeout(workspaceSaveTimeoutRef.current);
      }
    };
  }, []);

  // Load workspace names from server on mount
  useEffect(() => {
    loadFromServer();
  }, [loadFromServer]);

  const handleWorkspaceChange = useCallback(
    (index: number) => {
      setActive(index);
      setActiveSession(null);
      setLayoutReady(false);
      setLoadedWorkspaceSessionsIndex(null);
      setCurrentDataSource(null);
    },
    [setActive, setActiveSession],
  );

  const getKeys = useShortcutStore((s) => s.getKeys);

  const shortcuts = useMemo(
    () => ({
      [getKeys("workspace1")]: () => handleWorkspaceChange(0),
      [getKeys("workspace2")]: () => handleWorkspaceChange(1),
      [getKeys("workspace3")]: () => handleWorkspaceChange(2),
      [getKeys("workspace4")]: () => handleWorkspaceChange(3),
      [getKeys("palette")]: () => setPaletteOpen(true),
      ...(embeddedAgentAvailable
        ? { [getKeys("agent")]: () => setAgentVisible((v) => !v) }
        : {}),
      [getKeys("nextTab")]: () => flexRef.current?.selectNextTab(),
      [getKeys("prevTab")]: () => flexRef.current?.selectPrevTab(),
      "ctrl+b": () => setSidebarCollapsed((v) => !v),
      // `?` (Shift+/) opens the keyboard cheatsheet. The hook's input guard
      // prevents this from firing while typing in inputs/editors.
      "shift+?": () => setCheatsheetOpen((v) => !v),
    }),
    [handleWorkspaceChange, getKeys, embeddedAgentAvailable],
  );

  useKeyboardShortcuts(shortcuts);

  const handleRenameWorkspace = useCallback(
    async (index: number, name: string) => {
      renameWorkspace(index, name);
      await saveToServer();
    },
    [renameWorkspace, saveToServer],
  );

  const openSessionTab = useCallback((sessionId: string, name: string) => {
    if (!flexRef.current) {
      return false;
    }

    openedSessionTabRef.current = sessionId;
    flexRef.current.addSessionTab(sessionId, name);
    return true;
  }, []);

  const handleOpenSession = useCallback(
    (sessionId: string, name: string) => {
      if (!openSessionTab(sessionId, name)) {
        window.requestAnimationFrame(() => {
          openSessionTab(sessionId, name);
        });
      }
      setActiveSession(sessionId);
    },
    [openSessionTab, setActiveSession],
  );

  const handleSessionFocusChange = useCallback(
    (sessionId: string | null) => {
      if (activeSessionIdRef.current !== sessionId) {
        setActiveSession(sessionId);
      }
    },
    [setActiveSession],
  );

  const visibleSessions = useMemo(
    () => (loadedWorkspaceSessionsIndex === activeIndex ? sessions : []),
    [activeIndex, loadedWorkspaceSessionsIndex, sessions],
  );

  const activeSession = useMemo(
    () => (
      activeSessionId
        ? visibleSessions.find((session) => session.id === activeSessionId) ?? null
        : null
    ),
    [activeSessionId, visibleSessions],
  );

  useEffect(() => {
    if (!activeSession) {
      return;
    }

    if (!layoutReady || !flexRef.current) {
      return;
    }

    if (openedSessionTabRef.current === activeSession.id) {
      return;
    }

    openSessionTab(activeSession.id, activeSession.name ?? UNTITLED_SCRIPT);
  }, [activeSessionId, activeSession?.name, layoutReady, openSessionTab]);

  const savedLayoutModel = useMemo(() => {
    try {
      const raw = localStorage.getItem(`flexlayout:workspace-${activeIndex}`);
      if (!raw) {
        const serverLayout = workspaceLayouts[activeIndex];
        return isValidLayoutModelJson(serverLayout) ? serverLayout : null;
      }
      const parsed = JSON.parse(raw);
      if (isValidLayoutModelJson(parsed)) {
        return parsed;
      }
      const serverLayout = workspaceLayouts[activeIndex];
      return isValidLayoutModelJson(serverLayout) ? serverLayout : null;
    } catch {
      const serverLayout = workspaceLayouts[activeIndex];
      return isValidLayoutModelJson(serverLayout) ? serverLayout : null;
    }
  }, [activeIndex, workspaceLayouts]);

  const savedLayoutSessionIds = useMemo(
    () => listSessionIdsInLayoutJson(savedLayoutModel),
    [savedLayoutModel],
  );

  const hasSavedLayoutState = savedLayoutModel != null;
  const savedLayoutHasValidSessionTab = useMemo(
    () => savedLayoutSessionIds.some((sessionId) => sessions.some((session) => session.id === sessionId)),
    [savedLayoutSessionIds, sessions],
  );

  // Re-fetch sessions filtered to the active workspace whenever it changes.
  // On the first app load in workspace 0, probe whether the installation is empty
  // before seeding the first-launch demo.
  useEffect(() => {
    if (!workspacesLoaded) {
      return;
    }

    let cancelled = false;

    void (async () => {
      await fetchSessions({ workspace_id: activeIndex });
      if (cancelled) {
        return;
      }

      const state = useSessionStore.getState();
      if (state.error) {
        return;
      }

      setLoadedWorkspaceSessionsIndex(activeIndex);

      if (state.sessions.length > 0) {
        return;
      }

      if (activeIndex !== 0 || initialInstallProbeRef.current) {
        return;
      }
      if (liveTradingEnabled() && parseLiveLink(window.location.search)) {
        return; // the person came for a Live book: the first script waits for the next start
      }

      try {
        initialInstallProbeRef.current = true;
        const allSessions = await listSessions();
        const hasValidActiveSession =
          state.activeSessionId != null &&
          state.sessions.some((session) => session.id === state.activeSessionId);
        if (cancelled || allSessions.length > 0 || hasValidActiveSession || state.sessions.length > 0) {
          return;
        }

        // A fresh install opens a runnable RTS script on a small bundled dataset.
        const created = await createStarterScriptSession(0);
        if (!cancelled) {
          setLoadedWorkspaceSessionsIndex(activeIndex);
          handleOpenSession(created.id, created.name ?? UNTITLED_SCRIPT);
        }
      } catch {
        initialInstallProbeRef.current = false;
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [activeIndex, fetchSessions, handleOpenSession, workspacesLoaded]);

  useEffect(() => {
    if (!workspacesLoaded || sessionsLoading || visibleSessions.length === 0) {
      return;
    }

    const activeSessionExists =
      activeSessionId != null &&
      visibleSessions.some((session) => session.id === activeSessionId);

    if (activeSessionId && !activeSessionExists) {
      const firstSession = visibleSessions[0];
      handleOpenSession(firstSession.id, firstSession.name ?? UNTITLED_SCRIPT);
      return;
    }

    if (
      !activeSessionId &&
      (
        !hasSavedLayoutState ||
        savedLayoutSessionIds.length === 0 ||
        !savedLayoutHasValidSessionTab
      )
    ) {
      const firstSession = visibleSessions[0];
      handleOpenSession(firstSession.id, firstSession.name ?? UNTITLED_SCRIPT);
    }
  }, [
    activeSessionId,
    handleOpenSession,
    hasSavedLayoutState,
    savedLayoutHasValidSessionTab,
    savedLayoutSessionIds.length,
    visibleSessions,
    sessionsLoading,
    workspacesLoaded,
  ]);

  useEffect(() => {
    if (!activeSessionId || loadedWorkspaceSessionsIndex !== activeIndex) {
      setCurrentDataSource(null);
      return;
    }

    let cancelled = false;

    void (async () => {
      try {
        const session = await getSession(activeSessionId);
        if (!cancelled) {
          setCurrentDataSource(session.data_source ?? null);
        }
      } catch {
        if (!cancelled) {
          setCurrentDataSource(null);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [activeIndex, activeSessionId, loadedWorkspaceSessionsIndex]);

  const handleOpenCompare = useCallback((sessionId: string) => {
    flexRef.current?.addCompareTab(sessionId);
  }, []);

  useEffect(() => {
    const handleCompareRuns = (event: Event) => {
      const detail = (event as CustomEvent<{
        sessionId?: string;
        selectedRunIds?: string[];
        runs?: Array<{ sessionId?: string; runId?: string }>;
      }>).detail;

      // Prefer the cross-session pair shape; fall back to the legacy
      // single-session { sessionId, selectedRunIds } shape.
      const pairs: Array<{ sessionId: string; runId: string }> = [];
      if (Array.isArray(detail?.runs)) {
        for (const r of detail.runs) {
          if (typeof r?.sessionId === "string" && typeof r?.runId === "string") {
            pairs.push({ sessionId: r.sessionId, runId: r.runId });
          }
        }
      } else if (detail?.sessionId && Array.isArray(detail.selectedRunIds)) {
        for (const runId of detail.selectedRunIds) {
          if (typeof runId === "string") {
            pairs.push({ sessionId: detail.sessionId, runId });
          }
        }
      }

      if (pairs.length === 0) {
        return;
      }

      // B4: the selection is store state the Compare tab reads, not a one-shot
      // hand-off that a double-mounted effect could consume and lose.
      useCompareStore.getState().setRuns(GLOBAL_SCOPE, pairs);
      flexRef.current?.addCompareTab();
    };

    window.addEventListener("photondesk:compare-runs", handleCompareRuns as EventListener);
    return () => {
      window.removeEventListener("photondesk:compare-runs", handleCompareRuns as EventListener);
    };
  }, [handleOpenCompare]);

  // Open a session tab in response to the Recent Runs overview row click.
  useEffect(() => {
    const handleOpenSessionEvent = (event: Event) => {
      const detail = (event as CustomEvent<{ sessionId?: string; name?: string; runId?: string }>).detail;
      if (!detail?.sessionId) return;
      const { sessionId, runId } = detail;
      handleOpenSession(sessionId, detail.name ?? UNTITLED_SCRIPT);
      // Open-at-run: the SessionTab mounts asynchronously, so once it's up,
      // dispatch a scoped select-run so it shows THIS run (not just its latest).
      if (runId) {
        window.requestAnimationFrame(() => {
          window.dispatchEvent(
            new CustomEvent("photondesk:select-run", { detail: { sessionId, runId } }),
          );
        });
      }
    };
    window.addEventListener("photondesk:open-session", handleOpenSessionEvent as EventListener);
    return () => {
      window.removeEventListener("photondesk:open-session", handleOpenSessionEvent as EventListener);
    };
  }, [handleOpenSession]);

  const handleCreateBlank = useCallback(async () => {
    const store = useSessionStore.getState();
    const created = await store.createSession(createWorkingSessionDraft(activeIndex));
    handleOpenSession(created.id, created.name ?? UNTITLED_SCRIPT);
  }, [activeIndex, handleOpenSession]);

  const handleCreateFromTemplate = useCallback(async (templateId: string) => {
    const template = TEMPLATE_CATALOG.find((entry) => entry.id === templateId);
    if (!template) {
      return;
    }

    const store = useSessionStore.getState();
    const created = await store.createSession(buildSessionCreateFromTemplate(template, activeIndex));
    handleOpenSession(created.id, created.name ?? UNTITLED_SCRIPT);
  }, [activeIndex, handleOpenSession]);

  const handleDuplicateCurrent = useCallback(async () => {
    const sessionId = activeSessionId ?? activeSessionIdRef.current;
    if (!sessionId) {
      return;
    }

    const clone = await cloneSession(sessionId);
    handleOpenSession(clone.id, clone.name ?? UNTITLED_SCRIPT);
  }, [activeSessionId, cloneSession, handleOpenSession]);

  const handleRunCurrent = useCallback(async () => {
    const sessionId = activeSessionId ?? activeSessionIdRef.current;
    if (!sessionId) {
      return;
    }

    const targetSession = visibleSessions.find((session) => session.id === sessionId);
    if (!targetSession) {
      return;
    }

    handleOpenSession(targetSession.id, targetSession.name ?? UNTITLED_SCRIPT);
    window.requestAnimationFrame(() => {
      window.dispatchEvent(new CustomEvent("photondesk:run-session", {
        detail: { sessionId: targetSession.id },
      }));
    });
  }, [activeSessionId, handleOpenSession, visibleSessions]);

  // X1: flip the active session between Guided and Source editors. Focuses the
  // target session (so the SessionTab is mounted) then dispatches a scoped
  // toggle event, mirroring handleRunCurrent.
  const handleToggleEditorMode = useCallback(() => {
    const sessionId = activeSessionId ?? activeSessionIdRef.current;
    if (!sessionId) {
      return;
    }
    const targetSession = visibleSessions.find((session) => session.id === sessionId);
    if (targetSession) {
      handleOpenSession(targetSession.id, targetSession.name ?? UNTITLED_SCRIPT);
    }
    window.requestAnimationFrame(() => {
      window.dispatchEvent(new CustomEvent("photondesk:toggle-editor-mode", {
        detail: { sessionId },
      }));
    });
  }, [activeSessionId, handleOpenSession, visibleSessions]);

  // X1: editor-mode toggle keybinding. Registered here (not in the main
  // shortcuts map above) because handleToggleEditorMode depends on handlers
  // declared after that map.
  const editorModeShortcuts = useMemo(
    () => ({ [getKeys("toggleEditorMode")]: handleToggleEditorMode }),
    [getKeys, handleToggleEditorMode],
  );
  useKeyboardShortcuts(editorModeShortcuts);

  const handleNextTab = useCallback(() => {
    flexRef.current?.selectNextTab();
  }, []);

  const handlePrevTab = useCallback(() => {
    flexRef.current?.selectPrevTab();
  }, []);

  const handleOpenDataExplorer = useCallback(() => {
    flexRef.current?.addDataExplorerTab();
  }, []);

  const handleOpenLive = useCallback(() => {
    flexRef.current?.addLiveDashboardTab();
  }, []);
  useEffect(() => { // "Trade" started a script, or sends the person to connect a broker
    const handler = (e: Event) => {
      handleOpenLive();
      const started = (e as CustomEvent<string | null>).detail;
      if (started) void useLiveStore.getState().openLink({ deploymentId: started, tab: null, date: null });
      else useLiveStore.getState().selectDeployment(null);
    };
    window.addEventListener("photondesk:open-live", handler);
    return () => window.removeEventListener("photondesk:open-live", handler);
  }, [handleOpenLive]);
  // The Live button and palette item show in a copy with the live part.
  const hasLive = useLiveInstalled(liveTradingEnabled());

  const handleOpenReconciliation = useCallback(() => {
    flexRef.current?.addReconciliationTab();
  }, []);

  // A daily digest link (?view=live&deployment=...&tab=account&date=...): once the
  // layout and the workspace's sessions have settled, open or select the Live tab
  // with the existing layout operation and select that deployment, view and day.
  const sessionsError = useSessionStore((s) => s.error);
  const liveLinkHandledRef = useRef(false);
  useEffect(() => {
    if (liveLinkHandledRef.current || !(layoutReady || isPhone) || !workspacesLoaded || sessionsLoading) return;
    if (loadedWorkspaceSessionsIndex !== activeIndex && !sessionsError) return;
    liveLinkHandledRef.current = true;
    const link = parseLiveLink(window.location.search);
    if (!link || !liveTradingEnabled()) return;
    window.requestAnimationFrame(() => {
      flexRef.current?.addLiveDashboardTab();
      const live = useLiveStore.getState();
      if ("error" in link) live.setLinkError(link.error);
      else void live.openLink(link);
    });
  }, [activeIndex, isPhone, layoutReady, loadedWorkspaceSessionsIndex, sessionsError, sessionsLoading, workspacesLoaded]);
  useRunAnnouncements();
  useUrlViewRestore({
    ready: layoutReady && workspacesLoaded && !sessionsLoading
      && (loadedWorkspaceSessionsIndex === activeIndex || !!sessionsError),
    activeWorkspace: activeIndex,
    switchWorkspace: handleWorkspaceChange,
  });
  // Plan 5.2 / G6: agents see this window and may steer it.
  useGuiStateReporter();
  useAgentFollow({
    ready: (layoutReady || isPhone) && workspacesLoaded && !sessionsLoading
      && (loadedWorkspaceSessionsIndex === activeIndex || !!sessionsError),
    activeWorkspace: activeIndex,
    switchWorkspace: handleWorkspaceChange,
  });

  const handleOpenRecentRuns = useCallback(() => {
    flexRef.current?.addRecentRunsTab();
  }, []);

  // X4: open the browsable Template Gallery tab.
  const handleOpenTemplateGallery = useCallback(() => {
    flexRef.current?.addTemplateGalleryTab();
  }, []);

  // X2: reopen the Getting Started (Welcome) tab. Available from the command
  // palette and the persistent footer so onboarding is never a dead end.
  const handleOpenGettingStarted = useCallback(() => {
    flexRef.current?.addWelcomeTab();
  }, []);

  // X11: open a sweep's results tab from the command palette.
  const handleOpenSweepResults = useCallback(
    (sweepId: string) => {
      if (!activeSessionId) return;
      flexRef.current?.addSweepResultsTab(activeSessionId, sweepId);
    },
    [activeSessionId],
  );

  // Open the Research/Optimize workspace for a given (session, optimization).
  // sessionId is explicit so a launcher can target a non-active session.
  const handleOpenOptimize = useCallback(
    (sessionId: string, optimizationId: string) => {
      if (!sessionId) return;
      flexRef.current?.addOptimizeTab(sessionId, optimizationId);
    },
    [],
  );

  // L7: jump directly to the Nth tab in the active tabset (1-based for the
  // user; 0-based for FlexLayout).
  const handleJumpToTab = useCallback((oneBased: number) => {
    flexRef.current?.selectTabByIndex(oneBased - 1);
  }, []);

  // L7: leader-key chord navigation (vim / VS Code "g g" style). Press `g`,
  // then a follow key: digits jump to tab N, letters open a destination tab.
  // Registered here (not in the main shortcuts map above) because the handlers
  // it composes are declared after that map.
  const navChords = useMemo(() => {
    const map: Record<string, () => void> = {
      r: handleOpenRecentRuns,
      d: handleOpenDataExplorer,
      t: handleOpenTemplateGallery,
      h: handleOpenGettingStarted,
    };
    for (let n = 1; n <= NAV_TAB_DIGITS; n++) {
      map[String(n)] = () => handleJumpToTab(n);
    }
    return map;
  }, [
    handleOpenRecentRuns,
    handleOpenDataExplorer,
    handleOpenTemplateGallery,
    handleOpenGettingStarted,
    handleJumpToTab,
  ]);
  useChordShortcuts({ leader: NAV_LEADER, chords: navChords });

  // Allow opening the Recent Runs tab via a global event (e.g., activity bar).
  useEffect(() => {
    const handler = () => handleOpenRecentRuns();
    window.addEventListener("photondesk:open-recent-runs", handler);
    return () => window.removeEventListener("photondesk:open-recent-runs", handler);
  }, [handleOpenRecentRuns]);

  // Open the Research/Optimize workspace from a scoped event (the OptimizeCreator
  // launcher dispatches this when an optimization is created, rather than
  // threading a ref through the FlexLayout tab tree).
  useEffect(() => {
    const handler = (e: Event) => {
      const detail = (e as CustomEvent<{ sessionId?: string; optimizationId?: string }>).detail;
      if (detail?.sessionId && detail?.optimizationId) {
        handleOpenOptimize(detail.sessionId, detail.optimizationId);
      }
    };
    window.addEventListener("photondesk:open-optimize", handler);
    return () => window.removeEventListener("photondesk:open-optimize", handler);
  }, [handleOpenOptimize]);

  // A sweep's results from a run list ("Open results" on the sweep's row).
  useEffect(() => {
    const handler = (e: Event) => {
      const detail = (e as CustomEvent<{ sessionId?: string; sweepId?: string }>).detail;
      if (detail?.sessionId && detail?.sweepId) {
        flexRef.current?.addSweepResultsTab(detail.sessionId, detail.sweepId);
      }
    };
    window.addEventListener("photondesk:open-sweep", handler);
    return () => window.removeEventListener("photondesk:open-sweep", handler);
  }, []);

  // X4: the Template Gallery "Use" button dispatches a scoped event so it can
  // create a session via the shared template handler without prop-threading
  // through the FlexLayout tab tree.
  useEffect(() => {
    const handler = (e: Event) => {
      const templateId = (e as CustomEvent<{ templateId?: string }>).detail?.templateId;
      if (templateId) void handleCreateFromTemplate(templateId);
    };
    window.addEventListener("photondesk:create-from-template", handler);
    return () => window.removeEventListener("photondesk:create-from-template", handler);
  }, [handleCreateFromTemplate]);

  // X4: open the Template Gallery from the New-Portfolio menu (which dispatches
  // this event rather than threading a new prop through the sidebar tree).
  useEffect(() => {
    const handler = () => handleOpenTemplateGallery();
    window.addEventListener("photondesk:open-template-gallery", handler);
    return () => window.removeEventListener("photondesk:open-template-gallery", handler);
  }, [handleOpenTemplateGallery]);

  const handleLayoutChange = useCallback((layoutJson: IJsonModel) => {
    setWorkspaceLayout(activeIndex, layoutJson as unknown as Record<string, unknown>);
    scheduleWorkspaceSave();
  }, [activeIndex, scheduleWorkspaceSave, setWorkspaceLayout]);

  // Live shortcut hint for a binding id — derived from the store so it can
  // never drift from the actual (rebindable) keybinding.
  const hint = useCallback(
    (id: string) => {
      const display = formatKeysForDisplay(getKeys(id));
      return display || undefined;
    },
    [getKeys],
  );

  const paletteCommands = useMemo<Command[]>(() => {
    const hasActiveSession = activeSessionId != null;
    const commands: Command[] = [];

    // Run the current session.
    if (hasActiveSession) {
      commands.push({
        id: "run-current",
        label: "Run (current script)",
        action: () => { void handleRunCurrent(); },
        shortcut: hint("run"),
        keywords: ["run", "backtest", "execute"],
      });
      // X1: flip between the guided and raw-source editors.
      commands.push({
        id: "toggle-editor-mode",
        label: "Toggle Editor Mode (Guided/Source)",
        action: handleToggleEditorMode,
        shortcut: hint("toggleEditorMode"),
        keywords: ["guided", "source", "editor", "dsl", "raw", "mode"],
      });
    }

    // Create work.
    commands.push({
      id: "new-rts-script",
      label: "New RTS Script…",
      action: () => window.dispatchEvent(new CustomEvent(NEW_RTS_EVENT)),
      keywords: ["create", "rts", "realtest", "script", "file"],
    });
    commands.push({
      id: "open-file",
      label: "Open file…",
      action: () => {},
      keywords: ["open", "file", "script", "rts", "library", "folder"],
      // The files of the library folders, or any script by its whole path.
      submenu: (typed) => {
        const pasted = wholePath(typed);
        const files = pasted ? [{ root: null, path: pasted, fullPath: pasted }] : ownFiles;
        return files.map((file) => ({
          id: `file-${file.fullPath}`,
          label: pasted ? typed : file.path,
          shortcut: file.root?.label ?? "Open this file",
          action: () => {
            openLibraryFile(file.root, file.path, handleOpenSession)
              .catch((err) => window.alert(`Could not open ${file.path}: ${errorText(err)}`));
          },
        }));
      },
    });
    commands.push({
      id: "new-portfolio-test",
      label: "New PTS Script",
      action: () => {
        const store = useSessionStore.getState();
        store.createSession(createWorkingSessionDraft(activeIndex)).then((s) => {
          handleOpenSession(s.id, s.name ?? UNTITLED_SCRIPT);
        });
      },
      keywords: ["create", "blank"],
    });
    commands.push({
      id: "new-from-template",
      label: "New from Template…",
      action: () => {},
      keywords: ["create", "template", "example", "starter"],
      submenu: () =>
        TEMPLATE_CATALOG.map((template) => ({
          id: `template-${template.id}`,
          label: template.title,
          keywords: template.tags,
          action: () => { void handleCreateFromTemplate(template.id); },
        })),
    });
    commands.push({
      id: "browse-templates",
      label: "Browse Templates…",
      action: handleOpenTemplateGallery,
      keywords: ["template", "gallery", "examples", "browse", "starter", "rsi", "atr", "momentum"],
    });

    // Navigation / panels.
    commands.push({ id: "open-recent-runs", label: "Open Compare (all runs)", action: handleOpenRecentRuns, keywords: ["runs", "history", "overview", "cross-session", "recent", "compare"] });
    commands.push({ id: "open-data-explorer", label: "Open Data Explorer", action: handleOpenDataExplorer, keywords: ["data", "files"] });
    commands.push({ id: "open-reconciliation", label: "Open Reconciliation (RealTest files)", action: handleOpenReconciliation, keywords: ["recon", "reconciliation", "realtest", "ratchet", "compare", "artifact"] });
    if (hasLive) {
      commands.push({ id: "open-live", label: "Open Live Trading", action: handleOpenLive, keywords: ["live", "trading", "deploy"] });
    }
    if (embeddedAgentAvailable) {
      commands.push({ id: "toggle-agent", label: "Toggle Agent Panel", action: () => setAgentVisible((v) => !v), shortcut: hint("agent"), keywords: ["chat", "ai"] });
    }

    // Compare the current session.
    if (hasActiveSession) {
      commands.push({
        id: "compare-current",
        label: "Compare…",
        action: () => { if (activeSessionId) handleOpenCompare(activeSessionId); },
        keywords: ["compare", "diff", "runs"],
      });
    }

    // X11: open a sweep's results for the active session (only when it has any).
    if (hasActiveSession && sessionSweeps.length > 0) {
      commands.push({
        id: "open-sweep-results",
        label: "Open Sweep Results…",
        action: () => {},
        keywords: ["sweep", "parameter", "optimization", "grid", "results"],
        submenu: () =>
          sessionSweeps.map((sweep) => ({
            id: `sweep-${sweep.id}`,
            label: `Sweep ${sweep.id.slice(0, 6)} — ${sweep.status} (${sweep.completed_runs}/${sweep.total_runs})`,
            keywords: ["sweep", sweep.status],
            action: () => handleOpenSweepResults(sweep.id),
          })),
      });
    }

    // Start a NEW optimization for the active session. Always available (not
    // gated on existing optimizations) so a fresh session can reach the
    // OptimizeCreator launcher and open its first OptimizeTab.
    if (hasActiveSession && activeSessionId) {
      commands.push({
        id: "new-optimization",
        label: "New Optimization…",
        action: () => {
          window.dispatchEvent(
            new CustomEvent("photondesk:new-optimization", {
              detail: { sessionId: activeSessionId },
            }),
          );
        },
        keywords: ["optimize", "optimization", "research", "overfit", "wfo", "dsr", "pbo", "new"],
      });
    }

    // Open a Research/Optimize workspace for the active session (only when it
    // has any optimizations).
    if (hasActiveSession && activeSessionId && sessionOptimizations.length > 0) {
      commands.push({
        id: "open-optimization",
        label: "Open Optimization…",
        action: () => {},
        keywords: ["optimize", "optimization", "research", "overfit", "wfo", "leaderboard"],
        submenu: () =>
          sessionOptimizations.map((opt) => ({
            id: `optimization-${opt.id}`,
            label: `Optimize ${opt.id.slice(0, 6)} — ${opt.status} (${opt.completed_trials}/${opt.total_trials})`,
            keywords: ["optimize", opt.status],
            action: () => handleOpenOptimize(activeSessionId, opt.id),
          })),
      });
    }

    // Go to an existing session (sub-list).
    commands.push({
      id: "go-to-session",
      label: "Go to script…",
      action: () => {},
      keywords: ["switch", "open", "jump", "session", "portfolio"],
      submenu: () => {
        const sessionList = visibleSessions.length > 0 ? visibleSessions : sessions;
        return sessionList.map((session) => ({
          id: `goto-${session.id}`,
          label: session.name ?? UNTITLED_SCRIPT,
          keywords: ["session"],
          action: () => handleOpenSession(session.id, session.name ?? UNTITLED_SCRIPT),
        }));
      },
    });

    // Workspace switching (live hints).
    commands.push(
      { id: "workspace-1", label: "Switch to Workspace 1", action: () => handleWorkspaceChange(0), shortcut: hint("workspace1"), keywords: ["switch"] },
      { id: "workspace-2", label: "Switch to Workspace 2", action: () => handleWorkspaceChange(1), shortcut: hint("workspace2"), keywords: ["switch"] },
      { id: "workspace-3", label: "Switch to Workspace 3", action: () => handleWorkspaceChange(2), shortcut: hint("workspace3"), keywords: ["switch"] },
      { id: "workspace-4", label: "Switch to Workspace 4", action: () => handleWorkspaceChange(3), shortcut: hint("workspace4"), keywords: ["switch"] },
    );

    // Tab navigation (live hints).
    commands.push(
      { id: "next-tab", label: "Next Tab", action: handleNextTab, shortcut: hint("nextTab"), keywords: ["tab", "navigate", "cycle"] },
      { id: "prev-tab", label: "Previous Tab", action: handlePrevTab, shortcut: hint("prevTab"), keywords: ["tab", "navigate", "cycle"] },
    );

    // Help / onboarding.
    commands.push({ id: "getting-started", label: "Help: Getting Started", action: handleOpenGettingStarted, keywords: ["help", "welcome", "onboarding", "guide", "intro", "getting started"] });

    // Keyboard cheatsheet.
    commands.push({ id: "show-shortcuts", label: "Show Keyboard Shortcuts", action: () => setCheatsheetOpen(true), shortcut: "Shift+?", keywords: ["help", "keys", "cheatsheet"] });

    return commands;
  }, [
    activeIndex,
    activeSessionId,
    visibleSessions,
    sessions,
    ownFiles,
    sessionSweeps,
    sessionOptimizations,
    hint,
    handleRunCurrent,
    handleToggleEditorMode,
    handleCreateFromTemplate,
    handleOpenCompare,
    handleOpenDataExplorer,
    handleOpenLive,
    hasLive,
    handleOpenReconciliation,
    handleOpenRecentRuns,
    handleOpenTemplateGallery,
    handleOpenGettingStarted,
    handleOpenSweepResults,
    handleOpenOptimize,
    handleNextTab,
    handlePrevTab,
    handleWorkspaceChange,
    handleOpenSession,
    embeddedAgentAvailable,
  ]);

  const workspaceKey = `workspace-${activeIndex}`;

  if (isPhone) {
    return (
      <div className="h-[100dvh] w-screen overflow-hidden bg-slate-950 text-slate-300">
        <PhoneShell
          sessions={visibleSessions}
          loading={sessionsLoading || loadedWorkspaceSessionsIndex !== activeIndex}
          activeSessionId={activeSessionId}
          onSelectSession={setActiveSession}
          workspaceNames={workspaceNames}
          activeWorkspace={activeIndex}
          onWorkspaceChange={handleWorkspaceChange}
          hasLive={hasLive}
        />
        <AgentConnectDialog />
        <AgentFollowPrompt />
      </div>
    );
  }

  return (
    <div className="h-screen w-screen bg-slate-950 text-slate-300 flex flex-col overflow-hidden">
      <div className="flex-1 flex min-h-0 overflow-hidden">
      <ActivityBar
        activeMode={sidebarMode}
        onModeChange={(mode) => {
          if (mode === sidebarMode && !sidebarCollapsed) {
            setSidebarCollapsed(true);
          } else {
            setSidebarMode(mode);
            setSidebarCollapsed(false);
          }
        }}
        activeWorkspace={activeIndex}
        onWorkspaceChange={handleWorkspaceChange}
        workspaceNames={workspaceNames}
        onRenameWorkspace={handleRenameWorkspace}
        onOpenLive={hasLive ? handleOpenLive : undefined}
        liveOpen={liveOpen}
        onOpenRecentRuns={handleOpenRecentRuns}
      />
      <SidebarPanel
        mode={sidebarMode}
        collapsed={sidebarCollapsed}
        onOpenSession={handleOpenSession}
        onOpenCompare={handleOpenCompare}
        onRunCurrent={handleRunCurrent}
        onOpenDataExplorer={handleOpenDataExplorer}
        activeWorkspace={activeIndex}
        sessions={visibleSessions}
        loading={sessionsLoading || loadedWorkspaceSessionsIndex !== activeIndex}
        activeSessionId={activeSessionId}
        currentDataSource={currentDataSource}
        onCreateBlank={handleCreateBlank}
        onCreateFromTemplate={handleCreateFromTemplate}
        onDuplicateCurrent={handleDuplicateCurrent}
      />
      <div className="flex-1 relative min-w-0 min-h-0">
        <div className="absolute top-1 right-1 z-50">
          <RunQueueIndicator />
        </div>
        <FlexLayoutContainer
          key={workspaceKey}
          ref={flexRef}
          workspaceKey={workspaceKey}
          initialModelJson={workspaceLayouts[activeIndex]}
          validSessionIds={!sessionsLoading && loadedWorkspaceSessionsIndex === activeIndex
            ? visibleSessions.map((session) => session.id)
            : undefined}
          fallbackSessionTab={activeSession ? {
            id: activeSession.id,
            name: activeSession.name ?? UNTITLED_SCRIPT,
          } : null}
          onReady={() => setLayoutReady(true)}
          onModelJsonChange={handleLayoutChange}
          onSessionFocusChange={handleSessionFocusChange}
          onLiveFocusChange={setLiveOpen}
        />
      </div>
      {embeddedAgentAvailable && (
        <AgentPanel
          visible={agentVisible}
          onToggle={() => setAgentVisible((v) => !v)}
          sessionId={activeSessionId}
          sessionName={activeSession?.name ?? null}
        />
      )}
      </div>
      <div className="flex">
        <div className="min-w-0 flex-1">
          <ShortcutFooter
            onOpenGettingStarted={handleOpenGettingStarted}
            onOpenShortcuts={() => setCheatsheetOpen(true)}
            showAgent={embeddedAgentAvailable}
          />
        </div>
        <AgentConnectButton />
      </div>
      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        commands={paletteCommands}
      />
      <KeyboardCheatsheet
        open={cheatsheetOpen}
        onClose={() => setCheatsheetOpen(false)}
        showAgent={embeddedAgentAvailable}
      />
      <SourceDiffDialog />
      <NewRtsScriptDialog />
      <AgentConnectDialog />
      <AgentFollowPrompt />
    </div>
  );
}
