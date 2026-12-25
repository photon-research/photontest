// frontend/src/stores/liveStore.ts

import { create } from "zustand";
import type {
  LiveStatus,
  DeploymentSummary,
  DeploymentCreateInput,
  DeploymentUpdateInput,
  LiveDaemon,
  LiveOverview,
} from "@/types/live";
import * as api from "@/api/live";

export type LiveView = "overview" | "daemon";

interface LiveState {
  /** Named daemons from the backend; the first is its default. */
  daemons: LiveDaemon[];
  /** The daemon the deployment list and detail read (null until daemons load). */
  selectedDaemon: string | null;
  /** Overview across every daemon, or one daemon's deployments; null until daemons load. */
  view: LiveView | null;
  overview: LiveOverview | null;
  overviewError: string | null;
  /** Disabled deployments are hidden unless asked for. */
  showDisabled: boolean;
  status: LiveStatus | null;
  /** When this daemon answered last. */
  answeredAt: number | null;
  deployments: DeploymentSummary[];
  selectedDeploymentId: string | null;
  loading: boolean;
  error: string | null;
  /** Account state shown: null = latest recorded, else a saved daily digest day. */
  accountStateDate: string | null;
  /** Deployment view tab a digest link asked for; kept until the user picks a tab
   *  or another deployment, so a remount of the detail view still honours it. */
  requestedTab: string | null;
  /** A digest link that could not be followed, shown instead of another account or day. */
  linkError: string | null;
  /** A kill switch change that failed, or deployments activation could not disable. */
  killSwitchWarning: string | null;

  fetchDaemons: () => Promise<void>;
  fetchOverview: () => Promise<void>;
  selectDaemon: (name: string) => void;
  /** Switch to a daemon (when needed) and select one of its deployments. */
  openDeployment: (daemon: string, deploymentId: string) => void;
  setView: (view: LiveView) => void;
  setShowDisabled: (show: boolean) => void;
  fetchStatus: () => Promise<void>;
  fetchDeployments: () => Promise<void>;
  selectDeployment: (id: string | null) => void;
  setAccountStateDate: (date: string | null) => void;
  openLink: (link: { deploymentId: string; tab: string | null; date: string | null }) => Promise<void>;
  clearRequestedTab: () => void;
  setLinkError: (message: string | null) => void;
  setKillSwitchWarning: (message: string | null) => void;
  toggleKillSwitch: (active: boolean) => Promise<void>;
  createDeployment: (data: DeploymentCreateInput) => Promise<void>;
  updateDeployment: (id: string, data: DeploymentUpdateInput) => Promise<void>;
  enableDeployment: (id: string, reason?: string, fingerprint?: string) => Promise<void>;
  disableDeployment: (id: string, reason?: string) => Promise<void>;
  haltDeployment: (id: string, reason?: string) => Promise<void>;
  deleteDeployment: (id: string) => Promise<void>;
}

/** Since when it does not answer, as after the connection to its server closed: the pages keep the last data. */
export const lostSince = (s: LiveState) => s.error !== null || !s.status?.available ? s.answeredAt : null;

export const useLiveStore = create<LiveState>((set, get) => ({
  daemons: [],
  selectedDaemon: null,
  view: null,
  overview: null,
  overviewError: null,
  showDisabled: false,
  status: null,
  answeredAt: null,
  deployments: [],
  selectedDeploymentId: null,
  loading: false,
  error: null,
  accountStateDate: null,
  requestedTab: null,
  linkError: null,
  killSwitchWarning: null,

  fetchDaemons: async () => {
    try {
      const daemons = await api.listDaemons();
      const { selectedDaemon, view } = get();
      const selected = selectedDaemon ?? daemons[0]?.name ?? null;
      api.setLiveDaemon(selected);
      // Several daemons open on the overview; one daemon keeps its familiar view.
      set({ daemons, selectedDaemon: selected, view: view ?? (daemons.length > 1 ? "overview" : "daemon") });
    } catch (e) {
      set({ daemons: [], view: get().view ?? "daemon", overviewError: (e as Error).message });
    }
  },

  fetchOverview: async () => {
    try {
      const overview = await api.getLiveOverview();
      set({ overview, overviewError: null });
    } catch (e) {
      set({ overviewError: (e as Error).message });
    }
  },

  selectDaemon: (name) => {
    if (name !== get().selectedDaemon) {
      api.setLiveDaemon(name);
      set({ selectedDaemon: name, selectedDeploymentId: null, status: null, answeredAt: null, deployments: [],
            error: null, accountStateDate: null, requestedTab: null });
      void get().fetchStatus();
      void get().fetchDeployments();
    }
    set({ view: "daemon" });
  },

  openDeployment: (daemon, deploymentId) => {
    get().selectDaemon(daemon);
    get().selectDeployment(deploymentId);
  },

  setView: (view) => set({ view }),

  setShowDisabled: (show) => set({ showDisabled: show }),

  fetchStatus: async () => {
    try {
      const status = await api.getLiveStatus();
      set((s) => status.available ? { status, answeredAt: Date.now() }
        : { status: s.answeredAt !== null && s.status ? { ...s.status, available: false } : status });
    } catch (e) {
      set({ error: (e as Error).message });
    }
  },

  fetchDeployments: async () => {
    set({ loading: true, error: null });
    try {
      const deployments = await api.listDeployments();
      set({ deployments, loading: false });
    } catch (e) {
      set({ error: (e as Error).message, loading: false });
    }
  },

  selectDeployment: (id) => set({ selectedDeploymentId: id, accountStateDate: null, requestedTab: null, linkError: null }),

  setAccountStateDate: (date) => set({ accountStateDate: date }),

  openLink: async ({ deploymentId, tab, date }) => {
    set({ requestedTab: tab, accountStateDate: date, linkError: null, view: "daemon" });
    // With several daemons, select the deployment only once its daemon is known,
    // so the link never shows another daemon's "not found" in the meantime.
    await get().fetchDaemons();
    if (get().daemons.length < 2) {
      set({ selectedDeploymentId: deploymentId, view: "daemon" });
      return;
    }
    await get().fetchOverview();
    const home = get().overview?.daemons.find((daemon) =>
      daemon.deployments.some((row) => row.deployment_id === deploymentId));
    if (!home) {
      set({ linkError: `Deployment ${deploymentId} is on none of the configured live daemons.`, requestedTab: null });
      return;
    }
    get().selectDaemon(home.name);
    set({ selectedDeploymentId: deploymentId, requestedTab: tab, accountStateDate: date });
  },

  clearRequestedTab: () => set({ requestedTab: null }),

  setLinkError: (message) => set({ linkError: message }),

  setKillSwitchWarning: (message) => set({ killSwitchWarning: message }),

  toggleKillSwitch: async (active) => {
    set({ killSwitchWarning: null });
    try {
      const result = await api.toggleKillSwitch(active);
      if (result.errors?.length) {
        set({
          killSwitchWarning:
            "Kill switch is on, but these deployments could not be disabled and may still be active: "
            + result.errors.join("; "),
        });
      }
    } catch (e) {
      set({
        killSwitchWarning: `Kill switch ${active ? "activation" : "deactivation"} failed: ${(e as Error).message}`,
      });
    } finally {
      await get().fetchStatus();
    }
  },

  createDeployment: async (data) => {
    await api.createDeployment(data);
    await get().fetchDeployments();
  },

  updateDeployment: async (id, data) => {
    await api.updateDeployment(id, data);
    await get().fetchDeployments();
  },

  enableDeployment: async (id, reason, fingerprint) => {
    await api.enableDeployment(id, reason, fingerprint);
    await get().fetchDeployments();
  },

  disableDeployment: async (id, reason) => {
    await api.disableDeployment(id, reason);
    await get().fetchDeployments();
  },

  haltDeployment: async (id, reason) => {
    await api.haltDeployment(id, reason);
    await get().fetchDeployments();
  },

  deleteDeployment: async (id) => {
    await api.deleteDeployment(id);
    const state = get();
    if (state.selectedDeploymentId === id) {
      set({ selectedDeploymentId: null });
    }
    await state.fetchDeployments();
  },
}));
