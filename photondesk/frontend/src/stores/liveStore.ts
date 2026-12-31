// frontend/src/stores/liveStore.ts
// The Live page's one reading (every PhotonLive with its accounts and scripts) and what is open on it.

import { create } from "zustand";
import type { LiveOverview, OverviewDaemon } from "@/types/live";
import * as api from "@/api/live";

interface LiveState {
  /** Every PhotonLive this app reads; one that does not answer now keeps its last rows. */
  overview: LiveOverview | null;
  overviewError: string | null;
  /** The PhotonLive the open script is on (null: the backend's default). */
  selectedDaemon: string | null;
  selectedDeploymentId: string | null;
  /** Account state shown: null = latest recorded, else a saved daily digest day. */
  accountStateDate: string | null;
  /** The tab a link asked for; kept until the user picks a tab or another script, so a remount still honours it. */
  requestedTab: string | null;
  /** A link that could not be followed, shown instead of another account or day. */
  linkError: string | null;
  /** "Pause all" failed, or what it could not pause. */
  notice: string | null;

  fetchOverview: () => Promise<void>;
  openDeployment: (daemon: string, deploymentId: string) => void;
  selectDeployment: (id: string | null) => void;
  setAccountStateDate: (date: string | null) => void;
  openLink: (link: { deploymentId: string; tab: string | null; date: string | null }) => Promise<void>;
  clearRequestedTab: () => void;
  setLinkError: (message: string | null) => void;
  setNotice: (message: string | null) => void;
  /** Pause everything on one PhotonLive, or allow orders again. */
  pauseAll: (daemon: string, active: boolean) => Promise<void>;
  enableDeployment: (id: string, reason?: string, fingerprint?: string) => Promise<void>;
  disableDeployment: (id: string, reason?: string) => Promise<void>;
  deleteDeployment: (id: string) => Promise<void>;
}

const chosen = (s: LiveState): OverviewDaemon | undefined =>
  s.overview?.daemons.find((daemon) => daemon.name === s.selectedDaemon) ?? s.overview?.daemons[0];

/** Since when the open script's PhotonLive does not answer: the pages keep the last data. */
export const lostSince = (s: LiveState): number | null => {
  const daemon = chosen(s);
  return daemon && !daemon.available && !daemon.busy ? daemon.answeredAt ?? null : null;
};

export const useLiveStore = create<LiveState>((set, get) => ({
  overview: null,
  overviewError: null,
  selectedDaemon: null,
  selectedDeploymentId: null,
  accountStateDate: null,
  requestedTab: null,
  linkError: null,
  notice: null,

  fetchOverview: async () => {
    try {
      const now = await api.getLiveOverview();
      const before = get().overview?.daemons ?? [];
      const daemons = now.daemons.map((daemon) => {
        if (daemon.available) return { ...daemon, answeredAt: Date.now() };
        const last = before.find((row) => row.name === daemon.name);
        return last ? { ...last, available: false, busy: daemon.busy, faulty: daemon.faulty, error: daemon.error } : daemon;
      });
      set({ overview: { daemons }, overviewError: null });
    } catch (e) {
      set({ overviewError: (e as Error).message });
    }
  },

  openDeployment: (daemon, deploymentId) => {
    api.setLiveDaemon(daemon);
    set({ selectedDaemon: daemon });
    get().selectDeployment(deploymentId);
  },

  selectDeployment: (id) => set({ selectedDeploymentId: id, accountStateDate: null, requestedTab: null, linkError: null }),

  setAccountStateDate: (date) => set({ accountStateDate: date }),

  openLink: async ({ deploymentId, tab, date }) => {
    set({ linkError: null });
    await get().fetchOverview();
    const daemons = get().overview?.daemons ?? [];
    const home = daemons.find((daemon) =>
      [...daemon.scripts.map((row) => row.id), ...daemon.deployments.map((row) => row.deployment_id)].includes(deploymentId));
    // One PhotonLive: it is there, also while it does not answer. Of several, never another one's script.
    if (!home && daemons.length > 1) {
      set({ linkError: `${deploymentId} is on none of your PhotonLive computers.`, selectedDeploymentId: null });
      return;
    }
    const daemon = home?.name ?? daemons[0]?.name ?? null;
    api.setLiveDaemon(daemon);
    set({ selectedDaemon: daemon, selectedDeploymentId: deploymentId, requestedTab: tab, accountStateDate: date });
  },

  clearRequestedTab: () => set({ requestedTab: null }),

  setLinkError: (message) => set({ linkError: message }),

  setNotice: (message) => set({ notice: message }),

  pauseAll: async (daemon, active) => {
    set({ notice: null });
    try {
      const { errors } = await api.toggleKillSwitch(active, daemon);
      if (errors.length) set({ notice: `No new run starts, but these could not be paused and may still trade: ${errors.join("; ")}` });
    } finally {
      await get().fetchOverview();
    }
  },

  enableDeployment: async (id, reason, fingerprint) => {
    await api.enableDeployment(id, reason, fingerprint);
    await get().fetchOverview();
  },

  disableDeployment: async (id, reason) => {
    await api.disableDeployment(id, reason);
    await get().fetchOverview();
  },

  deleteDeployment: async (id) => {
    await api.deleteDeployment(id);
    if (get().selectedDeploymentId === id) set({ selectedDeploymentId: null });
    await get().fetchOverview();
  },
}));
