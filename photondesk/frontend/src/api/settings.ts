import { apiGet, apiPut } from "./client";

/** A default dataset as stored: {kind: csv | parquet | flexdata, path, ...}. */
export interface DefaultDataSpec {
  kind: string;
  path?: string;
  origin?: string;
  [key: string]: unknown;
}

export interface DefaultDataState {
  /** The saved default_data setting (null when unset). */
  default_data: DefaultDataSpec | null;
  /** What a run uses now; PHOTONTEST_DEFAULT_DATA wins over the setting (see `origin`). */
  effective: DefaultDataSpec | null;
  /** Why the default data cannot be used, if it cannot. */
  error: string | null;
}

/** Fired after the default data changes, so open RTS scripts check again. */
export const DEFAULT_DATA_CHANGED_EVENT = "photondesk:default-data-changed";
/** Opens Settings with the default-data picker highlighted. */
export const SHOW_DEFAULT_DATA_EVENT = "photondesk:show-default-data";

export async function getDefaultData(): Promise<DefaultDataState> {
  return apiGet<DefaultDataState>("/settings/default-data");
}

/** Save a CSV / Parquet file (or CSV folder) as the default data; null clears it. */
export async function setDefaultData(path: string | null): Promise<DefaultDataState> {
  const state = await apiPut<DefaultDataState>("/settings/default-data", { path });
  window.dispatchEvent(new CustomEvent(DEFAULT_DATA_CHANGED_EVENT));
  return state;
}

/** Show Settings with the default-data picker highlighted (a blocked Run points here). */
export function openDefaultDataSetting(): void {
  window.dispatchEvent(new CustomEvent("photondesk:switch-sidebar", { detail: { mode: "settings" } }));
  // The Settings panel mounts on the next frame; then it hears the request.
  window.requestAnimationFrame(() => window.dispatchEvent(new CustomEvent(SHOW_DEFAULT_DATA_EVENT)));
}

/** The evening run by itself (`photontest evening --auto`). */
export interface EveningState {
  on: boolean;
  /** Its next start, in words. */
  next: string | null;
  /** Where its messages go; the address itself is a secret and stays on the computer. */
  host: string | null;
  /** A message did not go out yet. */
  unsent: boolean;
  /** It has a script to run. */
  ready: boolean;
  page: string | null;
  said?: string;
}

export const getEvening = () => apiGet<EveningState>("/settings/evening");

export const setEvening = (on: boolean, address?: string) => apiPut<EveningState>("/settings/evening", { on, ...(address ? { address } : {}) });
