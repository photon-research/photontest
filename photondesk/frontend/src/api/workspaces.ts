import { apiGet, apiPut } from "./client";

export interface WorkspaceLayout {
  workspace_id: number;
  name: string;
  layout_json: Record<string, unknown> | null;
  updated_at: string | null;
}

export interface WorkspaceSaveEntry {
  workspace_id: number;
  name: string;
  layout_json: Record<string, unknown> | null;
}

export async function getWorkspaces(): Promise<WorkspaceLayout[]> {
  return apiGet<WorkspaceLayout[]>("/workspaces");
}

export async function saveWorkspaces(workspaces: WorkspaceSaveEntry[]): Promise<WorkspaceLayout[]> {
  return apiPut<WorkspaceLayout[]>("/workspaces", workspaces);
}
