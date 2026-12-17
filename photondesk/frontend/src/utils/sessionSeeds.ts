import type { SessionCreate } from "@/types/session";
import { buildBlankPortfolioDraft } from "@/templates/sessionFactory";

export function createWorkingSessionDraft(workspaceId: number): SessionCreate {
  return buildBlankPortfolioDraft(workspaceId);
}
