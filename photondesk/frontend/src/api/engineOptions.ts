import { apiGet } from "./client";
import type { EngineOptionField, EngineOptionsSchema } from "@/types/engineOptions";

export async function getEngineOptionsSchema(): Promise<EngineOptionsSchema> {
  return apiGet<EngineOptionsSchema>("/engine-options/schema");
}

let pending: Promise<EngineOptionField[]> | null = null;

/** The engine-options schema, fetched once per page load; a failed load is retried next call. */
export function loadEngineOptionsSchema(): Promise<EngineOptionField[]> {
  pending ??= getEngineOptionsSchema()
    .then((payload) => payload.options)
    .catch((err: unknown) => {
      pending = null;
      throw err;
    });
  return pending;
}
