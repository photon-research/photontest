import { describe, expect, it } from "vitest";
import { completeReference } from "../rtsScriptStore";

describe("completeReference", () => {
  it("fills every list when the backend found no language guide", () => {
    expect(completeReference({ sections: [], items: {} as never, functions: [], fields: [] })).toEqual({
      sections: [],
      items: { settings: [], import: [], strategy: [], group: [] },
      functions: [],
      fields: [],
    });
    expect(completeReference(null).items.strategy).toEqual([]);
  });
});
