import { beforeEach, vi } from "vitest";

// Plotly relies on browser layout/SVG APIs that happy-dom does not implement.
// Component tests still receive the complete trace payload for assertions;
// the built-app browser smoke exercises the real shared registry.
vi.mock("@/plotly", async () => {
  const React = await import("react");
  type PlotProps = {
    data: Array<{ line?: { color?: string } }>;
    layout?: { shapes?: unknown[] };
    onClick?: (event: unknown) => void;
  };
  const Plot = (props: PlotProps) => React.createElement("div", {
      "data-testid": "plotly-chart",
      "data-traces": JSON.stringify(props.data),
      "data-layout": JSON.stringify(props.layout ?? {}),
      "data-shapes": JSON.stringify(props.layout?.shapes ?? []),
      "data-colors": JSON.stringify(props.data.map((trace) => trace.line?.color)),
      onClick: (event: { currentTarget: { getAttribute(name: string): string | null } }) => {
        const raw = event.currentTarget.getAttribute("data-click-event");
        if (props.onClick && raw) props.onClick(JSON.parse(raw));
      },
    });
  return {
    Plot,
    Plotly: { Plots: { resize: vi.fn() } },
  };
});

// Tests must never fall through to a developer machine's network. API-focused
// suites replace this default at module scope with response-specific mocks.
globalThis.fetch = vi.fn(() =>
  Promise.reject(new Error("Unexpected network request in frontend test")),
) as typeof fetch;

beforeEach(() => {
  vi.clearAllMocks();
});
