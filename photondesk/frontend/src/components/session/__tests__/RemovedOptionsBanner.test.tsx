// B17: saved sessions holding engine options removed in 0.10 show a banner on open.
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { useState } from "react";
import RemovedOptionsBanner from "../RemovedOptionsBanner";
import { defaultPortfolioConfig, type PortfolioConfig } from "@/types/portfolio";

const getSession = vi.fn();
vi.mock("@/api/sessions", () => ({ getSession: (id: string) => getSession(id) }));

function Harness({ initial, onSave }: { initial: Record<string, unknown>; onSave: (c: PortfolioConfig) => void }) {
  const [config, setConfig] = useState<PortfolioConfig>({ ...defaultPortfolioConfig(), engine_options: initial });
  return (
    <RemovedOptionsBanner
      sessionId="s1"
      config={config}
      onSave={async (next) => { onSave(next); setConfig(next); return next; }}
    />
  );
}

beforeEach(() => {
  getSession.mockReset();
  getSession.mockResolvedValue({
    id: "s1",
    removed_engine_options: [
      { key: "working_orders_mode", value: "fill_time", result_equivalent: false, message: "removed" },
      { key: "max_same_symbol_side_aware", value: false, result_equivalent: true, message: "" },
    ],
  });
});

describe("RemovedOptionsBanner", () => {
  it("drops result-equivalent values and keeps the changed one flagged", async () => {
    const onSave = vi.fn();
    render(
      <Harness
        initial={{ working_orders_mode: "fill_time", max_same_symbol_side_aware: false, engine: "photon" }}
        onSave={onSave}
      />,
    );
    await screen.findByText(/engine options removed in 0.10/);
    expect(screen.getByText(/working_orders_mode="fill_time": runs fail/)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Drop result-equivalent values" }));
    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1));
    expect(onSave.mock.calls[0][0].engine_options).toEqual({ working_orders_mode: "fill_time", engine: "photon" });
    expect(screen.queryByRole("button", { name: "Drop result-equivalent values" })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Remove and accept new behaviour" }));
    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(2));
    expect(onSave.mock.calls[1][0].engine_options).toEqual({ engine: "photon" });
    expect(screen.queryByText(/engine options removed in 0.10/)).toBeNull();
  });

  it("renders nothing when the session has no removed options", async () => {
    getSession.mockResolvedValue({ id: "s1", removed_engine_options: [] });
    const { container } = render(<Harness initial={{ engine: "photon" }} onSave={vi.fn()} />);
    await waitFor(() => expect(getSession).toHaveBeenCalled());
    expect(container.innerHTML).toBe("");
  });
});
