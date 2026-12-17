// Review P1-16a (DUX-03): a failed sweep-results load shows the error and a Retry.
import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

vi.mock("react-plotly.js/factory", () => ({ default: () => () => null }));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

const fetchSweepDetail = vi.fn();
vi.mock("@/stores/sweepStore", () => ({
  useSweepStore: vi.fn((selector) => {
    const state = { sweepDetails: {}, fetchSweepDetail };
    return typeof selector === "function" ? selector(state) : state;
  }),
}));

import SweepResultsTab from "../SweepResultsTab";

describe("SweepResultsTab load error", () => {
  it("shows the load error with a Retry that loads again", async () => {
    fetchSweepDetail.mockRejectedValue(new Error('500: {"detail":"Internal Server Error"}'));
    render(<SweepResultsTab sessionId="s1" sweepId="sw9" />);

    await waitFor(() => expect(screen.getByText(/Internal Server Error/)).toBeTruthy());
    expect(screen.queryByText(/Loading sweep results/)).toBeNull();
    expect(fetchSweepDetail).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(fetchSweepDetail).toHaveBeenCalledTimes(2));
  });
});
