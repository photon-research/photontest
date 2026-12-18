import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import ShareDialog from "../ShareDialog";

const api = vi.hoisted(() => ({
  previewShare: vi.fn(),
  uploadShare: vi.fn(),
  deleteShare: vi.fn(),
}));
vi.mock("@/api/share", () => api);

describe("ShareDialog", () => {
  beforeEach(() => {
    api.previewShare.mockReset().mockResolvedValue({
      preview: "Sent:\n  - title: Desk Book", digest: "abc", payload: { title: "Desk Book" },
      card: "data:image/png;base64,iVBORw0KGgo=",
    });
    api.uploadShare.mockReset().mockResolvedValue({
      id: "Abc123defG", url: "https://photonresearch.dev/r/Abc123defG", public: false,
      markdown: "[![PhotonTest backtest](https://photonresearch.dev/r/Abc123defG/badge.svg)](https://photonresearch.dev/r/Abc123defG)",
    });
    api.deleteShare.mockReset().mockResolvedValue(undefined);
  });

  it("shows what goes out, uploads only that, then offers the link and delete", async () => {
    render(<ShareDialog sessionId="s1" runId="r1" canShareScript={true} onClose={() => {}} />);
    await waitFor(() => expect(screen.getByTestId("share-preview").textContent).toContain("title: Desk Book"));
    expect(screen.getByAltText("The picture chat apps show for the link").getAttribute("src")).toContain("data:image/png");
    expect(api.uploadShare).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("Upload"));
    await waitFor(() => expect(screen.getByLabelText("Share link")).toBeTruthy());
    expect(api.uploadShare).toHaveBeenCalledWith("s1", "r1", expect.objectContaining({ digest: "abc", with_script: false }));
    expect((screen.getByLabelText("Share link") as HTMLInputElement).value).toBe("https://photonresearch.dev/r/Abc123defG");
    expect((screen.getByLabelText("Badge Markdown") as HTMLInputElement).value).toContain("/r/Abc123defG/badge.svg");
    fireEvent.click(screen.getByText("Delete link"));
    await waitFor(() => expect(screen.getByText(/Deleted/)).toBeTruthy());
    expect(api.deleteShare).toHaveBeenCalledWith("Abc123defG");
  });

  it("asks again when an option changes, and keeps the script and hidden symbols apart", async () => {
    render(<ShareDialog sessionId="s1" runId="r1" canShareScript={true} onClose={() => {}} />);
    await waitFor(() => expect(api.previewShare).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByLabelText("Include the script, so others can run it"));
    await waitFor(() => expect(api.previewShare).toHaveBeenLastCalledWith("s1", "r1", expect.objectContaining({ with_script: true })));
    expect((screen.getByLabelText("Hide symbol names") as HTMLInputElement).disabled).toBe(true);
  });

  it("offers no script for a run without an .rts script", async () => {
    render(<ShareDialog sessionId="s1" runId="r1" canShareScript={false} onClose={() => {}} />);
    expect((screen.getByLabelText("Include the script, so others can run it") as HTMLInputElement).disabled).toBe(true);
    await waitFor(() => expect(api.previewShare).toHaveBeenCalled());
  });
});
