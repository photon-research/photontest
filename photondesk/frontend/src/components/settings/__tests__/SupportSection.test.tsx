import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import SupportSection from "../SupportSection";
import { createSupportBundle } from "@/api/support";
import { downloadBlob } from "@/utils/download";

vi.mock("@/api/support", () => ({ createSupportBundle: vi.fn() }));
vi.mock("@/utils/download", () => ({ downloadBlob: vi.fn() }));

const mockCreate = vi.mocked(createSupportBundle);
const mockDownload = vi.mocked(downloadBlob);

describe("SupportSection", () => {
  beforeEach(() => vi.clearAllMocks());

  it("downloads a locally generated redacted support bundle", async () => {
    const blob = new Blob(["zip"], { type: "application/zip" });
    mockCreate.mockResolvedValue({ blob, filename: "photontest-support-0.8.1.zip" });

    render(<SupportSection />);
    fireEvent.click(screen.getByRole("button", { name: "Create support bundle" }));

    await waitFor(() => expect(mockCreate).toHaveBeenCalledOnce());
    expect(mockDownload).toHaveBeenCalledWith("photontest-support-0.8.1.zip", blob);
    expect(screen.getByText(/never uploads/i)).toBeTruthy();
  });

  it("shows a bounded error without pretending a bundle was created", async () => {
    mockCreate.mockRejectedValue(new Error("disk unavailable"));

    render(<SupportSection />);
    fireEvent.click(screen.getByRole("button", { name: "Create support bundle" }));

    expect(await screen.findByText("disk unavailable")).toBeTruthy();
    expect(mockDownload).not.toHaveBeenCalled();
  });
});
