/**
 * Feature-flag tests for ActivityBar live-trading gate.
 *
 * Uses vi.stubEnv to control VITE_PHOTONDESK_LIVE at call-time.
 * liveTradingEnabled() is a function, so stubbing before render works.
 */
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen } from "@testing-library/react";
import ActivityBar from "../ActivityBar";

const defaultProps = {
  activeMode: "sessions" as const,
  onModeChange: vi.fn(),
  activeWorkspace: 0,
  onWorkspaceChange: vi.fn(),
  workspaceNames: ["Workspace 1", "Workspace 2", "Workspace 3", "Workspace 4"],
  onRenameWorkspace: vi.fn(),
  onOpenLive: vi.fn(),
};

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("ActivityBar — live trading feature flag", () => {
  it("shows the Live Trading button when VITE_PHOTONDESK_LIVE is unset (default on)", () => {
    vi.stubEnv("VITE_PHOTONDESK_LIVE", undefined);
    render(<ActivityBar {...defaultProps} />);
    expect(screen.getByTitle("Live Trading")).toBeTruthy();
  });

  it("hides the Live Trading button when VITE_PHOTONDESK_LIVE is 'off'", () => {
    vi.stubEnv("VITE_PHOTONDESK_LIVE", "off");
    render(<ActivityBar {...defaultProps} />);
    expect(screen.queryByTitle("Live Trading")).toBeNull();
  });

  it("keeps the Live Trading button hidden for other explicit values", () => {
    vi.stubEnv("VITE_PHOTONDESK_LIVE", "enabled");
    render(<ActivityBar {...defaultProps} />);
    expect(screen.queryByTitle("Live Trading")).toBeNull();
  });

  it("shows the Live Trading button when VITE_PHOTONDESK_LIVE is 'on'", () => {
    vi.stubEnv("VITE_PHOTONDESK_LIVE", "on");
    render(<ActivityBar {...defaultProps} />);
    expect(screen.getByTitle("Live Trading")).toBeTruthy();
  });
});
