import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";

import OverfitGateCard from "../OverfitGateCard";
import type { OverfitResult } from "@/types/optimize";

function makeResult(verdict: string): OverfitResult {
  return {
    dsr: 0.4,
    psr: 0.5,
    pbo: 0.6,
    pbo_detail: {},
    reality_check_p: 0.2,
    spa_p: 0.3,
    n_trials: 50,
    verdict,
    scope: "oos",
  };
}

// The core gate (photontest/research/overfitting_gate.py::_verdict) emits exactly
// three verdicts: "robust", "suspect", "overfit". "suspect" and "overfit" both
// mean the edge did NOT validate, so the UI must show a clear warning — not the
// benign grey/reassuring treatment the catch-all fallback used to give.
describe("OverfitGateCard verdict UX", () => {
  it("renders nothing without a result", () => {
    const { container } = render(<OverfitGateCard overfit={null} />);
    expect(container.firstChild).toBeNull();
  });

  for (const verdict of ["suspect", "overfit"]) {
    it(`renders "${verdict}" as a clear warning (color + explicit caution text)`, () => {
      render(<OverfitGateCard overfit={makeResult(verdict)} />);

      const badge = screen.getByTestId("overfit-verdict");
      const cls = badge.className;
      // Must be a warning color (amber or red), never benign grey/neutral.
      expect(cls).toMatch(/amber|red/);
      expect(cls).not.toMatch(/slate-700|neutral/);

      // The plain-English line must explicitly caution the user, not reassure
      // them with a generic "result computed" message.
      const text = screen.getByTestId("overfit-verdict-text").textContent ?? "";
      expect(text.length).toBeGreaterThan(0);
      expect(text).not.toMatch(/result computed for the best trial/i);
      expect(text).toMatch(/overfit|not (validated|robust)|caution|warning|do not trust|did not (survive|validate)/i);
    });
  }

  it('keeps "robust" reassuring (green, no warning copy)', () => {
    render(<OverfitGateCard overfit={makeResult("robust")} />);
    const badge = screen.getByTestId("overfit-verdict");
    expect(badge.className).toMatch(/green/);
    expect(badge.className).not.toMatch(/amber|red/);
  });

  it("does not present an in-sample robust verdict as OOS validation", () => {
    render(<OverfitGateCard overfit={{ ...makeResult("robust"), scope: "in_sample_only" }} />);
    expect(screen.getByTestId("overfit-verdict").className).toMatch(/amber/);
    expect(screen.getByText(/in-sample diagnostic only/i)).toBeTruthy();
    expect(screen.queryByText(/unlikely to be a selection artifact/i)).toBeNull();
  });
});
