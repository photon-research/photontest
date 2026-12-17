import { describe, it, expect, vi } from "vitest";
import { renderHook } from "@testing-library/react";
import { useRef } from "react";
import { useClickOutside } from "../useClickOutside";

describe("useClickOutside", () => {
  it("calls onClose when clicking outside the ref element", () => {
    const onClose = vi.fn();
    const div = document.createElement("div");
    document.body.appendChild(div);
    renderHook(() => {
      const ref = useRef(div);
      useClickOutside(ref, onClose);
    });
    document.dispatchEvent(new MouseEvent("mousedown", { bubbles: true }));
    expect(onClose).toHaveBeenCalledTimes(1);
    document.body.removeChild(div);
  });

  it("does NOT call onClose when clicking inside the ref element", () => {
    const onClose = vi.fn();
    const div = document.createElement("div");
    document.body.appendChild(div);
    renderHook(() => {
      const ref = useRef(div);
      useClickOutside(ref, onClose);
    });
    div.dispatchEvent(new MouseEvent("mousedown", { bubbles: true }));
    expect(onClose).not.toHaveBeenCalled();
    document.body.removeChild(div);
  });
});
