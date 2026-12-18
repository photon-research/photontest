import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import SessionNotesField from "../SessionNotesField";

describe("SessionNotesField (header popover)", () => {
  it("is closed by default, also with notes, and shows their first line", () => {
    render(<SessionNotesField notes={"Teaching fixture\nsecond line"} onChange={vi.fn()} />);
    expect(screen.queryByPlaceholderText("Add portfolio notes...")).toBeNull();
    expect(screen.getByText("Notes")).toBeTruthy();
    expect(screen.getByText("· Teaching fixture")).toBeTruthy();
  });

  it("opens and closes on click", () => {
    render(<SessionNotesField notes="" onChange={vi.fn()} />);
    fireEvent.click(screen.getByText("Notes"));
    expect(screen.getByPlaceholderText("Add portfolio notes...")).toBeTruthy();
    fireEvent.click(screen.getByText("Notes"));
    expect(screen.queryByPlaceholderText("Add portfolio notes...")).toBeNull();
  });

  it("saves on blur", () => {
    const onChange = vi.fn();
    render(<SessionNotesField notes="old" onChange={onChange} />);
    fireEvent.click(screen.getByText("Notes"));
    const textarea = screen.getByPlaceholderText("Add portfolio notes...");
    fireEvent.change(textarea, { target: { value: "new text" } });
    fireEvent.blur(textarea);
    expect(onChange).toHaveBeenCalledWith("new text");
  });

  it("saves and closes on Escape and on a click outside", () => {
    const onChange = vi.fn();
    render(<div><SessionNotesField notes="" onChange={onChange} /><p>outside</p></div>);
    fireEvent.click(screen.getByText("Notes"));
    fireEvent.change(screen.getByPlaceholderText("Add portfolio notes..."), { target: { value: "a" } });
    fireEvent.keyDown(screen.getByPlaceholderText("Add portfolio notes..."), { key: "Escape" });
    expect(document.activeElement).toBe(screen.getByRole("button"));
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenCalledWith("a");
    expect(screen.queryByPlaceholderText("Add portfolio notes...")).toBeNull();

    fireEvent.click(screen.getByText("Notes"));
    fireEvent.change(screen.getByPlaceholderText("Add portfolio notes..."), { target: { value: "b" } });
    fireEvent.mouseDown(screen.getByText("outside"));
    expect(onChange).toHaveBeenCalledWith("b");
    expect(screen.queryByPlaceholderText("Add portfolio notes...")).toBeNull();
  });
});
