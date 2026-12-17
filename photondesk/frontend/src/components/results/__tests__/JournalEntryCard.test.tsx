import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import JournalEntryCard from "../JournalEntryCard";
import type { JournalEntry } from "@/types/journal";

const ENTRY: JournalEntry = {
  id: "j1",
  session_id: "s1",
  run_id: "r1",
  title: "My Observation",
  content: "The market was volatile today.\nSecond line.",
  entry_type: "observation",
  created_at: "2026-01-15T10:30:00Z",
  updated_at: "2026-01-15T10:30:00Z",
};

const SESSION_ENTRY: JournalEntry = {
  ...ENTRY,
  run_id: null,
  entry_type: "note",
};

describe("JournalEntryCard", () => {
  it("renders title and content", () => {
    render(<JournalEntryCard entry={ENTRY} onEdit={vi.fn()} onDelete={vi.fn()} />);
    expect(screen.getByText("My Observation")).toBeTruthy();
    expect(screen.getByText(/The market was volatile/)).toBeTruthy();
  });

  it("shows entry type badge", () => {
    render(<JournalEntryCard entry={ENTRY} onEdit={vi.fn()} onDelete={vi.fn()} />);
    expect(screen.getByText("observation")).toBeTruthy();
  });

  it("shows run scope badge when run_id is set", () => {
    render(<JournalEntryCard entry={ENTRY} onEdit={vi.fn()} onDelete={vi.fn()} />);
    expect(screen.getByText(/Run/)).toBeTruthy();
  });

  it("shows session scope badge when run_id is null", () => {
    render(<JournalEntryCard entry={SESSION_ENTRY} onEdit={vi.fn()} onDelete={vi.fn()} />);
    expect(screen.getByText("Session")).toBeTruthy();
  });

  it("calls onEdit when Edit clicked", () => {
    const onEdit = vi.fn();
    render(<JournalEntryCard entry={ENTRY} onEdit={onEdit} onDelete={vi.fn()} />);
    fireEvent.click(screen.getByText("Edit"));
    expect(onEdit).toHaveBeenCalledWith(ENTRY);
  });

  it("calls onDelete when Delete clicked", () => {
    const onDelete = vi.fn();
    render(<JournalEntryCard entry={ENTRY} onEdit={vi.fn()} onDelete={onDelete} />);
    fireEvent.click(screen.getByText("Delete"));
    expect(onDelete).toHaveBeenCalledWith("j1");
  });

  it("preserves whitespace in content", () => {
    const { container } = render(
      <JournalEntryCard entry={ENTRY} onEdit={vi.fn()} onDelete={vi.fn()} />,
    );
    const contentEl = container.querySelector(".whitespace-pre-wrap");
    expect(contentEl).toBeTruthy();
  });
});
