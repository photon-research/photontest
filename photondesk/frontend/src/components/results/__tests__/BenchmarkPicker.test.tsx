import { beforeEach, describe, expect, it } from "vitest";
import { act, fireEvent, render, screen } from "@testing-library/react";
import BenchmarkPicker from "../BenchmarkPicker";
import { useBenchmarkStore, type BenchmarkAnswer } from "@/stores/benchmarkStore";

const IDLE: BenchmarkAnswer = { answer: null, loading: false, error: null };
const choice = () => useBenchmarkStore.getState().symbol;
const list = () => screen.getByRole("combobox", { name: "Benchmark" }) as HTMLSelectElement;
const status = () => screen.getByTestId("benchmark-status").textContent;
const answered = (over: object = {}, source: string | null = "the run's data file"): BenchmarkAnswer => ({
  ...IDLE,
  answer: { run_id: "r1", symbol: "SPY", source, equity: null, benchmark_metrics: { status: "available", benchmark_id: "SPY", benchmark_label: "Benchmark: SPY", ...over } },
});

beforeEach(() => act(() => useBenchmarkStore.getState().setSymbol(undefined)));

describe("BenchmarkPicker", () => {
  it("offers None, the common ETFs and another symbol", () => {
    render(<BenchmarkPicker saved={null} state={IDLE} />);
    expect([...list().options].map((o) => o.textContent)).toEqual(["None", "SPY", "QQQ", "DIA", "IWM", "Other symbol..."]);
    expect(list().value).toBe("none");
    fireEvent.change(list(), { target: { value: "QQQ" } });
    expect(choice()).toBe("QQQ");
    fireEvent.change(list(), { target: { value: "none" } });
    expect(choice()).toBeNull();
  });

  it("shows the run's saved benchmark until one is chosen, and goes back to it", () => {
    render(<BenchmarkPicker saved="QQQ" state={IDLE} />);
    expect(list().selectedOptions[0].textContent).toBe("QQQ (as saved)");
    fireEvent.change(list(), { target: { value: "none" } });
    expect(list().value).toBe("none");
    fireEvent.change(list(), { target: { value: "saved" } });
    expect(choice()).toBeUndefined();
  });

  it("takes another symbol in upper case and refuses what is no symbol", () => {
    render(<BenchmarkPicker saved={null} state={IDLE} />);
    fireEvent.change(list(), { target: { value: "other" } });
    const box = screen.getByRole("textbox", { name: "Benchmark symbol" });
    fireEvent.change(box, { target: { value: "a b" } });
    fireEvent.submit(box);
    expect(choice()).toBeUndefined();
    expect(status()).toContain("no spaces");
    fireEvent.change(box, { target: { value: " brk.b " } });
    fireEvent.submit(box);
    expect(choice()).toBe("BRK.B");
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(list().selectedOptions[0].textContent).toBe("BRK.B");
  });

  it("Escape closes the symbol box and keeps the choice", () => {
    act(() => useBenchmarkStore.getState().setSymbol("SPY"));
    render(<BenchmarkPicker saved={null} state={IDLE} />);
    fireEvent.change(list(), { target: { value: "other" } });
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "Escape" });
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(document.activeElement).toBe(list());
    expect(list().value).toBe("SPY");
  });

  it("says when it loads, why there are no numbers, and where the prices came from", () => {
    act(() => useBenchmarkStore.getState().setSymbol("SPY"));
    const { rerender } = render(<BenchmarkPicker saved={null} state={{ ...IDLE, loading: true }} />);
    expect(status()).toBe("Loading SPY...");
    rerender(<BenchmarkPicker saved={null} state={answered({ status: "available", diagnostic: "This run has deposits." }, null)} />);
    expect(screen.getByTestId("benchmark-status").textContent).toBe("This run has deposits.");
    rerender(<BenchmarkPicker saved={null} state={answered({ status: "unavailable", diagnostic: "SPY prices start on 2021-03-01." }, null)} />);
    expect(status()).toBe("SPY prices start on 2021-03-01.");
    rerender(<BenchmarkPicker saved={null} state={{ ...IDLE, error: "offline" }} />);
    expect(status()).toBe("Could not load SPY: offline");
    rerender(<BenchmarkPicker saved={null} state={answered()} />);
    expect(status()).toBe("");
    expect(list().closest("label")?.title).toBe("SPY prices from the run's data file");
  });
});
