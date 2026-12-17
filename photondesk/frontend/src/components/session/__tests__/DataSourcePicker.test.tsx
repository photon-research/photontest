import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import DataSourcePicker from "../DataSourcePicker";

vi.mock("@/api/data", () => ({
  listDatasets: vi.fn(),
  listProviders: vi.fn(),
  previewDataset: vi.fn(),
}));

import * as dataApi from "@/api/data";
const mockList = vi.mocked(dataApi.listDatasets);
const mockProviders = vi.mocked(dataApi.listProviders);
const mockPreview = vi.mocked(dataApi.previewDataset);

beforeEach(() => {
  vi.clearAllMocks();
  mockPreview.mockResolvedValue({
    path: "/data/spy.csv",
    columns: ["date", "close"],
    rows: [{ date: "2020-01-02", close: "320.5" }],
    row_count: 1000,
  });
  mockList.mockResolvedValue([
    {
      path: "/data/spy.csv",
      name: "spy.csv",
      format: "csv",
      size_mb: 5.2,
      modified: null,
      rows: 1000,
      columns: [],
      symbols: [],
      date_range: ["2020-01-01", "2024-01-01"],
    },
    {
      path: "/data/qqq.csv",
      name: "qqq.csv",
      format: "csv",
      size_mb: 3.1,
      modified: null,
      rows: 800,
      columns: [],
      symbols: [],
      date_range: null,
    },
  ]);
  mockProviders.mockResolvedValue([
    {
      id: "flexdata",
      label: "flexdata",
      browsable: false,
      available: true,
      data_source_prefix: "flexdata:",
      hint: "Available",
      symbol_enumerable: true,
    },
  ]);
});

describe("DataSourcePicker", () => {
  it("shows current value as badge", () => {
    render(<DataSourcePicker value="/data/spy.csv" onChange={() => {}} />);
    expect(screen.getByText("spy.csv")).toBeTruthy();
  });

  it("shows placeholder when no value", () => {
    render(<DataSourcePicker value="" onChange={() => {}} />);
    expect(screen.getByText("Select data...")).toBeTruthy();
  });

  it("opens popover with datasets on click", async () => {
    render(<DataSourcePicker value="" onChange={() => {}} />);
    fireEvent.click(screen.getByText("Select data..."));
    await waitFor(() => {
      expect(screen.getByText("spy.csv")).toBeTruthy();
      expect(screen.getByText("qqq.csv")).toBeTruthy();
    });
  });

  it("calls onChange with resolvable path (and clears universe opts) when dataset selected", async () => {
    const onChange = vi.fn();
    render(<DataSourcePicker value="" onChange={onChange} />);
    fireEvent.click(screen.getByText("Select data..."));
    await waitFor(() => {
      expect(screen.getByText("spy.csv")).toBeTruthy();
    });
    fireEvent.click(screen.getByText("spy.csv"));
    // path plus empty engine options so a previously-selected universe is cleared
    expect(onChange).toHaveBeenCalledWith("/data/spy.csv", {});
  });

  it("filters datasets by search", async () => {
    render(<DataSourcePicker value="" onChange={() => {}} />);
    fireEvent.click(screen.getByText("Select data..."));
    await waitFor(() => {
      expect(screen.getByText("spy.csv")).toBeTruthy();
    });
    fireEvent.change(screen.getByPlaceholderText("Search datasets..."), {
      target: { value: "qqq" },
    });
    expect(screen.queryByText("spy.csv")).toBeFalsy();
    expect(screen.getByText("qqq.csv")).toBeTruthy();
  });

  it("shows loading state", () => {
    mockList.mockReturnValue(new Promise(() => {}));
    render(<DataSourcePicker value="" onChange={() => {}} />);
    fireEvent.click(screen.getByText("Select data..."));
    expect(screen.getByText("Loading...")).toBeTruthy();
  });

  it("shows preset chips when popover is open", async () => {
    render(<DataSourcePicker value="" onChange={() => {}} />);
    fireEvent.click(screen.getByText("Select data..."));
    await waitFor(() => {
      expect(screen.getByText("Demo ETF")).toBeTruthy();
      expect(screen.getByText("S&P 500")).toBeTruthy();
      expect(screen.getByText("Nasdaq 100")).toBeTruthy();
    });
  });

  it("selecting a universe preset maps to the engine's accepted form (data_source + flexdata_universe)", async () => {
    const onChange = vi.fn();
    render(<DataSourcePicker value="" onChange={onChange} />);
    fireEvent.click(screen.getByText("Select data..."));
    await waitFor(() => {
      expect(screen.getByText("S&P 500")).toBeTruthy();
    });
    fireEvent.click(screen.getByText("S&P 500"));
    // NOT the buggy "flexdata:sp500" (which the engine reads as a single symbol);
    // it must be data_source="flexdata" + engine_options.flexdata_universe="sp500".
    expect(onChange).toHaveBeenCalledTimes(1);
    const [ds, opts] = onChange.mock.calls[0];
    expect(ds).toBe("flexdata");
    expect(opts).toMatchObject({ flexdata_universe: "sp500" });
  });

  it("disables every FlexData preset and shows one setup hint when the provider is unavailable", async () => {
    mockProviders.mockResolvedValue([
      {
        id: "flexdata",
        label: "flexdata",
        browsable: false,
        available: false,
        data_source_prefix: "flexdata:",
        hint: "Library not installed",
        symbol_enumerable: false,
      },
    ]);
    const onChange = vi.fn();
    render(<DataSourcePicker value="" onChange={onChange} />);
    fireEvent.click(screen.getByText("Select data..."));

    await waitFor(() => expect(screen.getByRole("button", { name: "S&P 500" }).hasAttribute("disabled")).toBe(true));
    expect(screen.getByRole("button", { name: "Nasdaq 100" }).hasAttribute("disabled")).toBe(true);
    expect(screen.getByRole("button", { name: "Russell 2000" }).hasAttribute("disabled")).toBe(true);
    expect(screen.getAllByText(/optional flexdata package/i)).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "S&P 500" }));
    expect(onChange).not.toHaveBeenCalled();
  });

  it("keeps FlexData presets selectable when the provider reports available", async () => {
    const onChange = vi.fn();
    render(<DataSourcePicker value="" onChange={onChange} />);
    fireEvent.click(screen.getByText("Select data..."));

    await waitFor(() => expect(screen.getByRole("button", { name: "S&P 500" }).hasAttribute("disabled")).toBe(false));
    fireEvent.click(screen.getByRole("button", { name: "S&P 500" }));
    expect(onChange).toHaveBeenCalledWith(
      "flexdata",
      expect.objectContaining({ flexdata_universe: "sp500" }),
    );
  });

  it("selecting the demo_etf builtin maps to a bare data_source with no universe opts", async () => {
    const onChange = vi.fn();
    render(<DataSourcePicker value="" onChange={onChange} />);
    fireEvent.click(screen.getByText("Select data..."));
    await waitFor(() => {
      expect(screen.getByText("Demo ETF")).toBeTruthy();
    });
    fireEvent.click(screen.getByText("Demo ETF"));
    expect(onChange).toHaveBeenCalledWith("demo_etf", {});
  });

  it("highlights and labels the active universe preset from data_source + engine_options", () => {
    render(
      <DataSourcePicker
        value="flexdata"
        engineOptions={{ flexdata_universe: "sp500" }}
        onChange={() => {}}
      />,
    );
    // Badge shows the friendly preset label, not the raw "flexdata".
    expect(screen.getByText("S&P 500")).toBeTruthy();
  });

  it("shows the built-in demo preset", async () => {
    render(<DataSourcePicker value="" onChange={() => {}} />);
    fireEvent.click(screen.getByText("Select data..."));
    await waitFor(() => {
      expect(screen.getByText("Demo ETF")).toBeTruthy();
    });
  });

  // X19: preview a dataset before committing the selection.
  it("previews a dataset without committing the selection", async () => {
    const onChange = vi.fn();
    render(<DataSourcePicker value="" onChange={onChange} />);
    fireEvent.click(screen.getByText("Select data..."));
    await waitFor(() => screen.getByText("spy.csv"));
    fireEvent.click(screen.getAllByTitle(/preview/i)[0]);
    await waitFor(() => {
      expect(mockPreview).toHaveBeenCalledWith("/data/spy.csv", expect.any(Number));
    });
    // Preview shows a column header from the loaded preview.
    await waitFor(() => expect(screen.getByText("close")).toBeTruthy());
    // Previewing does not commit a selection.
    expect(onChange).not.toHaveBeenCalled();
  });

  // X19: validated inline-symbol / path entry.
  it("commits a valid provider-prefixed inline symbol on Enter", async () => {
    const onChange = vi.fn();
    render(<DataSourcePicker value="" onChange={onChange} />);
    fireEvent.click(screen.getByText("Select data..."));
    const input = await screen.findByPlaceholderText(/type a path or symbol/i);
    fireEvent.change(input, { target: { value: "flexdata:AAPL,MSFT" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onChange).toHaveBeenCalledWith("flexdata:AAPL,MSFT", {});
  });

  it("rejects an invalid inline entry and shows an error instead of committing", async () => {
    const onChange = vi.fn();
    render(<DataSourcePicker value="" onChange={onChange} />);
    fireEvent.click(screen.getByText("Select data..."));
    const input = await screen.findByPlaceholderText(/type a path or symbol/i);
    fireEvent.change(input, { target: { value: "bogus:AAPL" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onChange).not.toHaveBeenCalled();
    await waitFor(() => expect(screen.getByText(/unknown provider/i)).toBeTruthy());
  });

  // X30: demo-data clarity — label demo_etf as sample data + switch-to-real CTA.
  it("flags the built-in demo as sample data in the trigger badge", () => {
    render(<DataSourcePicker value="demo_etf" onChange={() => {}} />);
    // The friendly preset label is shown, plus a distinct "sample" marker.
    expect(screen.getByText("Demo ETF")).toBeTruthy();
    expect(screen.getByText(/sample/i)).toBeTruthy();
  });

  it("does NOT flag a real data source as sample data", () => {
    render(<DataSourcePicker value="/data/spy.csv" onChange={() => {}} />);
    expect(screen.queryByText(/sample/i)).toBeFalsy();
  });

  it("shows a switch-to-real-data CTA in the picker when the demo sample is active", async () => {
    render(<DataSourcePicker value="demo_etf" onChange={() => {}} />);
    // Open the picker via the demo trigger badge.
    fireEvent.click(screen.getByText("Demo ETF"));
    await waitFor(() => {
      expect(screen.getByText(/switch to real data/i)).toBeTruthy();
    });
  });

  it("does NOT show the switch-to-real-data CTA for a real data source", async () => {
    render(<DataSourcePicker value="/data/spy.csv" onChange={() => {}} />);
    fireEvent.click(screen.getByText("spy.csv"));
    await waitFor(() => screen.getByText("qqq.csv"));
    expect(screen.queryByText(/switch to real data/i)).toBeFalsy();
  });

  it("does not imply that current-symbol or arbitrary file data is PIT certified", async () => {
    render(<DataSourcePicker value="/data/spy.csv" onChange={() => {}} />);
    fireEvent.click(screen.getByText("spy.csv"));
    expect(await screen.findByText(/ordinary CSV\/parquet inputs are not/i)).toBeTruthy();
    expect(screen.getByText(/explicit membership entry gate/i)).toBeTruthy();
  });
});
