import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, fireEvent, within } from "@testing-library/react";
import DataExplorerTab from "../DataExplorerTab";

vi.mock("@/api/data", () => ({
  browseCatalog: vi.fn(),
  listProviders: vi.fn(),
  listSymbols: vi.fn(),
  previewDataset: vi.fn(),
  checkDataQuality: vi.fn(),
}));

vi.mock("@/api/settings", () => ({
  setDefaultData: vi.fn().mockResolvedValue({ default_data: null, effective: null, error: null }),
}));

vi.mock("../DataPreviewTable", () => ({
  default: () => <div data-testid="preview-table" />,
}));

vi.mock("../DataQualityPanel", () => ({
  default: () => <div data-testid="quality-panel" />,
}));

import * as dataApi from "@/api/data";
const mockedApi = vi.mocked(dataApi);

const SAMPLE_FILE = {
  path: "/data/spy.csv", name: "spy.csv", format: "csv", size_mb: 5.2,
  modified: null, rows: 1000, columns: ["date", "close"], symbols: ["SPY"],
  date_range: ["2020-01-01", "2024-01-01"] as [string, string],
};

/** B9: wrap files in a one-page catalog response. */
function pageOf(files: (typeof SAMPLE_FILE)[], extra: Record<string, unknown> = {}) {
  return {
    dir: "/data", parent: null, dirs: [], files, total: files.length,
    offset: 0, limit: 200, ...extra,
  };
}

const PROVIDERS = [
  { id: "local", label: "Local Files", browsable: true, available: true, data_source_prefix: null, hint: "", symbol_enumerable: false },
  { id: "flexdata", label: "flexdata", browsable: false, available: false, data_source_prefix: "flexdata:", hint: "Use a universe or inline symbols.", symbol_enumerable: false },
  { id: "yfinance", label: "yfinance", browsable: false, available: false, data_source_prefix: "yfinance:", hint: "Type symbols.", symbol_enumerable: false },
];

// L9: providers where flexdata's library is installed → symbols are enumerable.
const PROVIDERS_WITH_FLEXDATA = [
  PROVIDERS[0],
  { ...PROVIDERS[1], available: true, symbol_enumerable: true },
  PROVIDERS[2],
];

describe("DataExplorerTab", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    // Default: providers endpoint resolves (component fetches it on mount).
    mockedApi.listProviders.mockResolvedValue(PROVIDERS);
  });

  it("shows loading state initially", () => {
    mockedApi.browseCatalog.mockReturnValue(new Promise(() => {}));
    render(<DataExplorerTab />);
    expect(screen.getByText("Loading datasets...")).toBeDefined();
  });

  it("renders dataset list", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    render(<DataExplorerTab />);
    await waitFor(() => {
      expect(screen.getByText("spy.csv")).toBeDefined();
    });
  });

  it("shows empty state when no datasets", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([]));
    render(<DataExplorerTab />);
    await waitFor(() => {
      expect(screen.getByText(/No datasets found/)).toBeDefined();
    });
  });

  it("shows info tab by default when file selected", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("spy.csv"));
    fireEvent.click(screen.getByText("spy.csv"));
    expect(screen.getByRole("tab", { name: "Info" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Preview" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Quality" })).toBeTruthy();
  });

  it("loads preview on preview tab click", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    mockedApi.previewDataset.mockResolvedValue({
      path: "/data/spy.csv", columns: ["date"], rows: [], row_count: 0,
    });
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("spy.csv"));
    fireEvent.click(screen.getByText("spy.csv"));
    fireEvent.click(screen.getByRole("tab", { name: "Preview" }));
    await waitFor(() => {
      expect(mockedApi.previewDataset).toHaveBeenCalledWith("/data/spy.csv", 20);
    });
  });

  it("loads quality on quality tab click", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    mockedApi.checkDataQuality.mockResolvedValue({
      source: "/data/spy.csv", symbols: 1, bars: 1000, first: "2024-01-02", last: "2025-12-31", wrong: 0, findings: [], columns: {}, notes: [],
    });
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("spy.csv"));
    fireEvent.click(screen.getByText("spy.csv"));
    fireEvent.click(screen.getByRole("tab", { name: "Quality" }));
    await waitFor(() => {
      expect(mockedApi.checkDataQuality).toHaveBeenCalledWith("/data/spy.csv");
    });
  });

  it("says why a file has no quality report", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    mockedApi.checkDataQuality.mockRejectedValue(new Error('400: {"detail":"There is no Close in spy.csv"}'));
    render(<DataExplorerTab />);
    fireEvent.click(await screen.findByText("spy.csv"));
    fireEvent.click(screen.getByRole("tab", { name: "Quality" }));
    expect(await screen.findByText("There is no Close in spy.csv")).toBeTruthy();
  });

  it("renders provider tabs from the providers endpoint", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    render(<DataExplorerTab />);
    await waitFor(() => {
      expect(screen.getByText("Local Files")).toBeTruthy();
      expect(screen.getByText("flexdata")).toBeTruthy();
      expect(screen.getByText("yfinance")).toBeTruthy();
    });
  });

  it("loads the local provider by default", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("spy.csv"));
    expect(mockedApi.browseCatalog).toHaveBeenCalledWith(
      expect.objectContaining({ provider: "local" }),
    );
  });

  it("shows a type-a-symbol affordance for a non-browsable provider (no fabricated listing)", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([]));
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("flexdata"));
    fireEvent.click(screen.getByText("flexdata"));
    await waitFor(() => {
      // Honest disabled/empty state, since flexdata is unavailable here.
      expect(screen.getByText(/not installed in this environment/i)).toBeTruthy();
    });
    // It re-queries the catalog for the selected provider.
    expect(mockedApi.browseCatalog).toHaveBeenCalledWith(
      expect.objectContaining({ provider: "flexdata" }),
    );
  });

  // X19 + B9: the filter box drives a server-side search.
  it("searches the catalog on the server from the filter box", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("spy.csv"));
    mockedApi.browseCatalog.mockResolvedValue(
      pageOf([{ ...SAMPLE_FILE, path: "/data/qqq.csv", name: "qqq.csv", symbols: ["QQQ"] }]),
    );
    fireEvent.change(screen.getByPlaceholderText(/filter datasets/i), {
      target: { value: "qqq" },
    });
    await waitFor(() => {
      expect(mockedApi.browseCatalog).toHaveBeenCalledWith(
        expect.objectContaining({ provider: "local", query: "qqq" }),
      );
      expect(screen.getByText("qqq.csv")).toBeTruthy();
    });
    expect(screen.queryByText("spy.csv")).toBeFalsy();
  });

  // X19 + B9: sort is applied on the server.
  it("sorts the dataset list on the server", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("spy.csv"));
    fireEvent.change(screen.getByLabelText(/sort/i), { target: { value: "rows" } });
    await waitFor(() => {
      expect(mockedApi.browseCatalog).toHaveBeenCalledWith(
        expect.objectContaining({ sort: "rows" }),
      );
    });
  });

  // B9: folders are opened lazily, one level at a time.
  it("lists folders and opens one on click, with an Up button back", async () => {
    mockedApi.browseCatalog.mockImplementation(async (req = {}) =>
      req.dir === "/data/bars"
        ? pageOf([{ ...SAMPLE_FILE, path: "/data/bars/a.csv", name: "a.csv" }], {
            dir: "/data/bars", parent: "/data",
          })
        : pageOf([SAMPLE_FILE], { dirs: [{ path: "/data/bars", name: "bars" }] }),
    );
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("bars"));
    expect(screen.queryByText("Up")).toBeFalsy();
    fireEvent.click(screen.getByText("bars"));
    await waitFor(() => screen.getByText("a.csv"));
    expect(mockedApi.browseCatalog).toHaveBeenCalledWith(
      expect.objectContaining({ dir: "/data/bars" }),
    );
    fireEvent.click(screen.getByText("Up"));
    await waitFor(() => screen.getByText("spy.csv"));
  });

  // B9: further pages load on demand.
  it("loads the next page on 'Load more'", async () => {
    mockedApi.browseCatalog.mockImplementation(async (req = {}) =>
      req.offset
        ? pageOf([{ ...SAMPLE_FILE, path: "/data/b.csv", name: "b.csv" }], { total: 2, offset: 1 })
        : pageOf([{ ...SAMPLE_FILE, path: "/data/a.csv", name: "a.csv" }], { total: 2 }),
    );
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("a.csv"));
    expect(screen.getByText("1/2 files")).toBeTruthy();
    fireEvent.click(screen.getByText(/load more \(1 left\)/i));
    await waitFor(() => screen.getByText("b.csv"));
    expect(mockedApi.browseCatalog).toHaveBeenCalledWith(expect.objectContaining({ offset: 1 }));
    expect(screen.getByText("a.csv")).toBeTruthy();
    expect(screen.queryByText(/load more/i)).toBeFalsy();
  });

  // X19: rescan forces a fresh disk scan.
  it("rescans the catalog (refresh=true) on the rescan button", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("spy.csv"));
    mockedApi.browseCatalog.mockClear();
    fireEvent.click(screen.getByTitle(/rescan/i));
    await waitFor(() => {
      expect(mockedApi.browseCatalog).toHaveBeenCalledWith(
        expect.objectContaining({ provider: "local", refresh: true }),
      );
    });
  });

  // X19: Data Explorer -> session ("Send to active").
  it("dispatches set-data-source when sending the selected dataset to the active session", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    const spy = vi.fn();
    window.addEventListener("photondesk:set-data-source", spy);
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("spy.csv"));
    fireEvent.click(screen.getByText("spy.csv"));
    fireEvent.click(screen.getByText(/send to active/i));
    expect(spy).toHaveBeenCalledTimes(1);
    expect((spy.mock.calls[0][0] as CustomEvent).detail).toMatchObject({
      dataSource: "/data/spy.csv",
    });
    window.removeEventListener("photondesk:set-data-source", spy);
  });

  // L7: data-explorer key-nav. j/k/arrows move the active row, Enter selects it.
  it("navigates the dataset list with j/k and selects with Enter", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([
      { ...SAMPLE_FILE, path: "/data/a.csv", name: "a.csv" },
      { ...SAMPLE_FILE, path: "/data/b.csv", name: "b.csv" },
    ]));
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("a.csv"));

    const list = screen.getByRole("listbox", { name: /datasets/i });
    // j moves the active row down to the second file, Enter selects it.
    fireEvent.keyDown(list, { key: "j" });
    fireEvent.keyDown(list, { key: "Enter" });
    await waitFor(() => {
      // The detail header shows the selected dataset name.
      expect(screen.getByRole("heading", { name: "b.csv" })).toBeTruthy();
    });
  });

  it("marks the active row with aria-selected for keyboard nav", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([
      { ...SAMPLE_FILE, path: "/data/a.csv", name: "a.csv" },
      { ...SAMPLE_FILE, path: "/data/b.csv", name: "b.csv" },
    ]));
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("a.csv"));

    const list = screen.getByRole("listbox", { name: /datasets/i });
    const options = within(list).getAllByRole("option");
    // First row active by default.
    expect(options[0].getAttribute("aria-selected")).toBe("true");
    fireEvent.keyDown(list, { key: "ArrowDown" });
    expect(within(list).getAllByRole("option")[1].getAttribute("aria-selected")).toBe("true");
  });

  // X19: Data Explorer -> session ("Use in new").
  it("starts a new RTS script on the dataset (Use in new)", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    const spy = vi.fn();
    window.addEventListener("photondesk:new-rts-script", spy);
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("spy.csv"));
    fireEvent.click(screen.getByText("spy.csv"));
    fireEvent.click(screen.getByText(/use in new/i));
    expect(spy).toHaveBeenCalledTimes(1);
    expect((spy.mock.calls[0][0] as CustomEvent).detail).toMatchObject({ dataFile: "/data/spy.csv", name: "spy.csv" });
    window.removeEventListener("photondesk:new-rts-script", spy);
  });

  it("sets the dataset as the default data", async () => {
    const settingsApi = await import("@/api/settings");
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("spy.csv"));
    fireEvent.click(screen.getByText("spy.csv"));
    fireEvent.click(screen.getByText("Set as default data"));
    await waitFor(() => expect(vi.mocked(settingsApi.setDefaultData)).toHaveBeenCalledWith("/data/spy.csv"));
    expect(await screen.findByText(/Default data for RTS scripts/)).toBeTruthy();
  });

  // L9: provider symbol enumeration when the backing library is installed.
  it("enumerates and lists symbols for a symbol_enumerable provider", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([SAMPLE_FILE]));
    mockedApi.listProviders.mockResolvedValue(PROVIDERS_WITH_FLEXDATA);
    mockedApi.listSymbols.mockResolvedValue({
      provider: "flexdata",
      available: true,
      symbols: ["AAPL", "MSFT", "SPY"],
      markets: ["equities", "futures", "crypto"],
      truncated: false,
      reason: null,
    });
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("flexdata"));
    fireEvent.click(screen.getByText("flexdata"));
    await waitFor(() => {
      expect(mockedApi.listSymbols).toHaveBeenCalledWith("flexdata", expect.anything());
      expect(screen.getByText("AAPL")).toBeTruthy();
      expect(screen.getByText("MSFT")).toBeTruthy();
    });
  });

  it("filters enumerated symbols by the symbol search box", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([]));
    mockedApi.listProviders.mockResolvedValue(PROVIDERS_WITH_FLEXDATA);
    mockedApi.listSymbols.mockResolvedValue({
      provider: "flexdata",
      available: true,
      symbols: ["AAPL", "MSFT", "AMZN"],
      markets: ["equities", "futures", "crypto"],
      truncated: false,
      reason: null,
    });
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("flexdata"));
    fireEvent.click(screen.getByText("flexdata"));
    await waitFor(() => screen.getByText("AAPL"));
    fireEvent.change(screen.getByPlaceholderText(/filter symbols/i), {
      target: { value: "am" },
    });
    expect(screen.queryByText("AAPL")).toBeFalsy();
    expect(screen.getByText("AMZN")).toBeTruthy();
  });

  it("dispatches set-data-source with the provider prefix when a symbol is picked", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([]));
    mockedApi.listProviders.mockResolvedValue(PROVIDERS_WITH_FLEXDATA);
    mockedApi.listSymbols.mockResolvedValue({
      provider: "flexdata",
      available: true,
      symbols: ["AAPL"],
      markets: ["equities", "futures", "crypto"],
      truncated: false,
      reason: null,
    });
    const spy = vi.fn();
    window.addEventListener("photondesk:set-data-source", spy);
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("flexdata"));
    fireEvent.click(screen.getByText("flexdata"));
    await waitFor(() => screen.getByText("AAPL"));
    fireEvent.click(screen.getByText("AAPL"));
    expect(spy).toHaveBeenCalledTimes(1);
    expect((spy.mock.calls[0][0] as CustomEvent).detail).toMatchObject({
      dataSource: "flexdata:AAPL",
    });
    window.removeEventListener("photondesk:set-data-source", spy);
  });

  it("shows a truncation note when the symbol listing is capped", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([]));
    mockedApi.listProviders.mockResolvedValue(PROVIDERS_WITH_FLEXDATA);
    mockedApi.listSymbols.mockResolvedValue({
      provider: "flexdata",
      available: true,
      symbols: ["AAPL", "MSFT"],
      markets: ["equities", "futures", "crypto"],
      truncated: true,
      reason: null,
    });
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("flexdata"));
    fireEvent.click(screen.getByText("flexdata"));
    await waitFor(() => {
      expect(screen.getByText(/more.*filter|narrow|refine/i)).toBeTruthy();
    });
  });

  it("re-enumerates symbols when the market filter changes", async () => {
    mockedApi.browseCatalog.mockResolvedValue(pageOf([]));
    mockedApi.listProviders.mockResolvedValue(PROVIDERS_WITH_FLEXDATA);
    mockedApi.listSymbols.mockResolvedValue({
      provider: "flexdata",
      available: true,
      symbols: ["AAPL"],
      markets: ["equities", "futures", "crypto"],
      truncated: false,
      reason: null,
    });
    render(<DataExplorerTab />);
    await waitFor(() => screen.getByText("flexdata"));
    fireEvent.click(screen.getByText("flexdata"));
    await waitFor(() => screen.getByText("AAPL"));
    mockedApi.listSymbols.mockClear();
    fireEvent.change(screen.getByLabelText(/market/i), { target: { value: "crypto" } });
    await waitFor(() => {
      expect(mockedApi.listSymbols).toHaveBeenCalledWith(
        "flexdata",
        expect.objectContaining({ market: "crypto" }),
      );
    });
  });
});
