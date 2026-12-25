import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ApiError } from "@/api/client";
import NextOrdersPanel from "../NextOrdersPanel";

const api = vi.hoisted(() => ({ getNextOrders: vi.fn() }));
vi.mock("@/api/live", () => api);

const READY = { when: "Thu 24 Dec, 09:30 New York", due: "2026-12-24T14:15:00+00:00", can_ask: true, say: "", answer: null };
const ANSWER = {
  read_at: "2026-12-23T22:05:00+00:00", prices_to: "Wed 23 Dec", say: "", stops: 2, notes: ["No price of Wed 23 Dec for IEF: left out."],
  orders: [{ text: "Buys 12 SPY", strategy: "Stocks", symbol: "SPY", action: "entry", why: "C is 110, above MA(C, 200) at 101" }],
  why_not: null,
};

beforeEach(() => {
  api.getNextOrders.mockReset();
  vi.useFakeTimers({ now: new Date("2026-12-24T01:05:00Z"), shouldAdvanceTime: true });
});
afterEach(() => vi.useRealTimers());

it("asks only on a click, and keeps the answer with its age", async () => {
  api.getNextOrders.mockImplementation(async (_: string, ask = false) => (ask ? { ...READY, answer: ANSWER } : READY));
  render(<NextOrdersPanel deploymentId="d1" />);
  const button = await screen.findByRole("button", { name: "Show the next orders" });
  await act(() => vi.advanceTimersByTimeAsync(65_000));
  expect(api.getNextOrders.mock.calls.every(([, ask]) => !ask)).toBe(true);
  fireEvent.click(button);
  expect(await screen.findByText("Buys 12 SPY")).toBeTruthy();
  expect(screen.getByText("Stocks")).toBeTruthy();
  expect(screen.getByText(/Prices to Wed 23 Dec, account read 3 h ago \(2026-12-23 22:05 UTC\)\. It also sets 2 stops and targets\./)).toBeTruthy();
  expect(screen.getByText(/left out/)).toBeTruthy();
  expect((screen.getByRole("button", { name: "Ask again" }) as HTMLButtonElement).disabled).toBe(false);
});

it("says what a refusal says and shows no older orders beside it", async () => {
  api.getNextOrders.mockImplementation(async (_: string, ask = false) => {
    if (ask) throw new ApiError(409, '{"detail":"the account changed while the prices were read; try again"}');
    return { ...READY, answer: ANSWER };
  });
  render(<NextOrdersPanel deploymentId="d1" />);
  fireEvent.click(await screen.findByRole("button", { name: "Ask again" }));
  expect((await screen.findByRole("alert")).textContent).toContain("No orders to show: the account changed while the prices were read; try again");
  expect(screen.queryByText("Buys 12 SPY")).toBeNull();
});

it("shows why an order comes, and on a question why another symbol does not", async () => {
  const lines = [{ strategy: "Stocks", text: "Its rule is not true: C is 90, not above MA(C, 200) at 99." }, { strategy: "Dips", text: "Not known." }];
  api.getNextOrders.mockImplementation(async (_: string, ask = false, symbol = "") =>
    ({ ...READY, answer: { ...ANSWER, why_not: ask && symbol ? { symbol, lines } : null } }));
  render(<NextOrdersPanel deploymentId="d1" />);
  expect(await screen.findByText("C is 110, above MA(C, 200) at 101")).toBeTruthy();
  const button = screen.getByRole("button", { name: "Why not?" }) as HTMLButtonElement;
  expect(button.disabled).toBe(true);
  fireEvent.change(screen.getByLabelText("Another symbol"), { target: { value: "xle" } });
  fireEvent.click(button);
  const list = await screen.findByRole("list", { name: "Why not XLE" });
  expect(list.textContent).toBe("XLE, Stocks: Its rule is not true: C is 90, not above MA(C, 200) at 99.XLE, Dips: Not known.");
  expect(api.getNextOrders).toHaveBeenLastCalledWith("d1", true, "XLE");
});

it("says that the first time takes longer when it does", async () => {
  let answer: (value: unknown) => void = () => {};
  api.getNextOrders.mockImplementation((_: string, ask = false) => ask ? new Promise((done) => { answer = done; }) : Promise.resolve(READY));
  render(<NextOrdersPanel deploymentId="d1" />);
  fireEvent.click(await screen.findByRole("button", { name: "Show the next orders" }));
  await act(() => vi.advanceTimersByTimeAsync(4_000));
  expect(screen.queryByRole("status")).toBeNull();
  await act(() => vi.advanceTimersByTimeAsync(1_500));
  expect(screen.getByRole("status").textContent).toContain("up to a quarter of a minute");
  await act(async () => answer({ ...READY, answer: ANSWER }));
  expect(screen.queryByRole("status")).toBeNull();
});

it("gives no button when the orders cannot be known, and nothing at all for a server without it", async () => {
  api.getNextOrders.mockResolvedValue({ ...READY, can_ask: false, say: "It decides minutes before its orders, so they are not known now." });
  const { unmount } = render(<NextOrdersPanel deploymentId="d1" />);
  expect((await screen.findByText(/not known now/)).textContent).toContain("Next: Thu 24 Dec, 09:30 New York. It decides minutes before its orders");
  expect(screen.queryByRole("button")).toBeNull();
  unmount();
  api.getNextOrders.mockRejectedValue(new ApiError(404, '{"detail":"Not Found"}'));
  const { container } = render(<NextOrdersPanel deploymentId="d1" />);
  await act(async () => {});
  expect(container.innerHTML).toBe("");
});
