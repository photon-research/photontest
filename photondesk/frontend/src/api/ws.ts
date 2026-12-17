/**
 * Create a WebSocket connection to the backend.
 * Uses the same host as the current page (proxied by Vite in dev).
 */
export function createWs(path: string): WebSocket {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${window.location.host}${path}`;
  return new WebSocket(url);
}

const RECONNECT_BASE_MS = 500;
const RECONNECT_MAX_MS = 10_000;
const PING_MS = 25_000;

/**
 * A progress socket that reconnects with capped backoff until a terminal event
 * arrives or the returned stop function runs. `onMessage` gets each parsed
 * non-keepalive message and returns true when it was terminal. `onOpen` runs on
 * every (re)connect, so callers can re-read state that may have changed while
 * the socket was down.
 */
export function openProgressSocket(
  path: string,
  onMessage: (data: { type?: string; [key: string]: unknown }) => boolean,
  onOpen?: () => void,
): () => void {
  let ws: WebSocket | null = null;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  let attempts = 0;
  let stopped = false;

  const connect = () => {
    if (stopped) return;
    const socket = createWs(path);
    ws = socket;
    socket.onopen = () => {
      attempts = 0;
      onOpen?.();
    };
    socket.onmessage = (evt) => {
      let data;
      try {
        data = JSON.parse(evt.data);
      } catch {
        return;
      }
      if (data?.type === "keepalive" || data?.type === "pong") return;
      if (onMessage(data)) stop();
    };
    socket.onclose = () => {
      if (stopped || ws !== socket) return;
      const delay = Math.min(RECONNECT_BASE_MS * 2 ** attempts, RECONNECT_MAX_MS);
      attempts += 1;
      reconnectTimer = setTimeout(connect, delay);
    };
  };

  const pingTimer = setInterval(() => {
    if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "ping" }));
  }, PING_MS);

  function stop() {
    stopped = true;
    clearInterval(pingTimer);
    if (reconnectTimer !== null) clearTimeout(reconnectTimer);
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) ws.close();
  }

  connect();
  return stop;
}
