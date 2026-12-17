import net from "node:net";
import { setTimeout as delay } from "node:timers/promises";


function hasExited(child) {
  return child.exitCode !== null || child.signalCode !== null;
}

async function waitForExit(child, timeoutMs) {
  if (hasExited(child)) {
    return true;
  }
  return await new Promise((resolve) => {
    const onExit = () => {
      clearTimeout(timer);
      resolve(true);
    };
    const timer = setTimeout(() => {
      child.off("exit", onExit);
      resolve(false);
    }, timeoutMs);
    child.once("exit", onExit);
  });
}

function signalProcessGroup(pid, signal) {
  try {
    process.kill(-pid, signal);
    return true;
  } catch (error) {
    if (error?.code === "ESRCH") {
      return false;
    }
    throw error;
  }
}

async function waitForProcessGroupExit(pid, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (!signalProcessGroup(pid, 0)) {
      return true;
    }
    await delay(25);
  }
  return !signalProcessGroup(pid, 0);
}

export async function stopChild(
  child,
  { graceMs = 5_000, processGroup = false } = {},
) {
  if (processGroup) {
    if (!signalProcessGroup(child.pid, 0)) {
      return;
    }
    signalProcessGroup(child.pid, "SIGTERM");
    if (await waitForProcessGroupExit(child.pid, graceMs)) {
      await waitForExit(child, graceMs);
      return;
    }
    signalProcessGroup(child.pid, "SIGKILL");
    if (!(await waitForProcessGroupExit(child.pid, graceMs))) {
      throw new Error(`owned process group ${child.pid} did not terminate`);
    }
    await waitForExit(child, graceMs);
    return;
  }
  if (hasExited(child)) {
    return;
  }
  child.kill();
  if (await waitForExit(child, graceMs)) {
    return;
  }
  child.kill("SIGKILL");
  if (!(await waitForExit(child, graceMs))) {
    throw new Error(`owned process ${child.pid} did not terminate`);
  }
}

export async function selectAvailableLoopbackPort() {
  return await new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.once("error", reject);
    server.listen({ host: "127.0.0.1", port: 0, exclusive: true }, () => {
      const address = server.address();
      if (address === null || typeof address === "string") {
        server.close();
        reject(new Error("failed to select an available loopback port"));
        return;
      }
      server.close((error) => {
        if (error) {
          reject(error);
        } else {
          resolve(address.port);
        }
      });
    });
  });
}

export async function waitForHttp(
  url,
  child,
  { timeoutMs, intervalMs = 100, requestTimeoutMs = 5_000 } = {},
) {
  const deadline = Date.now() + timeoutMs;
  let lastError;
  let spawnError;
  const onError = (error) => {
    spawnError = error;
  };
  child.once("error", onError);
  try {
    while (Date.now() < deadline) {
      if (spawnError) {
        throw spawnError;
      }
      if (hasExited(child)) {
        throw new Error(
          `owned server ${child.pid} exited before ${url} became available`,
        );
      }
      try {
        const response = await fetch(url, {
          signal: AbortSignal.timeout(requestTimeoutMs),
        });
        if (response.ok) {
          return;
        }
        lastError = new Error(`HTTP ${response.status}`);
      } catch (error) {
        lastError = error;
      }
      await delay(intervalMs);
    }
  } finally {
    child.off("error", onError);
  }
  throw new Error(
    `timed out waiting for ${url}: ${lastError instanceof Error ? lastError.message : String(lastError)}`,
  );
}
