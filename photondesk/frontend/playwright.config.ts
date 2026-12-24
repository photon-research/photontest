import path from "node:path";
import os from "node:os";
import fs from "node:fs";
import { defineConfig } from "@playwright/test";

const defaultBackendPort = 30000 + 2 * (process.pid % 10000);
const backendPort = Number(
  process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT ?? defaultBackendPort,
);
process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT = `${backendPort}`;
const frontendPort = Number(
  process.env.PHOTONDESK_PLAYWRIGHT_FRONTEND_PORT ?? backendPort + 1,
);
process.env.PHOTONDESK_PLAYWRIGHT_FRONTEND_PORT = `${frontendPort}`;
const runId = process.env.PLAYWRIGHT_RUN_ID ?? `${process.pid}-${Date.now()}`;
if (!/^[A-Za-z0-9._-]+$/.test(runId) || runId === "." || runId === "..") {
  throw new Error(`invalid PLAYWRIGHT_RUN_ID: ${runId}`);
}
const reuseExistingServers = process.env.PHOTONDESK_PLAYWRIGHT_REUSE_SERVERS === "1";
const globalTimeout = Number(
  process.env.PHOTONDESK_PLAYWRIGHT_GLOBAL_TIMEOUT_MS ?? 35 * 60 * 1000,
);
if (!Number.isInteger(globalTimeout) || globalTimeout < 90_000) {
  throw new Error("PHOTONDESK_PLAYWRIGHT_GLOBAL_TIMEOUT_MS must be an integer >= 90000");
}
const tmpRoot = path.join(os.tmpdir(), "photondesk-playwright", runId);
const isWindows = process.platform === "win32";
const repoRoot = path.resolve("../..");
const backendDir = path.resolve("../backend");
const frontendDir = path.resolve(".");
const e2eDataDir = path.resolve("e2e/fixtures/data");
const pythonPath = path.join(
  repoRoot,
  ".venv",
  isWindows ? "Scripts/python.exe" : "bin/python",
);

if (!reuseExistingServers) {
  fs.rmSync(tmpRoot, { recursive: true, force: true });
  fs.mkdirSync(tmpRoot, { recursive: true });
}

const backendCommand = `"${pythonPath}" -m uvicorn photondesk.main:app --host 127.0.0.1 --port ${backendPort}`;
const viteEntry = path.join(frontendDir, "node_modules", "vite", "bin", "vite.js");
const frontendCommand = `"${process.execPath}" "${viteEntry}" preview --host=127.0.0.1 --port=${frontendPort}`;

export default defineConfig({
  testDir: "./e2e",
  globalTimeout,
  timeout: 90000,
  outputDir: ".tmp/playwright/test-results",
  retries: 0,
  workers: 1,
  use: {
    baseURL: `http://127.0.0.1:${frontendPort}`,
    headless: true,
    screenshot: "only-on-failure",
    trace: "retain-on-failure",
  },
  webServer: [
    {
      command: backendCommand,
      cwd: backendDir,
      env: {
        PHOTONDESK_DB_PATH: path.join(tmpRoot, "photondesk.db"),
        // Script history and other Desk data stay out of the owner's real folder.
        PHOTONDESK_DATA_DIR: path.join(tmpRoot, "data"),
        PHOTONDESK_SCRIPTS_DIR: path.join(tmpRoot, "scripts"),
        PHOTONDESK_DATA_DIRS: e2eDataDir,
        PHOTONDESK_EXAMPLES_DIR: path.resolve("../../examples/dsl_strategies"),
        PYTHONPATH: [backendDir, repoRoot].join(path.delimiter),
      },
      url: `http://127.0.0.1:${backendPort}/api/health`,
      reuseExistingServer: reuseExistingServers,
      timeout: 30000,
    },
    {
      command: frontendCommand,
      cwd: frontendDir,
      env: {
        PHOTONDESK_BACKEND_PORT: `${backendPort}`,
        PHOTONDESK_FRONTEND_HOST: "127.0.0.1",
        PHOTONDESK_FRONTEND_PORT: `${frontendPort}`,
      },
      url: `http://127.0.0.1:${frontendPort}`,
      reuseExistingServer: reuseExistingServers,
      timeout: 45000,
    },
  ],
  projects: [
    {
      name: "chromium",
      use: { browserName: "chromium" },
    },
  ],
});
