import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  selectAvailableLoopbackPort,
  stopChild,
  waitForHttp,
} from "./e2e-processes.mjs";


const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const frontendDir = path.resolve(scriptDir, "..");
const repoRoot = path.resolve(frontendDir, "../..");
const backendDir = path.resolve(frontendDir, "../backend");
const isWindows = process.platform === "win32";
const pythonPath =
  process.env.PHOTONDESK_PLAYWRIGHT_PYTHON ??
  path.join(repoRoot, ".venv", isWindows ? "Scripts/python.exe" : "bin/python");
const runId =
  process.env.PLAYWRIGHT_RUN_ID ?? `${process.pid}-${Date.now()}`;
if (
  !/^[A-Za-z0-9._-]+$/.test(runId) ||
  runId === "." ||
  runId === ".."
) {
  throw new Error(`invalid PLAYWRIGHT_RUN_ID: ${runId}`);
}
const tmpRoot = path.join(os.tmpdir(), "photondesk-playwright", runId);
const e2eDataDir = path.resolve(frontendDir, "e2e/fixtures/data");
const viteEntry = path.join(
  frontendDir,
  "node_modules",
  "vite",
  "bin",
  "vite.js",
);
const playwrightEntry = path.join(
  frontendDir,
  "node_modules",
  "@playwright",
  "test",
  "cli.js",
);
const windowsJobRunner = path.join(scriptDir, "windows-job-runner.py");

function requireFile(file, label) {
  if (!fs.existsSync(file)) {
    throw new Error(`${label} not found: ${file}`);
  }
}

function requirePort(port, label) {
  if (!Number.isInteger(port) || port < 1 || port > 65_535) {
    throw new Error(`${label} must be an integer between 1 and 65535`);
  }
}

function childExit(child) {
  return new Promise((resolve, reject) => {
    child.once("error", reject);
    child.once("exit", (code, signal) => resolve({ code, signal }));
  });
}

async function main() {
  requireFile(pythonPath, "PhotonTest Python");
  requireFile(viteEntry, "Vite entry point");
  requireFile(playwrightEntry, "Playwright entry point");
  if (isWindows) {
    requireFile(windowsJobRunner, "Windows job runner");
  }
  const configuredBackendPort =
    process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT === undefined
      ? undefined
      : Number(process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT);
  const configuredFrontendPort =
    process.env.PHOTONDESK_PLAYWRIGHT_FRONTEND_PORT === undefined
      ? undefined
      : Number(process.env.PHOTONDESK_PLAYWRIGHT_FRONTEND_PORT);
  const backendPort =
    configuredBackendPort ?? (await selectAvailableLoopbackPort());
  let frontendPort =
    configuredFrontendPort ?? (await selectAvailableLoopbackPort());
  while (frontendPort === backendPort && configuredFrontendPort === undefined) {
    frontendPort = await selectAvailableLoopbackPort();
  }
  requirePort(backendPort, "backend port");
  requirePort(frontendPort, "frontend port");
  if (backendPort === frontendPort) {
    throw new Error("backend and frontend ports must differ");
  }

  fs.rmSync(tmpRoot, { recursive: true, force: true });
  fs.mkdirSync(tmpRoot, { recursive: true });

  const sharedEnv = {
    ...process.env,
    PHOTONDESK_PLAYWRIGHT_BACKEND_PORT: `${backendPort}`,
    PHOTONDESK_PLAYWRIGHT_FRONTEND_PORT: `${frontendPort}`,
    PHOTONDESK_PLAYWRIGHT_REUSE_SERVERS: "1",
    PLAYWRIGHT_RUN_ID: runId,
  };
  const backend = spawn(
    pythonPath,
    [
      "-m",
      "uvicorn",
      "photondesk.main:app",
      "--host",
      "127.0.0.1",
      "--port",
      `${backendPort}`,
    ],
    {
      cwd: backendDir,
      env: {
        ...sharedEnv,
        PHOTONDESK_DB_PATH: path.join(tmpRoot, "photondesk.db"),
        // Script history, tries, snapshots and scripts stay out of the owner's real folders.
        PHOTONDESK_DATA_DIR: path.join(tmpRoot, "data"),
        PHOTONDESK_SCRIPTS_DIR: path.join(tmpRoot, "scripts"),
        PHOTONDESK_DATA_DIRS: e2eDataDir,
        PHOTONDESK_EXAMPLES_DIR: path.resolve(
          repoRoot,
          "examples/dsl_strategies",
        ),
        PYTHONPATH: [backendDir, repoRoot].join(path.delimiter),
      },
      stdio: "inherit",
      windowsHide: true,
      detached: !isWindows,
    },
  );
  const owned = [{ child: backend, processGroup: !isWindows }];

  try {
    await waitForHttp(`http://127.0.0.1:${backendPort}/api/health`, backend, {
      timeoutMs: 90_000,
    });

    const frontend = spawn(
      process.execPath,
      [
        viteEntry,
        "preview",
        "--host=127.0.0.1",
        `--port=${frontendPort}`,
        "--strictPort",
      ],
      {
        cwd: frontendDir,
        env: {
          ...sharedEnv,
          PHOTONDESK_BACKEND_PORT: `${backendPort}`,
          PHOTONDESK_FRONTEND_HOST: "127.0.0.1",
          PHOTONDESK_FRONTEND_PORT: `${frontendPort}`,
        },
        stdio: "inherit",
        windowsHide: true,
        detached: !isWindows,
      },
    );
    owned.push({ child: frontend, processGroup: !isWindows });
    await waitForHttp(`http://127.0.0.1:${frontendPort}`, frontend, {
      timeoutMs: 90_000,
    });

    const playwrightCommand = [
      process.execPath,
      playwrightEntry,
      "test",
      ...process.argv.slice(2),
    ];
    const playwright = spawn(
      isWindows ? pythonPath : playwrightCommand[0],
      isWindows
        ? [windowsJobRunner, ...playwrightCommand]
        : playwrightCommand.slice(1),
      {
        cwd: frontendDir,
        env: sharedEnv,
        stdio: "inherit",
        windowsHide: true,
        detached: !isWindows,
      },
    );
    owned.push({ child: playwright, processGroup: !isWindows });
    const result = await childExit(playwright);
    if (result.signal !== null) {
      throw new Error(`Playwright terminated by ${result.signal}`);
    }
    return result.code ?? 1;
  } finally {
    const errors = [];
    for (const { child, processGroup } of owned.reverse()) {
      try {
        await stopChild(child, { processGroup });
      } catch (error) {
        errors.push(error);
      }
    }
    if (errors.length) {
      throw new AggregateError(errors, "failed to stop owned E2E processes");
    }
  }
}

process.exitCode = await main();
