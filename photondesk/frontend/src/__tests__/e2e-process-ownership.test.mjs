import { spawn } from "node:child_process";
import { once } from "node:events";
import fs from "node:fs";
import path from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";

import { describe, expect, test } from "vitest";

import {
  selectAvailableLoopbackPort,
  stopChild,
} from "../../scripts/e2e-processes.mjs";

const testDir = path.dirname(fileURLToPath(import.meta.url));
const windowsJobRunner = path.resolve(
  testDir,
  "../../scripts/windows-job-runner.py",
);
const pythonPath =
  process.env.PHOTONDESK_PLAYWRIGHT_PYTHON ??
  path.resolve(
    testDir,
    "../../../../.venv/Scripts/python.exe",
  );

function isRunning(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    if (error?.code === "ESRCH") {
      return false;
    }
    throw error;
  }
}

async function waitForStopped(pid, timeoutMs = 2_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (!isRunning(pid)) {
      return true;
    }
    await delay(25);
  }
  return !isRunning(pid);
}

describe("E2E process ownership", () => {
  test(
    "terminates an owned process tree",
    async () => {
      const childProgram = [
        'const { spawn } = require("node:child_process");',
        "const grandchild = spawn(process.execPath,",
        '  ["-e", "setInterval(() => {}, 1000)"],',
        '  { stdio: "ignore" });',
        "console.log(grandchild.pid);",
        "setInterval(() => {}, 1000);",
      ].join("\n");
      const command = [process.execPath, "-e", childProgram];
      if (process.platform === "win32") {
        expect(fs.existsSync(pythonPath)).toBe(true);
        expect(fs.existsSync(windowsJobRunner)).toBe(true);
      }
      const child = spawn(
        process.platform === "win32" ? pythonPath : command[0],
        process.platform === "win32"
          ? [windowsJobRunner, ...command]
          : command.slice(1),
        {
          detached: process.platform !== "win32",
          stdio: ["ignore", "pipe", "inherit"],
          windowsHide: true,
        },
      );
      let grandchildPid;
      try {
        const [chunk] = await once(child.stdout, "data");
        grandchildPid = Number(chunk.toString().trim());
        expect(Number.isInteger(grandchildPid)).toBe(true);

        await stopChild(child, {
          graceMs: 2_000,
          processGroup: process.platform !== "win32",
        });

        expect(child.exitCode !== null || child.signalCode !== null).toBe(true);
        expect(await waitForStopped(grandchildPid)).toBe(true);
      } finally {
        if (child.exitCode === null && child.signalCode === null) {
          await stopChild(child, {
            graceMs: 2_000,
            processGroup: process.platform !== "win32",
          });
        }
        if (Number.isInteger(grandchildPid) && isRunning(grandchildPid)) {
          process.kill(grandchildPid, "SIGKILL");
        }
      }
    },
    10_000,
  );

  test("selects distinct currently available loopback ports", async () => {
    const first = await selectAvailableLoopbackPort();
    let second = await selectAvailableLoopbackPort();
    while (second === first) {
      second = await selectAvailableLoopbackPort();
    }
    expect(first).toBeGreaterThan(0);
    expect(second).toBeGreaterThan(0);
    expect(second).not.toBe(first);
  });

  test.skipIf(process.platform === "win32")(
    "reaps an owned process group after its leader exits",
    async () => {
      const childProgram = [
        'const { spawn } = require("node:child_process");',
        "const grandchild = spawn(process.execPath,",
        '  ["-e", "setInterval(() => {}, 1000)"],',
        '  { stdio: "ignore" });',
        "grandchild.unref();",
        "console.log(grandchild.pid);",
      ].join("\n");
      const child = spawn(process.execPath, ["-e", childProgram], {
        detached: true,
        stdio: ["ignore", "pipe", "inherit"],
      });
      const childExit = once(child, "exit");
      const [chunk] = await once(child.stdout, "data");
      const grandchildPid = Number(chunk.toString().trim());
      expect(Number.isInteger(grandchildPid)).toBe(true);
      await childExit;
      expect(isRunning(grandchildPid)).toBe(true);

      try {
        await stopChild(child, { graceMs: 2_000, processGroup: true });
        expect(await waitForStopped(grandchildPid)).toBe(true);
      } finally {
        if (isRunning(grandchildPid)) {
          process.kill(-child.pid, "SIGKILL");
        }
      }
    },
    10_000,
  );
});
