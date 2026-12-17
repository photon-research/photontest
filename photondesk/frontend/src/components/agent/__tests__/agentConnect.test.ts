import { describe, it, expect } from "vitest";
import { claudeCodeLine, codexConfig, genericMcpConfig, shellQuote } from "../agentConnect";

const info = { command: ["/opt/pt/.venv/bin/python", "-m", "photontest_mcp"], data_roots: ["/home/me/my scripts"] };

describe("Connect your agent lines", () => {
  it("quotes only what the shell needs", () => {
    expect(shellQuote("/a/b-c.py")).toBe("/a/b-c.py");
    expect(shellQuote("it's here")).toBe(`'it'\\''s here'`);
  });

  it("starts this install's MCP server with the script folders as data roots", () => {
    expect(claudeCodeLine(info)).toBe(
      "claude mcp add photontest -- /opt/pt/.venv/bin/python -m photontest_mcp --data-root '/home/me/my scripts'",
    );
    expect(codexConfig(info)).toBe(
      '[mcp_servers.photontest]\ncommand = "/opt/pt/.venv/bin/python"\nargs = ["-m", "photontest_mcp", "--data-root", "/home/me/my scripts"]',
    );
    expect(JSON.parse(genericMcpConfig(info)).mcpServers.photontest.args).toEqual(
      ["-m", "photontest_mcp", "--data-root", "/home/me/my scripts"],
    );
  });
});
