// The lines the Connect dialog shows (G6): start this install's MCP server
// (python -m photontest_mcp) with the owner's script folders as data roots.

import type { AgentConnectInfo } from "@/api/agentGui";

/** POSIX shell quoting: plain words stay as they are. */
export function shellQuote(word: string): string {
  return /^[\w@%+=:,./-]+$/.test(word) ? word : `'${word.replace(/'/g, `'\\''`)}'`;
}

export function serverArgs(info: AgentConnectInfo): string[] {
  return [...info.command.slice(1), ...info.data_roots.flatMap((root) => ["--data-root", root])];
}

export function claudeCodeLine(info: AgentConnectInfo): string {
  return ["claude", "mcp", "add", "photontest", "--", info.command[0], ...serverArgs(info)].map(shellQuote).join(" ");
}

export function codexConfig(info: AgentConnectInfo): string {
  const args = serverArgs(info).map((a) => JSON.stringify(a)).join(", ");
  return `[mcp_servers.photontest]\ncommand = ${JSON.stringify(info.command[0])}\nargs = [${args}]`;
}

export function genericMcpConfig(info: AgentConnectInfo): string {
  return JSON.stringify({ mcpServers: { photontest: { command: info.command[0], args: serverArgs(info) } } }, null, 2);
}

export const EXAMPLE_PROMPTS = [
  "Look at the script I have open in PhotonDesk and explain the line my cursor is on.",
  "Run my open script, then show me its Trades tab in Desk.",
  "Get a picture of my latest run's equity and drawdown and tell me what stands out.",
  "Check my open script for errors and show me the first problem line in Desk.",
];
