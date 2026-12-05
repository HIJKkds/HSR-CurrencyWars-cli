#!/usr/bin/env node
/**
 * cli_plugin/mcp/server.mjs - Standard Model Context Protocol (MCP) stdio server
 * for HSR-CurrencyWars-cli.
 *
 * Compatible with every MCP-capable agent platform:
 *   - Claude Code (.mcp.json / `claude mcp add`)
 *   - OpenAI Codex CLI & IDE Extension (~/.codex/config.toml / `codex mcp add`)
 *   - Google Antigravity & Gemini CLI (~/.gemini/config/mcp_config.json)
 *   - Cursor / Windsurf / VS Code Copilot MCP
 *
 * Zero external npm dependencies: reuses the exact 8 `cw_*` tool definitions and
 * execution handlers from `cli_plugin/dsh/index.js` (single source of truth).
 *
 * Protocol: JSON-RPC 2.0 over stdio (newline-delimited UTF-8 JSON on stdout;
 * diagnostic logs strictly on stderr).
 */
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';
import {
  AGENT_INSTRUCTIONS,
  TOOLS,
  renderJsonText,
  resolvePaths,
  setActiveWorkingDir,
} from '../dsh/index.js';

const SERVER_INFO = {
  name: 'currency-wars',
  version: '1.0.0',
};

const SUPPORTED_PROTOCOL_VERSIONS = new Set([
  '2025-06-18',
  '2025-03-26',
  '2024-11-05',
]);
const DEFAULT_PROTOCOL_VERSION = '2025-06-18';

/**
 * Convert DSH parameter dictionary (`{ field: { type, description, required?: true, ... } }`)
 * into a strict JSON Schema 2020-12 object for MCP `tools/list`.
 */
export function buildMcpInputSchema(paramMap = {}) {
  const properties = {};
  const required = [];
  for (const [key, rawSpec] of Object.entries(paramMap || {})) {
    if (!rawSpec || typeof rawSpec !== 'object') continue;
    const { required: isRequired, ...jsonSchemaProp } = rawSpec;
    properties[key] = jsonSchemaProp;
    if (isRequired === true) required.push(key);
  }
  const schema = {
    type: 'object',
    properties,
    additionalProperties: false,
  };
  if (required.length > 0) schema.required = required;
  return schema;
}

const READ_ONLY_TOOLS = new Set(['cw_status', 'cw_observe', 'cw_query']);
const DESTRUCTIVE_TOOLS = new Set(['cw_act', 'cw_config', 'cw_daemon']);

export function buildMcpToolsList() {
  return TOOLS.map((spec) => ({
    name: spec.name,
    description: spec.description,
    inputSchema: buildMcpInputSchema(spec.parameters),
    annotations: {
      readOnlyHint: READ_ONLY_TOOLS.has(spec.name),
      destructiveHint: DESTRUCTIVE_TOOLS.has(spec.name),
      idempotentHint: READ_ONLY_TOOLS.has(spec.name),
      openWorldHint: false,
    },
  }));
}

const TOOL_BY_NAME = new Map(TOOLS.map((spec) => [spec.name, spec]));

function writeMessage(msg) {
  process.stdout.write(`${JSON.stringify(msg)}\n`);
}

function sendResult(id, result) {
  writeMessage({ jsonrpc: '2.0', id, result });
}

function sendError(id, code, message, data) {
  const error = { code, message };
  if (data !== undefined) error.data = data;
  writeMessage({ jsonrpc: '2.0', id, error });
}

export function createMcpDispatcher(config = {}) {
  const paths = resolvePaths(config);
  setActiveWorkingDir(paths.workingDir);
  const toolCtx = { paths, timeoutMs: Number(config.timeoutMs || 60_000) };
  const inFlight = new Map();

  async function handleRequest(msg) {
    if (!msg || typeof msg !== 'object' || msg.jsonrpc !== '2.0' || typeof msg.method !== 'string') {
      if (msg && Object.prototype.hasOwnProperty.call(msg, 'id')) {
        sendError(msg.id, -32600, 'Invalid Request');
      }
      return;
    }

    const { id, method, params } = msg;
    const isNotification = !Object.prototype.hasOwnProperty.call(msg, 'id') || id === undefined;

    if (method === 'notifications/initialized') {
      return;
    }

    if (method === 'notifications/cancelled') {
      const targetId = params?.requestId;
      const ac = inFlight.get(targetId);
      if (ac) ac.abort(new Error(params?.reason || 'Cancelled by client'));
      return;
    }

    if (method === 'initialize') {
      const reqVer = typeof params?.protocolVersion === 'string' ? params.protocolVersion : '';
      const protocolVersion = SUPPORTED_PROTOCOL_VERSIONS.has(reqVer) ? reqVer : DEFAULT_PROTOCOL_VERSION;
      if (!isNotification) {
        sendResult(id, {
          protocolVersion,
          capabilities: {
            tools: { listChanged: false },
          },
          serverInfo: SERVER_INFO,
          instructions: AGENT_INSTRUCTIONS,
        });
      }
      return;
    }

    if (method === 'ping') {
      if (!isNotification) sendResult(id, {});
      return;
    }

    if (method === 'tools/list') {
      if (!isNotification) {
        sendResult(id, { tools: buildMcpToolsList() });
      }
      return;
    }

    if (method === 'tools/call') {
      const toolName = String(params?.name || '').trim();
      const args = params?.arguments && typeof params.arguments === 'object' ? params.arguments : {};
      const spec = TOOL_BY_NAME.get(toolName);
      if (!spec) {
        if (!isNotification) {
          sendError(id, -32602, `Unknown tool: ${toolName}`);
        }
        return;
      }

      const ac = new AbortController();
      if (!isNotification) inFlight.set(id, ac);
      try {
        const rawResult = await spec.run(toolCtx, args, ac.signal);
        const content = renderJsonText(rawResult);
        const isError = Boolean(rawResult && typeof rawResult === 'object' && rawResult.ok === false);
        if (!isNotification) {
          sendResult(id, { content, isError });
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        if (!isNotification) {
          sendResult(id, {
            content: [{ type: 'text', text: JSON.stringify({ ok: false, error: message }) }],
            isError: true,
          });
        }
      } finally {
        if (!isNotification) inFlight.delete(id);
      }
      return;
    }

    if (!isNotification) {
      sendError(id, -32601, `Method not found: ${method}`);
    }
  }

  return { handleRequest };
}

function startStdioServer() {
  const { handleRequest } = createMcpDispatcher({});
  const pending = new Set();
  const rl = readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });

  rl.on('line', (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      sendError(null, -32700, 'Parse error', String(err));
      return;
    }
    const task = handleRequest(parsed)
      .catch((err) => {
        process.stderr.write(`[currency-wars-mcp] unhandled error: ${String(err)}\n`);
      })
      .finally(() => {
        pending.delete(task);
      });
    pending.add(task);
  });

  rl.on('close', () => {
    void Promise.allSettled([...pending]).then(() => {
      process.exit(0);
    });
  });
}

export function isDirectMainModule() {
  if (!process.argv[1]) return false;
  try {
    const selfPath = fs.realpathSync(fileURLToPath(import.meta.url));
    const entryPath = fs.realpathSync(path.resolve(process.argv[1]));
    return process.platform === 'win32'
      ? selfPath.toLowerCase() === entryPath.toLowerCase()
      : selfPath === entryPath;
  } catch {
    return path.resolve(fileURLToPath(import.meta.url)) === path.resolve(process.argv[1]);
  }
}

// Only start stdio loop when executed directly as main script (not when imported in tests)
if (isDirectMainModule()) {
  startStdioServer();
}
