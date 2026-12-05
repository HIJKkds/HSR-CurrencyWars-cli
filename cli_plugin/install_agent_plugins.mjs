#!/usr/bin/env node
/**
 * Unified idempotent multi-platform Agent plugin installer for HSR-CurrencyWars-cli.
 *
 * Supported targets:
 *   - dsh         : DeepSeek Harness (Cordis plugin + ~/.agents/skills/currency-wars-cli/SKILL.md)
 *   - antigravity : Google Antigravity / Gemini CLI (~/.gemini/config/mcp_config.json + plugins sync)
 *   - claude      : Claude Code (~/.claude/skills/currency-wars-cli/SKILL.md + project .mcp.json)
 *   - codex       : OpenAI Codex CLI (~/.agents/skills/currency-wars-cli/SKILL.md + ~/.codex/config.toml)
 *
 * Usage:
 *   node cli_plugin/install_agent_plugins.mjs                       # install/sync all detected platforms
 *   node cli_plugin/install_agent_plugins.mjs --targets claude,codex
 *   node cli_plugin/install_agent_plugins.mjs --dry-run
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const MCP_SERVER_PATH = path.join(__dirname, 'mcp', 'server.mjs');
const SKILL_SRC_PATH = path.join(__dirname, 'dsh', 'SKILL.md');
const DSH_INSTALLER_PATH = path.join(__dirname, 'dsh', 'install_dsh_plugin.mjs');
const HOME = os.homedir();

function parseArgs(argv) {
  let dryRun = false;
  let targets = ['dsh', 'antigravity', 'claude', 'codex'];
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--dry-run') dryRun = true;
    else if (arg === '--targets' && argv[i + 1]) {
      targets = argv[i + 1].split(',').map((s) => s.trim().toLowerCase()).filter(Boolean);
      i += 1;
    } else if (arg.startsWith('--targets=')) {
      targets = arg.slice('--targets='.length).split(',').map((s) => s.trim().toLowerCase()).filter(Boolean);
    }
  }
  return { dryRun, targets };
}

function syncSkillFile(destPath, { dryRun }) {
  if (!fs.existsSync(SKILL_SRC_PATH)) return { ok: false, reason: 'skill_source_missing', path: destPath };
  if (!dryRun) {
    fs.mkdirSync(path.dirname(destPath), { recursive: true });
    fs.copyFileSync(SKILL_SRC_PATH, destPath);
  }
  return { ok: true, path: destPath, dryRun };
}

function mergeJsonMcpServer(configPath, serverName, serverEntry, { dryRun }) {
  let doc = {};
  if (fs.existsSync(configPath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(configPath, 'utf8'));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) doc = parsed;
    } catch (err) {
      return { ok: false, path: configPath, error: `Invalid JSON: ${String(err)}` };
    }
  }
  const servers = doc.mcpServers && typeof doc.mcpServers === 'object' ? { ...doc.mcpServers } : {};
  servers[serverName] = serverEntry;
  const nextDoc = { ...doc, mcpServers: servers };
  if (!dryRun) {
    fs.mkdirSync(path.dirname(configPath), { recursive: true });
    if (fs.existsSync(configPath)) {
      fs.copyFileSync(configPath, `${configPath}.bak-${Date.now()}`);
    }
    fs.writeFileSync(configPath, `${JSON.stringify(nextDoc, null, 2)}\n`, 'utf8');
  }
  return { ok: true, path: configPath, server: serverName, dryRun };
}

function escapeTomlString(value) {
  return String(value).replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

function upsertCodexTomlMcp(configPath, serverName, command, args, { dryRun }) {
  const header = `[mcp_servers.${serverName}]`;
  const block = [
    header,
    `command = "${escapeTomlString(command)}"`,
    `args = [${args.map((a) => `"${escapeTomlString(a)}"`).join(', ')}]`,
    '',
  ].join('\n');

  let content = fs.existsSync(configPath) ? fs.readFileSync(configPath, 'utf8') : '';
  const sectionRe = new RegExp(`(^|\\n)\\[mcp_servers\\.${serverName.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&')}\\][\\s\\S]*?(?=\\n\\[|$)`);
  let updated;
  if (sectionRe.test(content)) {
    updated = content.replace(sectionRe, (m, lead) => `${lead}${block.trimEnd()}`);
  } else {
    const prefix = content.trim().length > 0 ? `${content.replace(/\s*$/, '\n\n')}` : '';
    updated = `${prefix}${block}`;
  }
  if (!dryRun) {
    fs.mkdirSync(path.dirname(configPath), { recursive: true });
    if (fs.existsSync(configPath)) {
      fs.copyFileSync(configPath, `${configPath}.bak-${Date.now()}`);
    }
    fs.writeFileSync(configPath, updated, 'utf8');
  }
  return { ok: true, path: configPath, server: serverName, dryRun };
}

function installDsh({ dryRun }) {
  if (dryRun) {
    return { platform: 'dsh', dryRun: true, installer: DSH_INSTALLER_PATH };
  }
  try {
    const out = execFileSync(process.execPath, [DSH_INSTALLER_PATH], { encoding: 'utf8' });
    return { platform: 'dsh', ok: true, detail: JSON.parse(out) };
  } catch (err) {
    return { platform: 'dsh', ok: false, error: String(err) };
  }
}

function installAntigravity({ dryRun }) {
  const geminiConfigDir = path.join(HOME, '.gemini', 'config');
  const mcpConfigPath = path.join(geminiConfigDir, 'mcp_config.json');
  const mcpRes = mergeJsonMcpServer(
    mcpConfigPath,
    'currency-wars',
    { command: 'node', args: [MCP_SERVER_PATH] },
    { dryRun },
  );
  const skillPath = path.join(HOME, '.agents', 'skills', 'currency-wars-cli', 'SKILL.md');
  const skillRes = syncSkillFile(skillPath, { dryRun });
  return { platform: 'antigravity', ok: mcpRes.ok && skillRes.ok, mcp: mcpRes, skill: skillRes };
}

function installClaude({ dryRun }) {
  const claudeSkillPath = path.join(HOME, '.claude', 'skills', 'currency-wars-cli', 'SKILL.md');
  const skillRes = syncSkillFile(claudeSkillPath, { dryRun });
  const projectMcpPath = path.join(REPO_ROOT, '.mcp.json');
  const projectMcpRes = mergeJsonMcpServer(
    projectMcpPath,
    'currency-wars',
    { type: 'stdio', command: 'node', args: ['cli_plugin/mcp/server.mjs'] },
    { dryRun },
  );
  return {
    platform: 'claude',
    ok: skillRes.ok && projectMcpRes.ok,
    skill: skillRes,
    projectMcp: projectMcpRes,
    cliHint: `claude mcp add --transport stdio --scope user currency-wars -- node "${MCP_SERVER_PATH}"`,
  };
}

function installCodex({ dryRun }) {
  const codexSkillPath = path.join(HOME, '.agents', 'skills', 'currency-wars-cli', 'SKILL.md');
  const skillRes = syncSkillFile(codexSkillPath, { dryRun });
  const codexDir = path.join(HOME, '.codex');
  const codexConfigPath = path.join(codexDir, 'config.toml');
  let mcpRes;
  if (fs.existsSync(codexDir) || process.env.CW_FORCE_CODEX_CONFIG === '1') {
    mcpRes = upsertCodexTomlMcp(codexConfigPath, 'currency-wars', 'node', [MCP_SERVER_PATH], { dryRun });
  } else {
    mcpRes = { ok: true, skipped: true, reason: 'codex_dir_not_found', path: codexConfigPath };
  }
  return {
    platform: 'codex',
    ok: skillRes.ok && mcpRes.ok,
    skill: skillRes,
    mcp: mcpRes,
    cliHint: `codex mcp add currency-wars -- node "${MCP_SERVER_PATH}"`,
  };
}

const HANDLERS = {
  dsh: installDsh,
  antigravity: installAntigravity,
  claude: installClaude,
  codex: installCodex,
};

function main() {
  const { dryRun, targets } = parseArgs(process.argv.slice(2));
  const results = {};
  for (const target of targets) {
    const fn = HANDLERS[target];
    results[target] = fn ? fn({ dryRun }) : { ok: false, error: `Unknown target: ${target}` };
  }
  const ok = targets.length > 0 && Object.values(results).every((r) => Boolean(r) && r.ok !== false);
  console.log(JSON.stringify({ ok, dryRun, mcpServer: MCP_SERVER_PATH, results }, null, 2));
  if (!ok) process.exitCode = 1;
}

main();
