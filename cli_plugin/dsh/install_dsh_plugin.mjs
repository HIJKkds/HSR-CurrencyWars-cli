/**
 * Idempotent installer for the native DeepSeek Harness (DSH) Currency Wars plugin:
 *   1. Copies `dsh-currency-wars` (package.json + index.js) into ~/.dsh/profiles/<profile>/node_modules/
 *   2. Registers `- id: currency-wars / name: dsh-currency-wars` in cordis.patch.yml (with timestamped backup)
 *   3. Syncs the DSH global skill into ~/.agents/skills/currency-wars-cli/SKILL.md
 *   4. Syncs the Antigravity (Gemini) plugin copy: skills/currency-wars-cli/SKILL.md + scripts/{cw.cmd,cw.ps1}
 *      (only when ~/.gemini/config/plugins/currency-wars-cli already exists, so clean machines are unaffected)
 *
 * Usage:
 *   node install_dsh_plugin.mjs              # installs to all existing profiles (desktop/headless/web)
 *   node install_dsh_plugin.mjs desktop      # installs only to desktop profile
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DSH_HOME = process.env.DSH_HOME || path.join(os.homedir(), '.dsh');
const AGENTS_SKILLS_DIR = path.join(os.homedir(), '.agents', 'skills', 'currency-wars-cli');
/** Antigravity (Gemini) user-level plugin root; synced only when the plugin is already installed. */
const ANTIGRAVITY_PLUGIN_DIR =
  process.env.CW_ANTIGRAVITY_DIR || path.join(os.homedir(), '.gemini', 'config', 'plugins', 'currency-wars-cli');
/** Repo-side sources for the Antigravity plugin copy (kept next to dsh/ so both stay in one diff). */
const ANTIGRAVITY_SRC_DIR = path.resolve(__dirname, '..', 'antigravity');

function installIntoProfile(profileName) {
  const profileDir = path.join(DSH_HOME, 'profiles', profileName);
  if (!fs.existsSync(profileDir)) {
    return { profile: profileName, skipped: true, reason: 'profile_dir_not_found' };
  }

  const targetModDir = path.join(profileDir, 'node_modules', 'dsh-currency-wars');
  fs.mkdirSync(targetModDir, { recursive: true });
  for (const file of ['package.json', 'index.js']) {
    fs.copyFileSync(path.join(__dirname, file), path.join(targetModDir, file));
  }
  const detectedAppDir = path.resolve(__dirname, '..', '..', 'autochess');
  const detectedPyBin = path.resolve(__dirname, '..', '..', 'YOLO', '.venv', 'Scripts', 'python.exe');
  const runtimePaths = {
    appDir: process.env.CW_APP_DIR || detectedAppDir,
    pythonBin: process.env.CW_PYTHON || detectedPyBin,
    installedFrom: __dirname,
  };
  fs.writeFileSync(
    path.join(targetModDir, 'runtime_paths.json'),
    `${JSON.stringify(runtimePaths, null, 2)}\n`,
    'utf8',
  );

  const patchFile = path.join(profileDir, 'cordis.patch.yml');
  let patchText = fs.existsSync(patchFile) ? fs.readFileSync(patchFile, 'utf8') : '[]\n';
  let patched = false;
  let backupPath = null;

  if (!patchText.includes('dsh-currency-wars')) {
    backupPath = `${patchFile}.bak-${Date.now()}`;
    fs.writeFileSync(backupPath, patchText, 'utf8');

    const trimmed = patchText.trim();
    const insertBlock = [
      '- insert:',
      '    - id: currency-wars',
      '      name: dsh-currency-wars',
      '',
    ].join('\n');

    let updated;
    if (trimmed === '[]' || trimmed.endsWith('\n[]')) {
      updated = patchText.replace(/\[\]\s*$/, `${insertBlock}`);
    } else {
      updated = `${patchText.replace(/\s*$/, '\n')}${insertBlock}`;
    }
    fs.writeFileSync(patchFile, updated, 'utf8');
    patched = true;
  }

  return {
    profile: profileName,
    skipped: false,
    moduleDir: targetModDir,
    patchFile,
    patched,
    backupPath,
  };
}

function syncGlobalSkill() {
  const srcSkill = path.join(__dirname, 'SKILL.md');
  if (!fs.existsSync(srcSkill)) return null;
  fs.mkdirSync(AGENTS_SKILLS_DIR, { recursive: true });
  const dstSkill = path.join(AGENTS_SKILLS_DIR, 'SKILL.md');
  fs.copyFileSync(srcSkill, dstSkill);
  return dstSkill;
}


/**
 * Sync the Antigravity (Gemini) plugin copy from `cli_plugin/antigravity/`.
 *
 * The installed plugin lives outside this repo, so it drifts silently: this keeps its SKILL.md and
 * launcher scripts identical to the repo source. Never throws — a missing Antigravity install (clean
 * CI machine, other user) must not fail the DSH install.
 */
function syncAntigravityPlugin() {
  const result = { dir: ANTIGRAVITY_PLUGIN_DIR, synced: [], skipped: false, error: null };
  try {
    if (!fs.existsSync(ANTIGRAVITY_PLUGIN_DIR)) {
      result.skipped = true;
      result.reason = 'antigravity_plugin_not_installed';
      return result;
    }
    const hasDedicatedSrc = fs.existsSync(ANTIGRAVITY_SRC_DIR);
    const cliRoot = path.resolve(__dirname, '..');
    const skillDstDir = path.join(ANTIGRAVITY_PLUGIN_DIR, 'skills', 'currency-wars-cli');
    const scriptsDstDir = path.join(ANTIGRAVITY_PLUGIN_DIR, 'scripts');
    fs.mkdirSync(skillDstDir, { recursive: true });
    fs.mkdirSync(scriptsDstDir, { recursive: true });
    const plan = [
      [hasDedicatedSrc ? path.join(ANTIGRAVITY_SRC_DIR, 'SKILL.md') : path.join(__dirname, 'SKILL.md'), path.join(skillDstDir, 'SKILL.md')],
      [hasDedicatedSrc ? path.join(ANTIGRAVITY_SRC_DIR, 'cw.cmd') : path.join(cliRoot, 'cw.cmd'), path.join(scriptsDstDir, 'cw.cmd')],
      [hasDedicatedSrc ? path.join(ANTIGRAVITY_SRC_DIR, 'cw.ps1') : path.join(cliRoot, 'cw.ps1'), path.join(scriptsDstDir, 'cw.ps1')],
    ];
    for (const [src, dst] of plan) {
      if (!fs.existsSync(src)) continue;
      fs.copyFileSync(src, dst);
      result.synced.push(dst);
    }
    return result;
  } catch (error) {
    result.error = String(error && error.message ? error.message : error);
    return result;
  }
}

function main() {
  const argProfiles = process.argv.slice(2).filter(Boolean);
  const profiles = argProfiles.length > 0 ? argProfiles : ['desktop', 'headless', 'web'];
  const results = profiles.map(installIntoProfile);
  const skillPath = syncGlobalSkill();
  const antigravity = syncAntigravityPlugin();
  console.log(JSON.stringify({ ok: true, profiles: results, skillPath, antigravity }, null, 2));
}

main();
