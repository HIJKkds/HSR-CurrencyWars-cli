/**
 * Idempotent installer for the native DeepSeek Harness (DSH) Currency Wars plugin:
 *   1. Copies `dsh-currency-wars` (package.json + index.js) into ~/.dsh/profiles/<profile>/node_modules/
 *   2. Registers `- id: currency-wars / name: dsh-currency-wars` in cordis.patch.yml (with timestamped backup)
 *   3. Syncs the DSH global skill into ~/.agents/skills/currency-wars-cli/SKILL.md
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


function main() {
  const argProfiles = process.argv.slice(2).filter(Boolean);
  const profiles = argProfiles.length > 0 ? argProfiles : ['desktop', 'headless', 'web'];
  const results = profiles.map(installIntoProfile);
  const skillPath = syncGlobalSkill();
  console.log(JSON.stringify({ ok: true, profiles: results, skillPath }, null, 2));
}

main();
