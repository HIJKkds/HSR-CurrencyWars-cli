/**
 * dsh-currency-wars - Native DeepSeek Harness (DSH) Cordis plugin
 *
 * Exposes Honkai: Star Rail Currency Wars vision perception + human-like Win32 input
 * as first-class DSH agent tools (`cw_status`, `cw_daemon`, `cw_observe`, `cw_act`,
 * `cw_query`, `cw_config`). The plugin owns screen capture, YOLO/ArcFace/DeepMetric/OCR
 * recognition, structured handle mapping, and safe Win32 execution; the DSH agent focuses
 * purely on gameplay strategy and decision-making.
 */
import { execFile } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);
const __dirname = dirname(fileURLToPath(import.meta.url));

export const name = 'currency-wars';
export const inject = ['tools', 'systemPrompt'];

function detectDefaultWorkingDir() {
  const envDir = process.env.CW_APP_DIR || process.env.CW_WORKING_DIR;
  if (envDir) return envDir;
  for (const rel of ['../../autochess', '..', '../../working']) {
    const cand = resolve(__dirname, rel);
    if (existsSync(join(cand, 'core', 'agent_bridge', 'cli.py'))) {
      return cand;
    }
  }
  return 'A:\\StarRailAutoChess\\autochess';
}

function detectDefaultPythonBin(workingDir) {
  const envPy = process.env.CW_PYTHON || process.env.CW_PYTHON_BIN;
  if (envPy) return envPy;
  const siblingVenv = resolve(workingDir, '..', 'YOLO', '.venv', 'Scripts', 'python.exe');
  if (existsSync(siblingVenv)) return siblingVenv;
  return 'A:\\StarRailAutoChess\\YOLO\\.venv\\Scripts\\python.exe';
}

const DEFAULT_WORKING_DIR = detectDefaultWorkingDir();
const DEFAULT_PYTHON_BIN = detectDefaultPythonBin(DEFAULT_WORKING_DIR);
const DEFAULT_HOST = process.env.CW_DAEMON_HOST || '127.0.0.1';
const DEFAULT_PORT = Number(process.env.CW_DAEMON_PORT || 18766);

let defineToolFn = (spec) => spec;
try {
  const mod = await import('@deepseek-ai/dsh-tools');
  if (typeof mod?.defineTool === 'function') {
    defineToolFn = mod.defineTool;
  }
} catch {
  // Standalone / unit-test fallback outside DSH runtime
}

function resolvePaths(config = {}) {
  const workingDir = String(config.appDir || config.workingDir || DEFAULT_WORKING_DIR);
  const pyCandidate = String(config.pythonBin || detectDefaultPythonBin(workingDir) || DEFAULT_PYTHON_BIN);
  const pythonBin = existsSync(pyCandidate) ? pyCandidate : 'python';
  const host = String(config.host || DEFAULT_HOST);
  const port = Number(config.port || DEFAULT_PORT);
  const explicitEndpoint = Boolean(config.host || config.port);
  return { workingDir, pythonBin, host, port, explicitEndpoint };
}

function readDaemonState(workingDir) {
  const statePath = join(workingDir, 'logs', 'cw_bridge_daemon.json');
  if (!existsSync(statePath)) return null;
  try {
    const parsed = JSON.parse(readFileSync(statePath, 'utf8'));
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch {
    return null;
  }
}

function getEndpoint(paths) {
  if (paths.explicitEndpoint) {
    return { host: paths.host, port: paths.port, baseUrl: `http://${paths.host}:${paths.port}` };
  }
  const st = readDaemonState(paths.workingDir);
  const host = st?.host ? String(st.host) : paths.host;
  const port = Number(st?.port || paths.port);
  return { host, port, baseUrl: `http://${host}:${port}` };
}

async function fetchJson(url, { method = 'GET', body, timeoutMs = 30_000, signal } = {}) {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(new Error(`Request timeout (${timeoutMs}ms)`)), timeoutMs);
  const onAbort = () => ac.abort(signal?.reason);
  if (signal) {
    if (signal.aborted) ac.abort(signal.reason);
    else signal.addEventListener('abort', onAbort, { once: true });
  }
  try {
    const res = await fetch(url, {
      method,
      headers: body !== undefined ? { 'content-type': 'application/json; charset=utf-8' } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: ac.signal,
    });
    const text = await res.text();
    const parsed = text ? JSON.parse(text) : {};
    if (!res.ok) {
      throw new Error(parsed?.error || `HTTP ${res.status}: ${text.slice(0, 300)}`);
    }
    return parsed;
  } finally {
    clearTimeout(timer);
    if (signal) signal.removeEventListener('abort', onAbort);
  }
}

async function daemonHealth(paths, timeoutMs = 1200, signal) {
  const ep = getEndpoint(paths);
  try {
    const res = await fetchJson(`${ep.baseUrl}/health`, { method: 'GET', timeoutMs, signal });
    return res && res.ok ? { ...res, _endpoint: ep } : null;
  } catch {
    return null;
  }
}

async function runCli(paths, cliArgs, { timeoutMs = 45_000, signal } = {}) {
  const env = {
    ...process.env,
    PYTHONUTF8: '1',
    PYTHONPATH: process.env.PYTHONPATH
      ? `${paths.workingDir};${process.env.PYTHONPATH}`
      : paths.workingDir,
  };
  let stdout = '';
  let stderr = '';
  let execErr = null;
  try {
    const res = await execFileAsync(
      paths.pythonBin,
      ['-m', 'core.agent_bridge.cli', ...cliArgs],
      {
        cwd: paths.workingDir,
        env,
        timeout: timeoutMs,
        maxBuffer: 8 * 1024 * 1024,
        windowsHide: true,
        signal,
      },
    );
    stdout = String(res.stdout || '');
    stderr = String(res.stderr || '');
  } catch (err) {
    execErr = err;
    stdout = String(err?.stdout || '');
    stderr = String(err?.stderr || '');
  }
  const trimmed = stdout.trim();
  if (trimmed) {
    try {
      return JSON.parse(trimmed);
    } catch (err) {
      return {
        ok: false,
        error: `Failed to parse CLI JSON: ${err instanceof Error ? err.message : String(err)}`,
        raw: trimmed.slice(0, 500),
      };
    }
  }
  const errMsg = stderr.trim() || (execErr instanceof Error ? execErr.message : String(execErr || 'Empty CLI stdout'));
  return { ok: false, error: errMsg.slice(0, 800) };
}

async function ensureDaemonOrDirect(paths, { autoDaemon = false, dryRun = false, signal } = {}) {
  const live = await daemonHealth(paths, 1000, signal);
  if (live) return live._endpoint;
  if (!autoDaemon) return null;
  const args = ['--host', paths.host, '--port', String(paths.port), 'daemon', 'start'];
  if (dryRun) args.push('--dry-run');
  const boot = await runCli(paths, args, { timeoutMs: 45_000, signal });
  if (boot && boot.ok) {
    return getEndpoint(paths);
  }
  return null;
}

function renderJsonText(value) {
  return [{ type: 'text', text: JSON.stringify(value, null, 2) }];
}

export function apply(ctx, config = {}) {
  const paths = resolvePaths(config);
  const timeoutMs = Number(config.timeoutMs || 60_000);

  if (ctx.systemPrompt && typeof ctx.systemPrompt.section === 'function') {
    ctx.systemPrompt.section({
      name: 'tool:currency-wars',
      order: 155,
      text: [
        'Use ONLY the native `cw_*` tools (`cw_status`, `cw_daemon`, `cw_observe`, `cw_act`, `cw_query`, `cw_config`, `cw_overlay`) to play or analyze Honkai: Star Rail Currency Wars—do NOT shell out to `cw.cmd` when these native tools are available.',
        'The plugin owns low-rate on-demand screen capture (`on_demand`, zero idle 60fps polling), YOLO/ArcFace/DeepMetric/OCR vision, semantic handle mapping (`front:i`, `back:i`, `bench:i`, `shop:i`, `bag:i`, `card:i`, `mineral:i`, `btn:*`), and Win32 execution; you own strategy and decisions.',
        'JSON-First Rule (Minimize Image Reading): Rely primarily on the structured JSON returned by `cw_observe(with_hints=true, compact=true)` (`state`, `hud`, `board`, `bench`, `shop`, `bag`, `modal`, `buttons`, `ocr_summary`, `hints`). Do NOT pass `save_annotated` or read screenshots during normal turns—only save/inspect a temporary screenshot (`save_annotated="temp"`) as a rare last resort if `state.id=="unknown"` persists across multiple observes or structured fields/OCR cannot explain the screen.',
        'Startup sequence (once per match): (1) `cw_daemon(command="start", overlay=true)` (real mode auto-elevates via UAC and opens the always-on-top overlay; pass `dry_run=true` to rehearse), (2) `cw_status()`—verify `window.found==true`, `admin==true` (for live clicks), and if `window.foreground==false` call `cw_act(action="focus")`, (3) `cw_observe(with_hints=true, compact=true)` before any handle action.',
        'State routing: if `hud.is_modal==true` (env/strategy/protagonist/supply/encounter/tea_break/boss_preview/settlement), use `pick_card` (`card:i`, `confirm=true`) or `confirm`—never `buy`; if `hud.in_action==true`, never click `battle`—poll with `wait` + `cw_observe()` (or `key("v")` for auto-battle); in prep phase (`shop_decision`/`combat` with `in_action==false`), if `hud.shop_open==false` call `toggle_shop` first.',
        'Proactively share brief thinking & next-step plan (1-3 concise sentences): pass `thought`/`thinking` and `next_plan` on `cw_act(...)` or call `cw_overlay(command="say", thinking="...", next_plan="...", output="...")`.',
        'Never guess bonds, costs, or recipes—call `cw_query(...)`. Respect the `随便骰子` 0-item rule and protected-unit sell guard.',
      ].join(' '),
    });
  }

  const registerSafely = (definition) => {
    try {
      ctx.tools.register(definition);
    } catch (error) {
      ctx.logger?.warn?.(
        `dsh-currency-wars: failed to register ${definition?.name} (${String(error)})`,
      );
    }
  };

  // 1. cw_status
  registerSafely(
    defineToolFn({
      name: 'cw_status',
      description:
        'Inspect Honkai: Star Rail game window status (found/foreground), admin privilege, dry_run mode, and whether the hot local vision+action daemon is running.',
      parameters: {},
      output: {
        schema: { type: 'object', additionalProperties: true },
        render: (_args, value) => renderJsonText(value),
      },
      timeoutMs: 15_000,
      isConcurrencySafe: () => true,
      async execute(_args, exec) {
        const live = await daemonHealth(paths, 1500, exec?.signal);
        if (live) {
          const { _endpoint, ...rest } = live;
          return rest;
        }
        return runCli(paths, ['--direct', 'status'], { timeoutMs: 15_000, signal: exec?.signal });
      },
    }),
  );

  // 2. cw_daemon
  registerSafely(
    defineToolFn({
      name: 'cw_daemon',
      description:
        'Start, stop, or inspect the local loopback Currency Wars vision+action daemon (127.0.0.1:18766). Keeps YOLO + ArcFace + DeepMetric + PaddleOCR warm in memory (<150ms per frame). When starting in real control mode (`dry_run=false`), automatically requests Windows Administrator privilege via standard UAC prompt so Win32 input works with elevated Honkai: Star Rail without needing DSH itself to run as Admin.',
      parameters: {
        command: {
          type: 'string',
          required: true,
          enum: ['start', 'stop', 'restart', 'status'],
          description: 'Daemon lifecycle action: start, stop, restart, or status.',
        },
        dry_run: {
          type: 'boolean',
          description: 'When starting/restarting, run in safe dry-run mode (no real mouse/keyboard input; skips UAC unless elevated=true).',
        },
        elevated: {
          type: 'boolean',
          description: 'Request Windows Administrator privilege via standard UAC prompt (default true when dry_run is false; false when dry_run is true). Automatically replaces a running non-admin daemon if set true.',
        },
        overlay: {
          type: 'boolean',
          description: 'Open the always-on-top Agent thinking overlay once the daemon is ready.',
        },
        click_mode: {
          type: 'string',
          enum: ['physical', 'fast_restore', 'background_msg'],
          description: 'Win32 click injection mode.',
        },
        capture_mode: {
          type: 'string',
          enum: ['on_demand', 'stream'],
          description: 'Kernel screen capture mode: on_demand (default, slow low-overhead single-frame on observe) or stream (low-FPS capped stream).',
        },
        capture_fps: {
          type: 'number',
          description: 'Max capture FPS in stream mode (default 2.0).',
        },
        capture_min_interval_s: {
          type: 'number',
          description: 'Minimum seconds between consecutive live captures (default 0.35).',
        },
        no_foreground_guard: {
          type: 'boolean',
          description: 'When starting/restarting, disable the Star Rail foreground window guard.',
        },
        device: {
          type: 'string',
          description: 'Inference device override: auto, cuda, or cpu.',
        },
        lazy_vision: {
          type: 'boolean',
          description: 'Defer loading vision models until the first `cw_observe` call.',
        },
      },
      output: {
        schema: { type: 'object', additionalProperties: true },
        render: (_args, value) => renderJsonText(value),
      },
      timeoutMs,
      isConcurrencySafe: () => false,
      async execute(args, exec) {
        const cmd = String(args?.command || 'status').trim().toLowerCase();
        if (cmd === 'status') {
          const live = await daemonHealth(paths, 1500, exec?.signal);
          if (live) {
            const { _endpoint, ...rest } = live;
            return { ok: true, running: true, admin: Boolean(rest.admin), status: rest };
          }
          return { ok: true, running: false, host: paths.host, port: paths.port };
        }
        if (cmd === 'stop') {
          const live = await daemonHealth(paths, 1500, exec?.signal);
          if (!live) return { ok: true, stopped: false, message: 'Daemon is not running.' };
          const res = await fetchJson(`${live._endpoint.baseUrl}/shutdown`, {
            method: 'POST',
            body: {},
            timeoutMs: 5_000,
            signal: exec?.signal,
          });
          // Wait briefly for loopback port release so immediate restart never races
          const deadline = Date.now() + 3000;
          while (Date.now() < deadline) {
            const stillUp = await daemonHealth(paths, 350, exec?.signal);
            if (!stillUp) break;
            await new Promise((r) => setTimeout(r, 120));
          }
          return { ok: true, stopped: true, detail: res };
        }
        const subCmd = cmd === 'restart' ? 'restart' : 'start';
        const cliArgs = ['--host', paths.host, '--port', String(paths.port), 'daemon', subCmd];
        if (args?.dry_run) cliArgs.push('--dry-run');
        if (args?.elevated === true) cliArgs.push('--elevate');
        else if (args?.elevated === false) cliArgs.push('--no-elevate');
        if (args?.overlay) cliArgs.push('--overlay');
        if (args?.click_mode) cliArgs.push('--click-mode', String(args.click_mode));
        if (args?.capture_mode) cliArgs.push('--capture-mode', String(args.capture_mode));
        if (typeof args?.capture_fps === 'number') cliArgs.push('--capture-fps', String(args.capture_fps));
        if (typeof args?.capture_min_interval_s === 'number') cliArgs.push('--capture-interval', String(args.capture_min_interval_s));
        if (args?.no_foreground_guard) cliArgs.push('--no-foreground-guard');
        if (args?.device) cliArgs.push('--device', String(args.device));
        if (args?.lazy_vision) cliArgs.push('--lazy-vision');
        return runCli(paths, cliArgs, { timeoutMs: 50_000, signal: exec?.signal });
      },
    }),
  );

  // 3. cw_config
  registerSafely(
    defineToolFn({
      name: 'cw_config',
      description:
        'Live-toggle runtime safety, input, and capture-rate settings on the running Currency Wars daemon (`dry_run`, `require_foreground`, `click_mode`, `capture_mode`, `capture_fps`, `capture_min_interval_s`).',
      parameters: {
        dry_run: { type: 'boolean', description: 'true = simulate actions only; false = send real Win32 inputs.' },
        require_foreground: { type: 'boolean', description: 'Require Star Rail window to be in the foreground.' },
        click_mode: {
          type: 'string',
          enum: ['physical', 'fast_restore', 'background_msg'],
          description: 'Win32 click injection mode.',
        },
        capture_mode: {
          type: 'string',
          enum: ['on_demand', 'stream'],
          description: 'Capture mode: on_demand (default low-overhead) or stream (low-FPS capped).',
        },
        capture_fps: { type: 'number', description: 'Max FPS in stream mode (default 2.0).' },
        capture_min_interval_s: { type: 'number', description: 'Minimum seconds between live captures (default 0.35).' },
      },
      output: {
        schema: { type: 'object', additionalProperties: true },
        render: (_args, value) => renderJsonText(value),
      },
      timeoutMs: 10_000,
      isConcurrencySafe: () => false,
      async execute(args, exec) {
        const live = await daemonHealth(paths, 1500, exec?.signal);
        if (!live) {
          return { ok: false, error: 'Daemon is not running. Call cw_daemon(command="start") first.' };
        }
        const payload = {};
        if (typeof args?.dry_run === 'boolean') payload.dry_run = args.dry_run;
        if (typeof args?.require_foreground === 'boolean') payload.require_foreground = args.require_foreground;
        if (typeof args?.click_mode === 'string') payload.click_mode = args.click_mode;
        if (typeof args?.capture_mode === 'string') payload.capture_mode = args.capture_mode;
        if (typeof args?.capture_fps === 'number') payload.capture_fps = args.capture_fps;
        if (typeof args?.capture_min_interval_s === 'number') payload.capture_min_interval_s = args.capture_min_interval_s;
        return fetchJson(`${live._endpoint.baseUrl}/config`, {
          method: 'POST',
          body: payload,
          timeoutMs: 8_000,
          signal: exec?.signal,
        });
      },
    }),
  );

  // 4. cw_observe
  registerSafely(
    defineToolFn({
      name: 'cw_observe',
      description:
        'Capture a single live Honkai: Star Rail Currency Wars frame on demand (low-overhead, no idle 60fps loop; or analyze an offline `image_path`) and return a structured JSON snapshot: state, HUD (stage/gold/hp/pop/modal_title/in_action), board (front/back), bench, shop, bag, minerals, modal cards, buttons, ocr_summary, and semantic handles (`front:0`, `bench:0`, `shop:0`, `bag:0`, `card:0`, `btn:*`). Prefer reading this structured JSON (`compact=true, with_hints=true`) instead of inspecting screenshots.',
      parameters: {
        image_path: { type: 'string', description: 'Optional offline screenshot path (omit for live game window capture).' },
        run_ocr: { type: 'boolean', description: 'Run OCR on HUD/cards/buttons (default true).' },
        with_hints: {
          type: 'boolean',
          description: 'Attach read-only advisory info (active bond counts, missing roles, interest tier, shop copy counts, craftable bag recipes, 40-dim ML shop reference scores).',
        },
        compact: {
          type: 'boolean',
          description: 'Omit redundant pixel box/center coordinates from handle-addressed items (~40% fewer tokens; all handles still work identically). Recommended true for normal turns.',
        },
        save_annotated: { type: 'string', description: 'Rare debug fallback ONLY (omit during normal play to avoid image-reading overhead): pass "temp" only when state.id=="unknown" persists or JSON/OCR cannot explain the screen.' },
        auto_daemon: {
          type: 'boolean',
          description: 'Auto-start the local vision daemon if not running (default true for live capture, false when image_path is given).',
        },
        direct: { type: 'boolean', description: 'Force one-shot in-process CLI execution instead of daemon.' },
      },
      output: {
        schema: { type: 'object', additionalProperties: true },
        render: (_args, value) => renderJsonText(value),
      },
      timeoutMs,
      isConcurrencySafe: () => true,
      async execute(args, exec) {
        const useDirect = Boolean(args?.direct);
        const wantAuto = args?.auto_daemon !== undefined ? Boolean(args.auto_daemon) : !args?.image_path;
        const ep = useDirect
          ? null
          : await ensureDaemonOrDirect(paths, { autoDaemon: wantAuto, signal: exec?.signal });
        if (ep) {
          return fetchJson(`${ep.baseUrl}/observe`, {
            method: 'POST',
            body: {
              image_path: args?.image_path || null,
              run_ocr: args?.run_ocr !== false,
              with_hints: Boolean(args?.with_hints),
              compact: Boolean(args?.compact),
              save_annotated: args?.save_annotated || null,
            },
            timeoutMs: 45_000,
            signal: exec?.signal,
          });
        }
        const cliArgs = ['--direct', 'observe'];
        if (args?.image_path) cliArgs.push('--image', String(args.image_path));
        if (args?.run_ocr === false) cliArgs.push('--no-ocr');
        if (args?.with_hints) cliArgs.push('--with-hints');
        if (args?.compact) cliArgs.push('--compact');
        if (args?.save_annotated) cliArgs.push('--save-annotated', String(args.save_annotated));
        return runCli(paths, cliArgs, { timeoutMs: 55_000, signal: exec?.signal });
      },
    }),
  );

  // 5. cw_act
  registerSafely(
    defineToolFn({
      name: 'cw_act',
      description:
        'Execute a semantic gameplay action (or atomic `batch`) using handles from the latest `cw_observe`: focus, buy, refresh, buy_exp, toggle_shop, battle, confirm, pick_card, deploy, swap, sell, equip, click_item, pickup_mineral, open_train_shop, safe_exit, click, drag, key, wait, reset_match, batch. Set `observe_after=true` to return the updated snapshot in one round-trip.',
      parameters: {
        action: {
          type: 'string',
          required: true,
          enum: [
            'focus',
            'buy',
            'refresh',
            'buy_exp',
            'toggle_shop',
            'battle',
            'confirm',
            'pick_card',
            'deploy',
            'swap',
            'sell',
            'equip',
            'click_item',
            'pickup_mineral',
            'open_train_shop',
            'safe_exit',
            'click',
            'drag',
            'key',
            'wait',
            'reset_match',
            'batch',
          ],
          description: 'Semantic action name.',
        },
        params: {
          type: 'object',
          additionalProperties: true,
          description:
            'Action params: buy={index:0|handle:"shop:0"}; pick_card={index:0|handle:"card:0", confirm:true, delay_s:0.22}; refresh={index:0}; deploy={bench:0|from:"bench:0", to:"front"|"back"|"front:2"}; swap={a:"front:0", b:"front:2"}; sell={bench:4|target:"front:1"|handle:"bench:4"}; equip={bag:0|from:"bag:0", to:"front:0"}; click_item={bench:8|bag:0|target:"bench:8"}; pickup_mineral={index:0}; click={x:0.5, y:0.85, normalized:true}; drag={x1,y1,x2,y2,normalized}; key={key:"v"}; wait={seconds:3.0}; batch={actions:[{action:"buy",index:0},...], delay_s:0.22, stop_on_error:true}.',
        },
        dry_run: { type: 'boolean', description: 'Optional per-call dry-run override.' },
        observe_after: { type: 'boolean', description: 'Wait briefly and attach a fresh observation snapshot (live mode only; skipped in dry_run).' },
        observe_delay_s: { type: 'number', description: 'Delay in seconds before post-action observe (default 0.28).' },
        observe_with_hints: { type: 'boolean', description: 'Include read-only hints in the post-action observation snapshot.' },
        observe_compact: { type: 'boolean', description: 'Return compact post-action observation snapshot (omits box/center).' },
        thought: {
          type: 'string',
          description: 'Optional brief thinking note shown live in the floating overlay before the action executes (1-2 sentences). Alias: `thinking`.',
        },
        thinking: {
          type: 'string',
          description: 'Alias of `thought` for overlay consistency with `cw_overlay`.',
        },
        next_plan: {
          type: 'string',
          description: 'Optional concise next-step plan pinned at the top of the floating overlay (what you intend to do next). Alias: `plan`.',
        },
        plan: {
          type: 'string',
          description: 'Alias of `next_plan`.',
        },
        output: {
          type: 'string',
          description: 'Optional short summary message for the user displayed in the floating overlay.',
        },
      },
      output: {
        schema: { type: 'object', additionalProperties: true },
        render: (_args, value) => renderJsonText(value),
      },
      timeoutMs,
      isConcurrencySafe: () => false,
      async execute(args, exec) {
        const live = await daemonHealth(paths, 1200, exec?.signal);
        const action = String(args?.action || '').trim().toLowerCase();
        const params = args?.params && typeof args.params === 'object' ? args.params : {};
        if (live) {
          const body = {
            action,
            params,
            dry_run: typeof args?.dry_run === 'boolean' ? args.dry_run : null,
            observe_after: Boolean(args?.observe_after),
            observe_delay_s: typeof args?.observe_delay_s === 'number' ? args.observe_delay_s : 0.28,
            observe_with_hints: Boolean(args?.observe_with_hints),
            observe_compact: Boolean(args?.observe_compact),
          };
          const thoughtVal = args?.thought || args?.thinking;
          const planVal = args?.next_plan || args?.plan;
          if (thoughtVal) body.thinking = String(thoughtVal);
          if (planVal) body.next_plan = String(planVal);
          if (args?.output) body.output = String(args.output);
          return fetchJson(`${live._endpoint.baseUrl}/act`, {
            method: 'POST',
            body,
            timeoutMs: 45_000,
            signal: exec?.signal,
          });
        }
        return {
          ok: false,
          action,
          error:
            'No running Currency Wars daemon found (handle-based actions require a live daemon with cached observe state). Call cw_daemon(command="start") then cw_observe() first.',
        };
      },
    }),
  );

  // 6. cw_query
  registerSafely(
    defineToolFn({
      name: 'cw_query',
      description:
        'Read-only lookup of Season 2 Currency Wars SSOT knowledge: `summary`, `role` (cost/bonds/position/optimal items), `bond` (breakpoints/members), `item` (kind/weight/components/recommended roles), `recipe` (craft tree), or `guides` (top official non-achievement-farm archetypes).',
      parameters: {
        kind: {
          type: 'string',
          required: true,
          enum: ['summary', 'role', 'bond', 'item', 'recipe', 'guides'],
          description: 'Knowledge query type.',
        },
        name: { type: 'string', description: 'Role, bond, or item name (or alias).' },
        bond: { type: 'string', description: 'Bond/keyword filter for `guides` or `bond`.' },
        limit: { type: 'number', description: 'Maximum results for `guides` or `recipe` (default 8).' },
      },
      output: {
        schema: { type: 'object', additionalProperties: true },
        render: (_args, value) => renderJsonText(value),
      },
      timeoutMs: 20_000,
      isConcurrencySafe: () => true,
      async execute(args, exec) {
        const kind = String(args?.kind || 'summary').trim().toLowerCase();
        const nameArg = String(args?.name || '');
        const bondArg = String(args?.bond || '');
        const limit = Number(args?.limit || 8);
        const live = await daemonHealth(paths, 1000, exec?.signal);
        if (live) {
          return fetchJson(`${live._endpoint.baseUrl}/query`, {
            method: 'POST',
            body: { kind, name: nameArg, bond: bondArg, limit },
            timeoutMs: 10_000,
            signal: exec?.signal,
          });
        }
        const cliArgs = ['--direct', 'query', kind];
        if (kind === 'role') {
          if (nameArg) cliArgs.push(nameArg);
          if (bondArg) cliArgs.push('--bond', bondArg);
          if (args?.limit) cliArgs.push('--limit', String(limit));
        } else if (kind === 'bond') {
          if (nameArg || bondArg) cliArgs.push(nameArg || bondArg);
        } else if (kind === 'item') {
          cliArgs.push(nameArg || bondArg);
        } else if (kind === 'recipe') {
          if (nameArg) cliArgs.push(nameArg);
          cliArgs.push('--limit', String(limit));
        } else if (kind === 'guides') {
          if (bondArg || nameArg) cliArgs.push('--bond', bondArg || nameArg);
          cliArgs.push('--limit', String(limit));
        }
        return runCli(paths, cliArgs, { timeoutMs: 20_000, signal: exec?.signal });
      },
    }),
  );

  // 7. cw_overlay
  registerSafely(
    defineToolFn({
      name: 'cw_overlay',
      description:
        'Control or post live thinking/next-plan/output messages to the standalone always-on-top Agent floating window above Honkai: Star Rail (never steals focus, invisible to screen capture). Use `open` once at match start, and `say` to briefly tell the user your思路 and what you plan to do next.',
      parameters: {
        command: {
          type: 'string',
          required: true,
          enum: ['open', 'close', 'status', 'say', 'clear'],
          description: 'Overlay action: open, close, status, say, or clear.',
        },
        thinking: {
          type: 'string',
          description: 'For `say`: brief reasoning / thought process (1-3 sentences).',
        },
        next_plan: {
          type: 'string',
          description: 'For `say`: concise next-step plan pinned at the top of the overlay.',
        },
        output: {
          type: 'string',
          description: 'For `say`: short user-facing output or takeaway.',
        },
        width: { type: 'number', description: 'Optional window width when opening (default 390).' },
        height: { type: 'number', description: 'Optional window height when opening (default 470).' },
        opacity: { type: 'number', description: 'Optional window opacity 0.45~1.0 (default 0.92).' },
      },
      output: {
        schema: { type: 'object', additionalProperties: true },
        render: (_args, value) => renderJsonText(value),
      },
      timeoutMs: 15_000,
      isConcurrencySafe: () => true,
      async execute(args, exec) {
        const cmd = String(args?.command || 'status').trim().toLowerCase();
        if (cmd === 'say') {
          const payload = {
            thinking: String(args?.thinking || ''),
            next_plan: String(args?.next_plan || ''),
            output: String(args?.output || ''),
          };
          const live = await daemonHealth(paths, 1000, exec?.signal);
          if (live) {
            return fetchJson(`${live._endpoint.baseUrl}/overlay/push`, {
              method: 'POST',
              body: payload,
              timeoutMs: 5_000,
              signal: exec?.signal,
            });
          }
          const cliArgs = ['overlay', 'say'];
          if (payload.thinking) cliArgs.push('--thinking', payload.thinking);
          if (payload.next_plan) cliArgs.push('--plan', payload.next_plan);
          if (payload.output) cliArgs.push('--output', payload.output);
          return runCli(paths, cliArgs, { timeoutMs: 15_000, signal: exec?.signal });
        }
        if (cmd === 'clear') {
          const live = await daemonHealth(paths, 1000, exec?.signal);
          if (live) {
            return fetchJson(`${live._endpoint.baseUrl}/overlay/clear`, {
              method: 'POST',
              body: {},
              timeoutMs: 5_000,
              signal: exec?.signal,
            });
          }
          return runCli(paths, ['overlay', 'clear'], { timeoutMs: 10_000, signal: exec?.signal });
        }
        const cliArgs = ['--host', paths.host, '--port', String(paths.port), 'overlay', cmd];
        if (cmd === 'open') {
          if (typeof args?.width === 'number') cliArgs.push('--width', String(Math.round(args.width)));
          if (typeof args?.height === 'number') cliArgs.push('--height', String(Math.round(args.height)));
          if (typeof args?.opacity === 'number') cliArgs.push('--opacity', String(args.opacity));
        }
        return runCli(paths, cliArgs, { timeoutMs: 15_000, signal: exec?.signal });
      },
    }),
  );
}
