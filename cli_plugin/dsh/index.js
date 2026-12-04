/** dsh-currency-wars - native DeepSeek Harness (DSH) Cordis plugin.
 *  Exposes the Currency Wars vision/input backend as exactly EIGHT first-class DSH agent tools:
 *  cw_status, cw_daemon, cw_observe, cw_act, cw_config, cw_query, cw_overlay, cw_coach.
 *  The plugin owns screen capture, YOLO/ArcFace/DeepMetric/OCR, structured handle mapping and safe
 *  Win32 execution; the DSH agent focuses purely on gameplay strategy and decision-making. */
import { execFile } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
const execFileAsync = promisify(execFile);
const __dirname = dirname(fileURLToPath(import.meta.url));
/** 仓库根目录（cli_plugin/dsh -> cli_plugin -> <repo>）。彻底消除硬编码盘符路径回退。 */
const PROJECT_ROOT = resolve(__dirname, '..', '..');
export const name = 'currency-wars';
export const inject = ['tools', 'systemPrompt'];
const CLI_ENTRY = ['core', 'agent_bridge', 'cli.py'];
const hasCliEntry = (dir) => Boolean(dir) && existsSync(join(dir, ...CLI_ENTRY));
function readBundledRuntimePaths() {
  try {
    const p = join(__dirname, 'runtime_paths.json');
    if (!existsSync(p)) return {};
    const parsed = JSON.parse(readFileSync(p, 'utf8'));
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch { return {}; }
}
const BUNDLED_RUNTIME_PATHS = readBundledRuntimePaths();
function detectDefaultWorkingDir() {
  const envDir = process.env.CW_APP_DIR || process.env.CW_WORKING_DIR;
  if (envDir) return envDir;
  if (hasCliEntry(BUNDLED_RUNTIME_PATHS.appDir)) return BUNDLED_RUNTIME_PATHS.appDir;
  // 无硬编码盘符：按插件自身相对位置推断仓库内的 autochess 目录
  for (const rel of ['../../autochess', '..', '../../working']) if (hasCliEntry(resolve(__dirname, rel))) return resolve(__dirname, rel);
  return resolve(PROJECT_ROOT, 'autochess');
}
function detectDefaultPythonBin(workingDir) {
  const envPy = process.env.CW_PYTHON || process.env.CW_PYTHON_BIN;
  if (envPy) return envPy;
  const candidates = [BUNDLED_RUNTIME_PATHS.pythonBin, resolve(workingDir, '..', 'YOLO', '.venv', 'Scripts', 'python.exe'), resolve(PROJECT_ROOT, 'YOLO', '.venv', 'Scripts', 'python.exe')];
  for (const bin of candidates) if (bin && existsSync(bin)) return bin;
  return 'python';
}
const DEFAULT_WORKING_DIR = detectDefaultWorkingDir();
const DEFAULT_PYTHON_BIN = detectDefaultPythonBin(DEFAULT_WORKING_DIR);
// 统一后端：桌面端 CurrencyWarDesktop 唯一托管 FastAPI :18765 + /api/v1/agent 前缀；
// 旧独立守护进程（18766，无前缀）仅保留为 legacy 兼容通道。
const UNIFIED_HOST = '127.0.0.1', UNIFIED_PORT = 18765, UNIFIED_PREFIX = '/api/v1/agent';
const UNIFIED_HEALTH_PATH = '/api/v1/system/health', UNIFIED_STATE_FILE = 'cw_api_server.json';
const LEGACY_STATE_FILE = 'cw_bridge_daemon.json';
const LEGACY_HOST = process.env.CW_DAEMON_HOST || '127.0.0.1', LEGACY_PORT = 18766;
/** Cordis 工具定义包装：在无 @deepseek-ai/dsh-tools 的环境（单测/CLI）退化为恒等函数。 */
let defineToolFn = (spec) => spec;
try {
  const mod = await import('@deepseek-ai/dsh-tools');
  if (typeof mod?.defineTool === 'function') defineToolFn = mod.defineTool;
} catch {}
/** 统一后端离线时的标准引导：绝不偷偷拉起独立 18766 守护进程 / PyQt6 悬浮窗。 */
export const DESKTOP_BACKEND_HINT =
  '桌面端统一后端 (127.0.0.1:18765 /api/v1/agent) 未运行：请先打开货币战争桌面端 CurrencyWarDesktop，' +
  '它会自动托管唯一后端与游戏右上角 Tauri 悬浮窗（F9 显隐、全鼠标穿透、失焦不隐）。';
export function desktopBackendOffline(reason = 'desktop_backend_not_running') {
  return { ok: false, reason, mode: 'absent', unified_backend: true, unified_backend_port: UNIFIED_PORT, api_prefix: UNIFIED_PREFIX, hint: 'open_currency_war_desktop', error: DESKTOP_BACKEND_HINT };
}
export function resolvePaths(config = {}) {
  const workingDir = String(config.appDir || config.workingDir || DEFAULT_WORKING_DIR);
  const pyCandidate = String(config.pythonBin || detectDefaultPythonBin(workingDir) || DEFAULT_PYTHON_BIN);
  const pythonBin = existsSync(pyCandidate) ? pyCandidate : 'python';
  // legacy 通道只在「显式指定旧端口」时启用：CW_BRIDGE_PORT / CW_DAEMON_PORT / config.port !== 18765。
  const envPort = process.env.CW_BRIDGE_PORT || process.env.CW_DAEMON_PORT, cfgPort = Number(config.port || 0);
  const legacyMode = Boolean(config.legacy === true || (envPort && Number(envPort) !== UNIFIED_PORT) || (cfgPort && cfgPort !== UNIFIED_PORT));
  const host = String(config.host || process.env.CW_BRIDGE_HOST || process.env.CW_DAEMON_HOST || (legacyMode ? LEGACY_HOST : UNIFIED_HOST));
  const port = legacyMode ? Number(cfgPort || envPort || LEGACY_PORT) : Number(cfgPort || envPort || UNIFIED_PORT);
  return { workingDir, pythonBin, host, port, explicitEndpoint: Boolean(config.host || config.port || envPort), legacyMode };
}
function readStateFile(workingDir, fileName) {
  const statePath = join(workingDir, 'logs', fileName);
  try { const parsed = JSON.parse(readFileSync(statePath, 'utf8')); return parsed && typeof parsed === 'object' ? parsed : null; } catch { return null; }
}
/** 解析目标后端：默认统一后端；仅显式旧端口才走无前缀 legacy 通道。 */
export function getEndpoint(paths) {
  const unifiedMode = !paths.legacyMode;
  const state = paths.explicitEndpoint ? null : readStateFile(paths.workingDir, unifiedMode ? UNIFIED_STATE_FILE : LEGACY_STATE_FILE);
  const host = String(state?.host || paths.host);
  const port = Number(state?.port || paths.port);
  const isUnified = unifiedMode || port === UNIFIED_PORT;
  const baseUrl = `http://${host}:${port}`;
  const prefix = isUnified ? UNIFIED_PREFIX : '';
  return { mode: isUnified ? 'unified_api' : 'legacy_daemon', unified: isUnified, host, port, prefix, token: typeof state?.token === 'string' ? state.token : '', baseUrl, agentBaseUrl: `${baseUrl}${prefix}`, healthUrl: isUnified ? `${baseUrl}${UNIFIED_HEALTH_PATH}` : `${baseUrl}/health` };
}
/** 拼接 agent 端点：统一后端自动带 /api/v1/agent 前缀，legacy 无前缀。 */
export function agentUrl(endpoint, path) {
  return `${endpoint?.agentBaseUrl || `${endpoint.baseUrl}${endpoint.prefix || ''}`}${String(path).startsWith('/') ? path : `/${path}`}`;
}
const LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '::1', '[::1]']);
// 守护进程状态文件（含 Bearer 令牌）必须按**运行期真实工作目录**读取，而不是加载时推断的 DEFAULT_WORKING_DIR，
// 否则 config.appDir / CW_APP_DIR 指向另一份 autochess 时会拿到旧目录令牌，结果恒为 401。
let activeWorkingDir = DEFAULT_WORKING_DIR;
function setActiveWorkingDir(workingDir) {
  const next = String(workingDir || '').trim();
  if (next) activeWorkingDir = next;
  return activeWorkingDir;
}
export function getActiveWorkingDir() { return activeWorkingDir; }
/** 解析 Bearer 令牌：按 URL 端口匹配状态文件，其次回落环境变量；只对本机回环地址附带。 */
export function resolveDaemonToken(url, workingDir = activeWorkingDir) {
  let parsedUrl;
  try { parsedUrl = new URL(url); } catch { return ''; }
  if (!LOOPBACK_HOSTS.has(parsedUrl.hostname)) return '';
  const port = Number(parsedUrl.port || (parsedUrl.protocol === 'https:' ? 443 : 80));
  for (const fileName of [UNIFIED_STATE_FILE, LEGACY_STATE_FILE]) {
    const state = readStateFile(workingDir || DEFAULT_WORKING_DIR, fileName);
    if (!state) continue;
    const statePort = Number(state.port || 0);
    if (statePort && statePort !== port) continue;
    const token = typeof state.token === 'string' ? state.token.trim() : '';
    if (token) return token;
  }
  return String(process.env.CW_API_TOKEN || process.env.CW_DAEMON_TOKEN || '').trim();
}
async function fetchJson(url, { method = 'GET', body, timeoutMs = 30_000, signal } = {}) {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(new Error(`Request timeout (${timeoutMs}ms)`)), timeoutMs);
  const onAbort = () => ac.abort(signal?.reason);
  if (signal?.aborted) ac.abort(signal.reason); else if (signal) signal.addEventListener('abort', onAbort, { once: true });
  const headers = body !== undefined ? { 'content-type': 'application/json; charset=utf-8' } : {};
  const authToken = resolveDaemonToken(url);
  if (authToken) { headers.authorization = `Bearer ${authToken}`; headers['x-cw-token'] = authToken; }
  try {
    const res = await fetch(url, { method, headers, body: body !== undefined ? JSON.stringify(body) : undefined, signal: ac.signal });
    const text = await res.text();
    const parsed = text ? JSON.parse(text) : {};
    if (!res.ok) throw new Error(parsed?.error || `HTTP ${res.status}: ${text.slice(0, 300)}`);
    return parsed;
  } finally { clearTimeout(timer); if (signal) signal.removeEventListener('abort', onAbort); }
}
/** 旧独立守护进程健康探测（legacy 兼容用）。 */
export async function legacyHealth(paths, timeoutMs = 1200, signal, { lite = false } = {}) {
  const state = readStateFile(paths.workingDir, LEGACY_STATE_FILE) || {};
  const host = String(paths.host || LEGACY_HOST);
  const port = Number(state.port || (paths.legacyMode ? paths.port : LEGACY_PORT));
  const baseUrl = `http://${host}:${port}`;
  try {
    const res = await fetchJson(`${baseUrl}${lite ? '/health?lite=1' : '/health'}`, { method: 'GET', timeoutMs, signal });
    if (!res || !res.ok) return null;
    return { ...res, _endpoint: { mode: 'legacy_daemon', unified: false, host, port, prefix: '', baseUrl, agentBaseUrl: baseUrl, healthUrl: `${baseUrl}/health` } };
  } catch { return null; }
}
/** 探测活跃后端：统一后端（18765，免鉴权 health 先确认身份）优先，legacy（18766）仅兜底。 */
async function daemonHealth(paths, timeoutMs = 1200, signal, { lite = false } = {}) {
  const ep = getEndpoint(paths), suffix = lite ? '?lite=1' : '';
  if (!ep.unified) {
    try {
      const res = await fetchJson(`${ep.agentBaseUrl}/health${suffix}`, { method: 'GET', timeoutMs, signal });
      return res && res.ok ? { ...res, mode: 'legacy_daemon', unified_backend: false, _endpoint: ep } : null;
    } catch { return null; }
  }
  try {
    // 1) 免鉴权探活：确认监听者确实是桌面端统一后端（而不是别的服务）
    await fetchJson(ep.healthUrl, { method: 'GET', timeoutMs, signal });
    // 2) 取带 overlay / capabilities 明细的 agent health（自动附 token）
    const detail = await fetchJson(`${agentUrl(ep, '/health')}${suffix}`, { method: 'GET', timeoutMs, signal });
    if (detail && detail.ok) return { ...detail, mode: 'unified_api', unified_backend: true, _endpoint: ep };
  } catch { /* 统一后端缺席：给 legacy 守护进程一次兜底机会 */ }
  return legacyHealth(paths, timeoutMs, signal, { lite });
}
async function runCli(paths, cliArgs, { timeoutMs = 45_000, signal } = {}) {
  const env = { ...process.env, PYTHONUTF8: '1', PYTHONPATH: process.env.PYTHONPATH ? `${paths.workingDir};${process.env.PYTHONPATH}` : paths.workingDir };
  let stdout = '', stderr = '', execErr = null;
  try {
    const res = await execFileAsync(paths.pythonBin, ['-m', 'core.agent_bridge.cli', ...cliArgs], { cwd: paths.workingDir, env, timeout: timeoutMs, maxBuffer: 8 * 1024 * 1024, windowsHide: true, signal });
    stdout = String(res.stdout || ''); stderr = String(res.stderr || '');
  } catch (err) { execErr = err; stdout = String(err?.stdout || ''); stderr = String(err?.stderr || ''); }
  const trimmed = stdout.trim();
  if (trimmed) {
    try { return JSON.parse(trimmed); } catch (err) {
      return { ok: false, error: `Failed to parse CLI JSON: ${err instanceof Error ? err.message : String(err)}`, raw: trimmed.slice(0, 500) };
    }
  }
  const errMsg = stderr.trim() || (execErr instanceof Error ? execErr.message : String(execErr || 'Empty CLI stdout'));
  return { ok: false, error: errMsg.slice(0, 800) };
}
/** 解析可用 HTTP 后端；离线返回 null（绝不在此偷偷拉起独立 18766 守护进程）。 */
async function ensureDaemonOrDirect(paths, { signal } = {}) {
  return (await daemonHealth(paths, 1000, signal))?._endpoint || null;
}
/** 渲染工具输出文本：默认紧凑 JSON；仅 pretty 或短载荷（< 600 字符）才缩进。 */
export function renderJsonText(value, options = {}) {
  const serialized = JSON.stringify(value ?? null);
  return [{ type: 'text', text: options.pretty === true || serialized.length < 600 ? JSON.stringify(value ?? null, null, 2) : serialized }];
}
const WAIT_UNTIL_DEFAULT_TIMEOUT_S = 45, WAIT_UNTIL_MIN_TIMEOUT_S = 0.5, WAIT_UNTIL_MAX_TIMEOUT_S = 600, WAIT_UNTIL_DEFAULT_INTERVAL_S = 2.5;
/** cw_act 外层包装（HTTP fetch / CLI 子进程）默认 140s；硬上限 630s（契约 600s 再留 30s 余量）。 */
export const ACT_SHELL_TIMEOUT_BASE_MS = 140_000, ACT_SHELL_TIMEOUT_MAX_MS = 630_000;
/** timeout_s 归一为有限秒数（修复 Number('abc') -> NaN 立刻超时）；非法值 45s，合法值 clamp [0.5, 600]。 */
export function resolveWaitTimeoutSeconds(params = {}) {
  const num = Number(params?.timeout_s ?? params?.timeout);
  return Number.isFinite(num) ? Math.min(Math.max(num, WAIT_UNTIL_MIN_TIMEOUT_S), WAIT_UNTIL_MAX_TIMEOUT_S) : WAIT_UNTIL_DEFAULT_TIMEOUT_S;
}
const clampActShellMs = (ms) => Math.min(ACT_SHELL_TIMEOUT_MAX_MS, Math.max(ACT_SHELL_TIMEOUT_BASE_MS, Math.round(ms)));
/** 长等待按 max(140s, (timeout_s + 20s) * 1000) 动态放宽，并夹在 630s 硬上限内。 */
export function resolveActShellTimeoutMs(action, params = {}) {
  const act = String(action || '').trim().toLowerCase();
  if (act === 'wait_until') return clampActShellMs((resolveWaitTimeoutSeconds(params) + 20) * 1000);
  if (act === 'wait') {
    const secs = Number(params?.seconds ?? params?.sec);
    if (Number.isFinite(secs)) return clampActShellMs((Math.min(Math.max(secs, 0), 60) + 20) * 1000);
  }
  return ACT_SHELL_TIMEOUT_BASE_MS;
}
/** 归一化 wait_until 数值参数，避免 NaN/负数透传给守护进程触发 500。 */
function sanitizeWaitUntilParams(params = {}) {
  const out = { ...params };
  out.timeout_s = resolveWaitTimeoutSeconds(params);
  const interval = Number(params?.poll_interval_s ?? params?.interval);
  out.poll_interval_s = Number.isFinite(interval) ? Math.min(Math.max(interval, 0.1), 10) : WAIT_UNTIL_DEFAULT_INTERVAL_S;
  delete out.timeout; delete out.interval;
  return out;
}
function extractAssistantTextAndThinking(content) {
  if (typeof content === 'string') return { text: content.trim(), thinking: '' };
  if (!Array.isArray(content)) return { text: '', thinking: '' };
  const textParts = [], thinkParts = [];
  for (const part of content) {
    if (!part || typeof part !== 'object') continue;
    const raw = part.thinking ?? part.text;
    if (part.type === 'text' && typeof part.text === 'string' && part.text.trim()) textParts.push(part.text.trim());
    else if ((part.type === 'thinking' || part.type === 'reasoning') && typeof raw === 'string' && raw.trim()) thinkParts.push(raw.trim());
  }
  return { text: textParts.join('\n').trim(), thinking: thinkParts.join('\n').trim() };
}
function compactOverlayText(raw, maxLen = 600) {
  if (!raw) return '';
  // 去掉冗长的代码块，保留人类可读的思路与回复结论
  const cleaned = String(raw).replace(/```[\s\S]*?```/g, '[代码片段]').replace(/\n{3,}/g, '\n\n').trim();
  return cleaned.length <= maxLen ? cleaned : `${cleaned.slice(0, maxLen - 1).trimEnd()}…`;
}
// ---- 参数构造器（与原始 schema 对象语义完全一致） ----
const S = (description, extra = {}) => ({ type: 'string', description, ...extra });
const B = (description) => ({ type: 'boolean', description });
const N = (description) => ({ type: 'number', description });
const A = (description) => ({ type: 'array', description, items: { type: 'string' } });
const O = (description) => ({ type: 'object', description, additionalProperties: true });
const OUTPUT = { schema: { type: 'object', additionalProperties: true }, render: (_args, value) => renderJsonText(value) };
const clampMaxChars = (value, fallback = 1500) => { const n = Number(value); return Number.isFinite(n) ? Math.min(Math.max(Math.round(n), 200), 2400) : fallback; };
const CLI_QUERY_ALIASES = { special_rules: 'special-rules', blackbox_stats: 'blackbox-stats' };
const LIMIT_KINDS = new Set(['recipe', 'guides', 'strategy', 'environment', 'halo', 'boss', 'affix', 'partner', 'special_rules']);
const CONFIG_FIELDS = [['dry_run', 'boolean'], ['require_foreground', 'boolean'], ['click_mode', 'string'], ['capture_mode', 'string'], ['capture_fps', 'number'], ['capture_min_interval_s', 'number']];
const COACH_ARG_MAP = {
  poll: [['match_id', '--match-id'], ['since_seq', '--since-seq'], ['since_offset', '--since-offset'], ['limit', '--limit'], ['log_path', '--log-path']],
  capture_milestone: [['tag', '--tag'], ['reason', '--reason'], ['match_id', '--match-id'], ['stage', '--stage'], ['image_path', '--image']],
  lessons: [['query', '--query'], ['limit', '--limit']],
  record_lesson: [['lesson', '--lesson'], ['primary_carry', '--carry'], ['main_bond', '--bond'], ['outcome', '--outcome'], ['rank_grade', '--grade'], ['match_id', '--match-id']],
  prune_lessons: [['match_id', '--match-id']],
};
const OVERLAY_POST = { say: ['/overlay/push', 5_000], clear: ['/overlay/clear', 5_000], open: ['/overlay/open', 8_000], close: ['/overlay/close', 5_000] };
// ---- 每个工具的执行体（HTTP 后端优先，离线回退 CLI 子进程） ----
const RUN = {
  cw_status: async ({ paths }, args, signal) => {
    const wantLite = Boolean(args?.lite);
    const live = await daemonHealth(paths, 1500, signal, { lite: wantLite });
    if (!live) return runCli(paths, ['--direct', 'status', ...(wantLite ? ['--lite'] : [])], { timeoutMs: 15_000, signal });
    const { _endpoint, ...rest } = live;
    return { ...rest, unified_backend: Boolean(live.unified_backend), backend_mode: live.mode || (live.unified_backend ? 'unified_api' : 'legacy_daemon'), api_prefix: _endpoint?.prefix || '' };
  },
  cw_daemon: async ({ paths }, args, signal) => {
    const cmd = String(args?.command || 'status').trim().toLowerCase();
    const live = await daemonHealth(paths, 1500, signal), unified = Boolean(live?.unified_backend);
    const host = live?._endpoint?.host || UNIFIED_HOST, port = live?._endpoint?.port || UNIFIED_PORT;
    if (cmd === 'status' && !live) return { ok: true, running: false, mode: 'absent', unified_backend: false, unified_backend_port: UNIFIED_PORT, api_prefix: UNIFIED_PREFIX, message: DESKTOP_BACKEND_HINT };
    if (cmd === 'status') { const { _endpoint, ...rest } = live; return { ok: true, running: true, mode: live.mode, unified_backend: unified, host: _endpoint?.host, port: _endpoint?.port, api_prefix: _endpoint?.prefix || '', admin: Boolean(rest.admin), overlay: rest.overlay, status: rest }; }
    // 统一后端由桌面端托管：拒绝杀进程，避免把桌面端/引擎/悬浮窗一起打死
    if (cmd === 'stop' && unified) return { ok: true, stopped: false, mode: 'unified_api', unified_backend: true, port, message: '统一后端由货币战争桌面端（CurrencyWarDesktop）托管：关闭桌面端即自动清理整个进程树（后端 + 引擎 + Tauri 悬浮窗），不要在此强杀。' };
    if (cmd === 'stop' && !live) return { ok: true, stopped: false, mode: 'absent', message: DESKTOP_BACKEND_HINT };
    // legacy 通道：显式旧端口时才允许停独立守护进程
    if (cmd === 'stop') return runCli(paths, ['--host', paths.host, '--port', String(live._endpoint?.port || paths.port), 'daemon', 'stop'], { timeoutMs: 20_000, signal });
    // start / restart：只复用桌面端统一后端，绝不偷偷拉起独立 18766 进程
    if (unified) return { ok: true, already_running: true, unified_backend: true, host, port, api_prefix: UNIFIED_PREFIX, overlay: live?.overlay, message: cmd === 'restart' ? '统一后端由桌面端托管：如需重启请重启货币战争桌面端（CurrencyWarDesktop）。' : `已连接桌面端统一后端 (${host}:${port})，无需再起独立守护进程` };
    // 统一后端离线：交给 CLI 输出标准 desktop_backend_not_running 引导（CLI 同样不再拉起 18766）
    const hintArgs = ['--direct', 'daemon', cmd === 'restart' ? 'restart' : 'start'];
    if (args?.dry_run) hintArgs.push('--dry-run');
    const hinted = await runCli(paths, hintArgs, { timeoutMs: 20_000, signal });
    return { ...hinted, unified_backend_port: UNIFIED_PORT, api_prefix: UNIFIED_PREFIX, hint: hinted?.hint || 'open_currency_war_desktop' };
  },
  cw_config: async ({ paths }, args, signal) => {
    const live = await daemonHealth(paths, 1500, signal);
    if (!live) return { ok: false, error: 'Daemon is not running. Call cw_daemon(command="start") first.' };
    const payload = {};
    for (const [field, kind] of CONFIG_FIELDS) if (typeof args?.[field] === kind) payload[field] = args[field];
    return fetchJson(agentUrl(live._endpoint, '/config'), { method: 'POST', body: payload, timeoutMs: 8_000, signal });
  },
  cw_observe: async ({ paths }, args, signal) => {
    const wantCompact = args?.compact !== false, wantLite = Boolean(args?.lite);
    const wantFields = Array.isArray(args?.fields) ? args.fields.map(String).filter(Boolean) : null;
    const wantAuto = args?.auto_daemon !== undefined ? Boolean(args.auto_daemon) : !args?.image_path;
    const ep = args?.direct ? null : await ensureDaemonOrDirect(paths, { autoDaemon: wantAuto, signal });
    if (ep) {
      const body = { image_path: args?.image_path || null, run_ocr: args?.run_ocr !== false, with_hints: Boolean(args?.with_hints), compact: wantCompact, lite: wantLite, fields: wantFields, diagnostics: Boolean(args?.diagnostics), save_annotated: args?.save_annotated || null };
      return fetchJson(agentUrl(ep, '/observe'), { method: 'POST', body, timeoutMs: 45_000, signal });
    }
    const cliArgs = ['--direct', 'observe'];
    if (args?.image_path) cliArgs.push('--image', String(args.image_path));
    if (args?.run_ocr === false) cliArgs.push('--no-ocr');
    if (args?.with_hints) cliArgs.push('--with-hints');
    if (!wantCompact) cliArgs.push('--full');
    if (wantLite) cliArgs.push('--lite');
    if (wantFields && wantFields.length > 0) cliArgs.push('--fields', wantFields.join(','));
    if (args?.diagnostics) cliArgs.push('--diagnostics');
    if (args?.save_annotated) cliArgs.push('--save-annotated', String(args.save_annotated));
    return runCli(paths, cliArgs, { timeoutMs: 55_000, signal });
  },
  cw_act: async ({ paths }, args, signal) => {
    const action = String(args?.action || '').trim().toLowerCase();
    const rawParams = args?.params && typeof args.params === 'object' ? args.params : {};
    // wait_until 的数值参数必须先净化：NaN/负数会让守护进程本地轮询立刻超时或 500
    const params = action === 'wait_until' ? sanitizeWaitUntilParams(rawParams) : rawParams;
    const live = await daemonHealth(paths, 1200, signal);
    // 离线：句柄动作必须有实时后端（桌面端统一后端托管缓存句柄），绝不偷偷拉起独立进程
    if (!live) return { ...desktopBackendOffline('desktop_backend_not_running'), action };
    const body = {
      action, params,
      dry_run: typeof args?.dry_run === 'boolean' ? args.dry_run : null,
      observe_after: Boolean(args?.observe_after),
      observe_delay_s: typeof args?.observe_delay_s === 'number' ? args.observe_delay_s : 0.28,
      observe_with_hints: Boolean(args?.observe_with_hints), observe_compact: args?.observe_compact !== false,
      observe_fields: Array.isArray(args?.observe_fields) ? args.observe_fields.map(String).filter(Boolean) : null,
    };
    const thoughtVal = args?.thought || args?.thinking, planVal = args?.next_plan || args?.plan;
    if (thoughtVal) body.thinking = String(thoughtVal);
    if (planVal) body.next_plan = String(planVal);
    if (args?.output) body.output = String(args.output);
    // 动态外壳超时：wait_until 按 max(140s, (timeout_s + 20s) * 1000) 放宽，硬上限 630s。
    return fetchJson(agentUrl(live._endpoint, '/act'), { method: 'POST', body, timeoutMs: resolveActShellTimeoutMs(action, params), signal });
  },
  cw_query: async ({ paths }, args, signal) => {
    const kind = String(args?.kind || 'summary').trim().toLowerCase();
    const nameArg = String(args?.name || ''), bondArg = String(args?.bond || '');
    const term = nameArg || bondArg, limit = Number(args?.limit || 8);
    const hasMaxChars = typeof args?.max_chars === 'number' && Number.isFinite(args.max_chars);
    const maxChars = hasMaxChars ? Math.min(Math.max(Math.round(args.max_chars), 200), 2400) : null;
    const live = await daemonHealth(paths, 1000, signal);
    if (live) {
      const queryBody = { kind, name: nameArg, bond: bondArg, limit };
      if (maxChars !== null) queryBody.max_chars = maxChars;
      return fetchJson(agentUrl(live._endpoint, '/query'), { method: 'POST', body: queryBody, timeoutMs: 10_000, signal });
    }
    // CLI 子命令用连字符（special-rules / blackbox-stats），HTTP/运行时用下划线 kind
    const cliArgs = ['--direct', 'query', CLI_QUERY_ALIASES[kind] || kind];
    if (kind === 'role') {
      if (nameArg) cliArgs.push(nameArg);
      if (bondArg) cliArgs.push('--bond', bondArg);
      if (args?.limit) cliArgs.push('--limit', String(limit));
    } else if (kind === 'bond' || kind === 'kb' || kind === 'dossier') {
      if (term) cliArgs.push(term);
    } else if (kind === 'item') {
      cliArgs.push(term);
    } else if (LIMIT_KINDS.has(kind)) {
      if (kind === 'guides') { if (bondArg || nameArg) cliArgs.push('--bond', bondArg || nameArg); } else if (term) cliArgs.push(term);
      cliArgs.push('--limit', String(limit));
    } else if (kind === 'lessons') {
      if (term) cliArgs.push(term);
      cliArgs.push('--limit', String(limit), '--max-chars', String(maxChars === null ? 1500 : maxChars));
    }
    return runCli(paths, cliArgs, { timeoutMs: 20_000, signal });
  },
  cw_coach: async ({ paths }, args, signal) => {
    const cmd = String(args?.command || 'poll').trim().toLowerCase().replace(/-/g, '_');
    const record = args?.record && typeof args.record === 'object' ? args.record : null;
    const params = {};
    if (cmd === 'record_match' && record) {
      Object.assign(params, record);
      if (args?.match_id && !params.match_id) params.match_id = String(args.match_id);
    } else {
      for (const [k, v] of Object.entries(args || {})) if (k !== 'command' && v !== undefined && v !== null) params[k] = v;
    }
    const live = await daemonHealth(paths, 1000, signal);
    if (live) return fetchJson(agentUrl(live._endpoint, '/coach'), { method: 'POST', body: { command: cmd, params }, timeoutMs: 20_000, signal });
    const cliArgs = ['--direct', 'coach', cmd.replace(/_/g, '-')];
    if (cmd === 'guide' || cmd === 'record_match') {
      cliArgs.push('--json', JSON.stringify(params));
    } else {
      if (cmd === 'prune_lessons' && params.keep !== undefined && params.keep !== null) cliArgs.push('--keep', String(params.keep));
      for (const [field, flag] of COACH_ARG_MAP[cmd] || []) if (params[field]) cliArgs.push(flag, String(params[field]));
      if (cmd === 'lessons') cliArgs.push('--max-chars', String(clampMaxChars(params.max_chars)));
      if (cmd === 'record_lesson' && params.pinned) cliArgs.push('--pinned');
      if (cmd === 'prune_lessons' && params.clear_non_pinned) cliArgs.push('--clear-non-pinned');
    }
    return runCli(paths, cliArgs, { timeoutMs: 25_000, signal });
  },
  cw_overlay: async ({ paths }, args, signal) => {
    const cmd = String(args?.command || 'status').trim().toLowerCase();
    const live = await daemonHealth(paths, 1000, signal);
    const post = OVERLAY_POST[cmd];
    if (post && live) {
      const body = cmd === 'say' ? { thinking: String(args?.thinking || ''), next_plan: String(args?.next_plan || ''), output: String(args?.output || '') } : {};
      return fetchJson(agentUrl(live._endpoint, post[0]), { method: 'POST', body, timeoutMs: post[1], signal });
    }
    if (cmd === 'say') {
      const cliArgs = ['overlay', 'say'];
      if (args?.thinking) cliArgs.push('--thinking', String(args.thinking));
      if (args?.next_plan) cliArgs.push('--plan', String(args.next_plan));
      if (args?.output) cliArgs.push('--output', String(args.output));
      return runCli(paths, cliArgs, { timeoutMs: 15_000, signal });
    }
    if (cmd === 'status') {
      if (!live?.unified_backend) return runCli(paths, ['overlay', 'status'], { timeoutMs: 15_000, signal });
      const st = await fetchJson(agentUrl(live._endpoint, '/status'), { method: 'GET', timeoutMs: 4_000, signal }).catch(() => null);
      return { ok: true, mode: 'tauri_hud', running: true, unified_backend: true, port: live._endpoint?.port || UNIFIED_PORT, overlay: live.overlay || 'tauri_hud_top_right', message: '思考链由桌面端原生 Tauri 右上角悬浮窗显示（F9 显隐、全鼠标穿透、失焦不隐）。', status: st || undefined };
    }
    // legacy 兜底：显式旧端口时才带 PyQt 时代的老参数（统一后端忽略它）
    if (cmd === 'open') {
      const legacyArgs = ['overlay', 'open'];
      if (args?.follow_game === false) legacyArgs.push('--no-follow-game');
      if (typeof args?.width === 'number') legacyArgs.push('--width', String(Math.round(args.width)));
      if (typeof args?.height === 'number') legacyArgs.push('--height', String(Math.round(args.height)));
      if (typeof args?.opacity === 'number') legacyArgs.push('--opacity', String(args.opacity));
      return runCli(paths, legacyArgs, { timeoutMs: 15_000, signal });
    }
    if (cmd === 'clear' || cmd === 'close') return runCli(paths, ['overlay', cmd], { timeoutMs: 10_000, signal });
    return desktopBackendOffline('unsupported_overlay_command');
  },
};
// ---- 工具元数据：timeoutMs 保持原值（'cfg' = config.timeoutMs；'act' = Math.max(timeoutMs, 630s)） ----
const TOOL_META = {
  cw_status: { timeoutMs: 15_000, safe: true, note: true }, cw_daemon: { timeoutMs: 'cfg', safe: false, note: true },
  cw_config: { timeoutMs: 10_000, safe: false, note: false }, cw_observe: { timeoutMs: 'cfg', safe: true, note: true },
  cw_act: { timeoutMs: 'act', safe: false, note: true }, cw_query: { timeoutMs: 20_000, safe: true, note: true },
  cw_coach: { timeoutMs: 25_000, safe: true, note: true }, cw_overlay: { timeoutMs: 15_000, safe: true, note: false },
};
const toolTimeoutMs = (timeoutMs, meta) => (typeof meta.timeoutMs === 'number' ? meta.timeoutMs : meta.timeoutMs === 'act' ? Math.max(timeoutMs, ACT_SHELL_TIMEOUT_MAX_MS) : timeoutMs);
const DESC = {
  cw_status: "Inspect the Currency Wars runtime through the desktop UNIFIED backend (127.0.0.1:18765, prefix /api/v1/agent, auto-discovered via logs/cw_api_server.json): game window found/foreground, admin privilege, dry_run, fused latch and the Tauri HUD overlay state. Pass `lite=true` for the minimal window/admin payload. When the desktop app is closed every live-input tool returns reason=\"desktop_backend_not_running\" — ask the user to open CurrencyWarDesktop instead of starting another daemon.",
  cw_daemon: "Inspect or reuse the ONE controlled backend of Currency Wars: the CurrencyWarDesktop app hosts the unified FastAPI backend on 127.0.0.1:18765 (prefix /api/v1/agent, discovered via logs/cw_api_server.json) with YOLO + ArcFace + DeepMetric + PaddleOCR kept warm, and it also owns the native Tauri HUD pinned to the game top-right corner. `start` NEVER spawns a standalone daemon: when 18765 is online it returns {ok:true, already_running:true, unified_backend:true, port:18765}, otherwise it returns reason=\"desktop_backend_not_running\" telling the user to open the desktop app. `stop` refuses to kill the desktop-managed backend (closing the app tears down the whole process tree). `status` reports mode unified_api/legacy_daemon/absent.",
  cw_config: "Live-toggle runtime safety, input, and capture-rate settings on the running Currency Wars backend (the desktop-managed unified backend on 127.0.0.1:18765, or a legacy daemon on a custom port). Fields: `dry_run`, `require_foreground`, `click_mode`, `capture_mode`, `capture_fps`, `capture_min_interval_s`. SAFETY: `dry_run` is STRICTLY MONOTONIC (false -> true only). While the daemon runs with dry_run=true it refuses `true -> false` with reason=\"monotonic_dry_run_violation\"; to take live control restart it via `cw_daemon(command=\"start\", dry_run=false)` (UAC elevation). `click_mode` accepts only `physical` or `fast_restore` (`background_msg` is deprecated and refused).",
  cw_observe: "Capture a single live Honkai: Star Rail Currency Wars frame on demand (`on_demand`: does not auto-capture between calls; use `cw_act(action=\"wait_until\")` or `wait` + `cw_observe(lite=true)` to poll) and return a structured JSON snapshot. Defaults to `compact=true` (omits pixel box/center, saving ~29% tokens). Pass `lite=true` (~250 chars) or `fields=[...]` for polling, and enable `with_hints=true` ONLY during prep-phase decisions. COMBAT SIGNALS: `hud.auto_battle_visible` (btn_auto_battle present), `hud.auto_combat` (in_action OR auto_battle_visible OR state.id==\"combat\") and `hud.screen_fluctuating` (combat cut-scene / effect transition) are always returned; while either of the last two is true the payload also carries `hud.do_not_read_image: true` plus `hud.recommended_action` - obey it and call `wait_until` instead of reading any image.",
  cw_act: "Execute a semantic gameplay action (or atomic `batch`) using handles from the latest `cw_observe`. 28 actions: focus, buy, refresh, buy_exp, toggle_shop, battle, confirm, pick_card, deploy, swap, sell, retract, set_protagonist, equip, click_item, pickup_mineral, open_train_shop, safe_exit, hover, scroll, click, drag, key, wait, wait_until, reset_match, reset_abort, batch. Set `observe_after=true` to return the updated snapshot in one round-trip. Highlights: `retract` = board unit back to a free bench slot (NOT a swap, never the sell zone); `swap` = board slot exchange only; `set_protagonist` = drag a unit into the fixed `protagonist:0` halo slot; `hover`/`scroll` = cursor/wheel without clicking; `wait_until` = daemon-side local polling (timeout_s <= 600; combat is detected from in_action OR auto_battle_visible/btn_auto_battle OR state.id==\"combat\" OR auto_combat, and `until:\"ready\"` also waits out `hud.screen_fluctuating` transitions - so `wait_until` is the ONLY correct action during auto combat, never an image read); `reset_abort` REQUIRES `confirm: true` and clears a latched emergency abort (`status.fused`).",
  cw_query: "Read-only lookup of Season 2 Currency Wars SSOT knowledge. Exactly 17 kinds: `summary`, `role` (cost/bonds/position/optimal items), `bond` (breakpoints/members), `item` (kind/weight/components/recommended wearers), `recipe` (craft tree), `guides` (official non-achievement archetypes - warning: some are high-risk baits!), `kb` (structured S2 core mechanics, 3-bucket equipment law, trap warnings, text-first reading policy), `dossier` (vetted high-difficulty carry files), `blackbox_stats` (empirical multi-match clear/SSS rates), `strategy` (investment strategy SSOT), `environment` (investment environment SSOT), `halo` (protagonist halo SSOT), `boss` (plane boss SSOT + counter profiles), `affix` (enemy affix SSOT), `partner` (adventure partner SSOT), `special_rules` (user special-rule notes + tea-break / chimera / dreamweave / special multi-select weights), `lessons` (cross-match public lesson memory `agent_lessons_memory.md` - read once at match start with `max_chars: 1500`, hard cap 2400). Never guess a bond, cost, recipe or BIS item - query it.",
  cw_coach: "Coach & Monitor interface (TEXT-FIRST) without modifying YOLO. `poll` returns `reading_policy=\"text_first\"` plus `milestone_overview` {total, text_ready, needs_image_review, review_targets[]}, deduplicated non-combat strategic logs, `milestones[]` (each entry carries a fully structured `summary` - bosses / affixes / partner / board / bench / shop / bag / modal_cards - plus its own `needs_image_review` and `image_review_reason`), active guidance and black-box overview. READ `milestones[].summary` FIRST; open the entry `path` JPEG ONLY when `needs_image_review === true` (typically state.id==\"unknown\", or a boss_preview/modal whose OCR text came back empty) - `derive_image_review()` hard-returns false for combat / auto_combat / auto_battle_visible / in_action / screen_fluctuating frames, so auto combat NEVER requests an image. `capture_milestone` grabs an on-demand JPEG for that rare fallback; `guide` writes structured strategy overrides the running autochess engine hot-reloads immediately; `clear_guidance` resets overrides; `record_match` appends a completed match summary and updates the empirical tables; `stats` returns the full multi-match empirical probability tables. PUBLIC LESSON MEMORY: `lessons` reads `agent_lessons_memory.md` (default 1500 chars / hard cap 2400, at most 15 entries), `record_lesson` writes ONE distilled lesson of <= 120 chars (hard cap 140; replaces the same match_id or identical text in place) at every settlement, and `prune_lessons` trims stale entries (keep=N / match_id / clear_non_pinned; pinned entries are protected).",
  cw_overlay: "Push your live thinking / next plan / output to the desktop app native Tauri HUD pinned to the game TOP-RIGHT corner (F9 show/hide, fully mouse click-through, stays visible while unfocused, excluded from screen capture). `say` = real-time push via /api/v1/agent/overlay/push; `clear` wipes the feed; `open`/`close` merely notify the Tauri HUD (it is owned by the desktop app - NO PyQt/pythonw overlay process is ever spawned); `status` reports mode=\"tauri_hud\". Use it to narrate 1-3 sentences of intent so the player can follow along.",
};
const PARAMS = {
  cw_status: {
    lite: B("Return compact status ({window:{found,foreground}, admin, dry_run, daemon:{running}}) to save tokens."),
  },
  cw_daemon: {
    command: S("Backend lifecycle action: start (reuse the desktop backend), stop (refused for the desktop-managed backend), restart, or status.", { required: true, enum: ["start","stop","restart","status"] }),
    dry_run: B("Only used by the legacy debug path (CW_BRIDGE_PORT != 18765): start a rehearsal backend with no real mouse/keyboard input."), elevated: B("Only used by the legacy debug path: request UAC elevation for the standalone 18766 daemon."),
    overlay: B("Legacy debug path only. The desktop app always owns the Tauri HUD overlay, so this has no effect on 18765."),
  },
  cw_config: {
    dry_run: B("true = simulate actions only (tightening). false is rejected while the daemon already runs with dry_run=true - restart via cw_daemon(command=\"start\", dry_run=false) instead."),
    require_foreground: B("Require Star Rail window to be in the foreground."), click_mode: S("Win32 click injection mode. background_msg was removed: PostMessage delivery bypasses the foreground-focus safety loop.", { enum: ["physical","fast_restore"] }),
    capture_mode: S("Capture mode: on_demand (default low-overhead) or stream (low-FPS capped).", { enum: ["on_demand","stream"] }), capture_fps: N("Max FPS in stream mode (default 2.0)."),
    capture_min_interval_s: N("Minimum seconds between live captures (default 0.35)."),
  },
  cw_observe: {
    image_path: S("Optional offline screenshot path (omit for live game window capture)."), run_ocr: B("Run OCR on HUD/cards/buttons (default true; when false, OCR-dependent HUD fields are null and hud.ocr=false)."),
    with_hints: B("Attach read-only advisory info (ONLY enable in prep phase—skip in combat/modals): bond counts, missing roles, interest tier, shop copy counts, craftable recipes, ML scores."),
    compact: B("Omit redundant pixel box/center coordinates (default true; pass false only when raw pixel coordinates are needed)."),
    lite: B("Ultra-compact polling payload (only state + hud, <=300 chars, ~95% token reduction vs full). Automatically deduplicates unchanged frames with unchanged=true."),
    fields: A("Optional dot-path projection list (e.g. [\"state.id\",\"hud.gold\",\"hud.in_action\",\"hud.is_modal\"])."),
    diagnostics: B("Attach pixel diagnostics ({frame_changed, diff_mean, brightness, dhash}); auto-attached whenever state.id==\"unknown\"."),
    save_annotated: S("Rare debug fallback ONLY (omit during normal play to avoid image-reading overhead): pass \"temp\" only when state.id==\"unknown\" persists or JSON/OCR cannot explain the screen."),
    auto_daemon: B("Auto-start the local vision daemon if not running (default true for live capture, false when image_path is given)."), direct: B("Force one-shot in-process CLI execution instead of daemon."),
  },
  cw_act: {
    action: S("Semantic action name.", { required: true, enum: ["focus","buy","refresh","buy_exp","toggle_shop","battle","confirm","pick_card","deploy","swap","sell","retract","set_protagonist","equip","click_item","pickup_mineral","open_train_shop","safe_exit","hover","scroll","click","drag","key","wait","wait_until","reset_match","reset_abort","batch"] }),
    params: O("Action params: buy={index:0|handle:\"shop:0\"}; pick_card={index:0|handle:\"card:0\", confirm:true, delay_s:0.22}; refresh={index:0} (modal single-column reroll: use modal.cards[i].refresh_handle); deploy={bench:0|from:\"bench:0\", to:\"front\"|\"back\"|\"front:2\"}; swap={a:\"front:0\", b:\"front:2\"} (board slots only); retract={from:\"front:0\", to:\"bench:2\"} (omit to -> first free bench slot); set_protagonist={from:\"front:1\", to:\"protagonist:0\"}; sell={bench:4|target:\"front:1\"|handle:\"bench:4\"}; equip={bag:0|from:\"bag:0\", to:\"front:0\"}; click_item={bench:8|bag:0|target:\"bench:8\"}; pickup_mineral={index:0}; hover={handle:\"front:0\", hold_s:0.5}; scroll={handle:\"bag:0\", clicks:-2} or {delta:240, x:0.5, y:0.6, normalized:true}; click={x:0.5, y:0.85, normalized:true}; drag={x1,y1,x2,y2,normalized}; key={key:\"v\"}; wait={seconds:3.0} (max 60s); wait_until={until:\"ready\"|\"in_action_false\"|\"combat_end\"|\"modal\"|\"state_change\", timeout_s:45 (max 600), poll_interval_s:2.5 (max 10), with_hints:false, lite:false, fields:[...]}; reset_abort={confirm:true}; batch={actions:[{action:\"buy\",index:0},...], delay_s:0.22, stop_on_error:true, allow_shifting_handles:false}."),
    dry_run: B("Optional per-call dry-run override."), observe_after: B("Wait briefly and attach a fresh compact observation snapshot (live mode only; skipped in dry_run). Do not call cw_observe() again immediately after using this."),
    observe_delay_s: N("Delay in seconds before post-action observe (default 0.28)."), observe_with_hints: B("Include read-only hints in the post-action observation snapshot (prep phase only)."),
    observe_compact: B("Return compact post-action observation snapshot (default true; pass false for full coords)."), observe_fields: A("Optional dot-path projection list for the post-action observation snapshot."),
    thought: S("Optional brief thinking note shown live in the floating overlay before the action executes (1-2 sentences). Alias: `thinking`."), thinking: S("Alias of `thought` for overlay consistency with `cw_overlay`."),
    next_plan: S("Optional concise next-step plan pinned at the top of the floating overlay (what you intend to do next). Alias: `plan`."), plan: S("Alias of `next_plan`."),
    output: S("Optional short summary message for the user displayed in the floating overlay."),
  },
  cw_query: {
    kind: S("Knowledge query type (17 kinds). CLI aliases: special_rules -> special-rules, blackbox_stats -> blackbox-stats.", { required: true, enum: ["summary","role","bond","item","recipe","guides","kb","dossier","blackbox_stats","strategy","environment","halo","boss","affix","partner","special_rules","lessons"] }),
    name: S("Role, bond, item, KB section, carry dossier, strategy, environment, halo, boss, affix or partner name/keyword."), bond: S("Bond/keyword filter for `guides`, `bond`, or `dossier`."),
    limit: N("Maximum results for `guides`/`recipe`/`strategy`/`environment`/`halo`/`boss`/`affix`/`partner`/`special_rules` (default 8)."),
    max_chars: N("Character budget for text-heavy kinds (`lessons`). Default 1500, hard cap 2400, minimum 200 - keep it at 1500 to protect the context window."),
  },
  cw_coach: {
    command: S("Coach operation. CLI aliases: record_lesson -> record-lesson, prune_lessons -> prune-lessons.", { required: true, enum: ["poll","capture_milestone","guide","clear_guidance","record_match","stats","lessons","record_lesson","prune_lessons"] }),
    match_id: S("Optional match ID filter or target."), since_seq: N("For `poll`: only return milestones with seq > since_seq."), since_offset: N("For `poll`: incremental byte cursor returned by previous poll."),
    limit: N("For `poll`: max cleaned strategic log lines (default 60)."), log_path: S("For `poll`: optional explicit log file path."), tag: S("For `capture_milestone`: milestone tag (e.g., boss_preview, check_board)."),
    reason: S("For `capture_milestone`: why this frame is captured."), stage: S("For `capture_milestone`: optional stage label (e.g., 2-1)."), image_path: S("For `capture_milestone`: optional local image path."),
    primary_carry: S("For `guide`: locked single primary carry name."), main_bond: S("For `guide`: target main bond."), support_bonds: A("For `guide`: target support bonds."), preferred_roles: A("For `guide`: preferred core/support roles."),
    forbidden_roles: A("For `guide`: forbidden trap/bait roles."), priority_items: A("For `guide`: priority equipment names."), avoid_items: A("For `guide`: equipment names to avoid."),
    tempo_mode: S("For `guide`: economy/leveling tempo mode.", { enum: ["auto","fast_8","reroll_low","stabilize"] }), bosses_observed: A("For `guide`: bosses read by VLM from boss_preview."),
    affixes_observed: A("For `guide`: enemy affixes read by VLM from boss_preview."), reasoning: S("For `guide`: concise strategic reasoning (also shown on overlay)."),
    record: O("For `record_match`: structured match summary {match_id, difficulty, primary_carry, main_bond, support_bonds, bosses, affixes, partner, env, final_board, carry_items, cleared, rank_grade, final_hp, failure_cause, key_lessons}."),
    lesson: S("For `record_lesson`: the ONE reusable lesson distilled from this match. Keep it <= 120 chars (hard cap 140); no play-by-play logs."), outcome: S("For `record_lesson`: match result (win / lose / clear / ...)."),
    rank_grade: S("For `record_lesson`: final grade (e.g. SSS / SS / A)."), pinned: B("For `record_lesson`: pin the entry so FIFO pruning never evicts it."),
    query: S("For `lessons`: keyword filter over match_id / carry / bond / outcome / grade / lesson text (omit for the most recent entries)."), max_chars: N("For `lessons`: character budget (default 1500, hard cap 2400, minimum 200)."),
    keep: N("For `prune_lessons`: how many newest non-pinned entries to keep (default 10)."), clear_non_pinned: B("For `prune_lessons`: drop every non-pinned entry (pinned entries survive)."),
  },
  cw_overlay: {
    command: S("Overlay action: open, close, status, say, or clear.", { required: true, enum: ["open","close","status","say","clear"] }), thinking: S("For `say`: brief reasoning / thought process (1-3 sentences)."),
    next_plan: S("For `say`: concise next-step plan pinned at the top of the overlay."), output: S("For `say`: short user-facing output or takeaway."),
    follow_game: B("Legacy PyQt overlay option kept for backward compatibility only; the Tauri HUD ignores it (it never hides on focus loss)."), width: N("Legacy PyQt overlay width (ignored by the Tauri HUD)."),
    height: N("Legacy PyQt overlay height (ignored by the Tauri HUD)."), opacity: N("Legacy PyQt overlay opacity (ignored by the Tauri HUD)."),
  },
};
const TOOLS = Object.keys(TOOL_META).map((n) => ({ name: n, description: DESC[n], parameters: PARAMS[n], meta: TOOL_META[n], run: RUN[n] }));
export function apply(ctx, config = {}) {
  const paths = resolvePaths(config);
  // 守护进程状态文件/令牌必须按本次配置解析出的 workingDir 读取（消除硬编码 DEFAULT_WORKING_DIR）
  setActiveWorkingDir(paths.workingDir);
  const toolCtx = { paths, timeoutMs: Number(config.timeoutMs || 60_000) };
  const activeCwSessions = new Set(), mirroredSeqBySession = new Map();
  const mirrorSessionOutputToOverlay = async (session, sessionId) => {
    try {
      if (!session || typeof session.seq !== 'number' || typeof session.eventAt !== 'function') return;
      const sid = String(sessionId || session.id || 'default'), total = session.seq;
      const prevSeq = mirroredSeqBySession.has(sid) ? mirroredSeqBySession.get(sid) : Math.max(0, total - 12);
      if (total <= prevSeq) return;
      mirroredSeqBySession.set(sid, total);
      const texts = [], thinks = [];
      for (let seq = prevSeq; seq < total; seq += 1) {
        const ev = session.eventAt(seq);
        if (!ev || ev.type !== 'assistant/message') continue;
        const { text, thinking } = extractAssistantTextAndThinking((ev.data?.message ?? ev.data)?.content);
        if (text) texts.push(text);
        if (thinking) thinks.push(thinking);
      }
      const outText = compactOverlayText(texts.join('\n\n'), 650), thinkText = compactOverlayText(thinks.slice(-1)[0] || '', 420);
      if (!outText && !thinkText) return;
      await fetchJson(agentUrl(getEndpoint(paths), '/overlay/push'), { method: 'POST', body: { thinking: thinkText, output: outText, kind: outText ? 'output' : 'thought' }, timeoutMs: 1500 }).catch(() => {});
    } catch { /* 悬浮窗镜像完全隔离，绝不影响 Agent 回合执行 */ }
  };
  const noteCwToolCall = (exec) => {
    const session = exec?.session || exec?.agent?.session || null;
    const sessionId = String(session?.id || exec?.sessionId || exec?.agent?.id || '');
    if (sessionId) activeCwSessions.add(sessionId);
    if (session) void mirrorSessionOutputToOverlay(session, sessionId);
  };
  // 自动订阅 DSH 回合结束事件：把当前对局会话里 Agent 的真实回复与思考自动镜像到置顶悬浮窗
  if (typeof ctx.on === 'function') {
    const bindHook = () => ctx.on('agent/turn-stopping', (payload) => {
      try {
        const agent = payload?.agent, session = agent?.session, sid = String(session?.id || agent?.id || '');
        if (!session) return;
        if (sid && activeCwSessions.has(sid)) { void mirrorSessionOutputToOverlay(session, sid); return; }
        // 若守护进程已启动且游戏在线，也尝试镜像当前主会话输出
        if (session?.header?.origin !== 'subagent') {
          void daemonHealth(paths, 450, undefined, { lite: true }).then((live) => {
            if (live && live.window?.found) { if (sid) activeCwSessions.add(sid); return mirrorSessionOutputToOverlay(session, sid); }
          });
        }
      } catch { /* 隔离异常，绝不影响回合收尾 */ }
    });
    if (typeof ctx.effect === 'function') ctx.effect(bindHook); else bindHook();
  }
  if (ctx.systemPrompt && typeof ctx.systemPrompt.section === 'function') {
    ctx.systemPrompt.section({
      name: 'tool:currency-wars',
      order: 155,
      text: [
      "Use ONLY the native `cw_*` tools (`cw_status`, `cw_daemon`, `cw_observe`, `cw_act`, `cw_config`, `cw_query`, `cw_overlay`, `cw_coach`) to play, supervise, or analyze Honkai: Star Rail Currency Wars—do NOT shell out to `cw.cmd` when these native tools are available.",
      "The plugin owns low-rate on-demand screen capture (`on_demand`: one frame only when `cw_observe` or `wait_until` is called, zero idle 60fps polling), YOLO/ArcFace/DeepMetric/OCR vision, semantic handle mapping (`front:i`, `back:i`, `bench:i`, `shop:i`, `bag:i`, `card:i`, `mineral:i`, `protagonist:0`, `btn:*`), and Win32 execution; you own strategy and decisions.",
      "TEXT-FIRST RULE (Play AND Coach): decide from structured text only. `cw_observe` already returns every strategic fact as text — `hud` (stage/gold/hp/pop/in_action/is_modal/shop_open/shop_surface), `board`/`bench`/`shop`/`bag`, `modal.cards[].ocr`, `modal.boss_preview` (bosses/affixes/partner/boss_counters), `modal.protagonist_slot`, `buttons.extra`, `ocr_summary` and `hints`. Do NOT read screenshots in the normal loop.",
      "Read an image ONLY when (a) `cw_coach(command=\"poll\")` returns `needs_image_review === true` for that milestone, (b) the OCR text you actually need is empty, or (c) `state.id == \"unknown\"` persists — and even then inspect the auto-attached pixel `diagnostics` first (brightness/diff_mean/frame_changed separate black-screen, frozen frame and cutscene without any image).",
      "Coach / Monitor Mode: (1) `cw_query(kind=\"kb\")`, `cw_query(kind=\"blackbox_stats\")` and `cw_query(kind=\"dossier\", name=...)` for rules/BIS/risks; (2) `cw_coach(command=\"poll\", since_offset=..., since_seq=...)` returns `reading_policy=\"text_first\"`, deduplicated strategic logs and `milestones[]` entries whose `summary` already carries bosses/affixes/cards/board text — read `summary` first and open the entry `path` JPEG only when that entry has `needs_image_review === true`; (3) push overrides with `cw_coach(command=\"guide\", ...)` (the live engine hot-reloads them); (4) at settlement call `cw_coach(command=\"record_match\", record={...})` to grow the empirical tables.",
      "Knowledge: `cw_query` exposes exactly 17 kinds — `summary`, `role`, `bond`, `item`, `recipe`, `guides`, `kb`, `dossier`, `blackbox_stats`, `strategy`, `environment`, `halo`, `boss`, `affix`, `partner`, `special_rules`, `lessons`. Never guess a bond, cost, recipe or BIS item.",
      "Token-Saving & JSON-First Rules: (1) `compact=true` is the default for `cw_observe` and `cw_act(observe_after=true)`. (2) During combat/transitions/settlement prefer `cw_act(action=\"wait_until\", params={\"until\":\"ready\"})` so the daemon polls locally (timeout_s caps at 600s and the wrapper widens its own timeout to match); if polling manually ALWAYS pass `cw_observe(lite=true)` or `fields=[...]` — never full observe or `with_hints=true` while waiting. (3) Enable `with_hints=true` ONLY on the first prep-phase decision observe. (4) `cw_act(observe_after=true)` already returns the fresh snapshot — do not re-observe the same frame. (5) Do not pass `save_annotated` routinely; `state.id==\"unknown\"` already auto-attaches `diagnostics`.",
      "Startup sequence (once per match): (1) make sure the user has the ONE controlled backend running — the CurrencyWarDesktop app hosts it automatically on 127.0.0.1:18765 (`/api/v1/agent`), together with the native Tauri HUD pinned to the game top-right corner; NEVER try to start a separate daemon process (there is no standalone 18766 daemon any more, and `cw_daemon(command=\"start\")` only reuses the desktop backend or tells the user to open the app), (2) `cw_status(lite=true)` — verify `window.found==true`, `admin==true`, and if `window.foreground==false` call `cw_act(action=\"focus\")`, (3) `cw_observe(with_hints=true)` before prep-phase handle actions.",
      "State routing: if `hud.is_modal==true` (env/strategy/protagonist/special_multi_select/supply/encounter/tea_break/boss_preview/settlement) use `pick_card` (`card:i`, `confirm=true`) or `confirm` — never `buy`; single-column rerolls use `modal.cards[i].refresh_handle` through `refresh`; protagonist halo picks use `set_protagonist` with `modal.protagonist_slot`; if `hud.in_action==true` never click `battle` — `wait_until` instead (or `key(\"v\")` first for auto-battle); on `window_not_foreground` call `focus` and retry; in prep phase with `hud.shop_open==false` call `toggle_shop` first.",
      "Safety: `dry_run` is monotonically tightening — `/config` can never flip True→False, restart with `cw_daemon(command=\"start\", dry_run=false)` for live input (UAC). `click_mode` is only `physical` or `fast_restore` (`background_msg` is refused). `batch` refuses more than one `bag:*`/`mineral:*` shifting handle unless `allow_shifting_handles=true`. A latched emergency abort shows `status.fused==true` — recover with `cw_act(action=\"reset_abort\", params={\"confirm\": true})`. Respect the `随便骰子` 0-item rule and the protected-unit sell guard.",
      "IRON RULE - NEVER READ IMAGES DURING AUTO COMBAT OR SCREEN FLUCTUATION: whenever `hud.auto_combat === true`, `hud.in_action === true`, `hud.auto_battle_visible === true` (the btn_auto_battle control is on screen), `state.id === \"combat\"`, or `hud.screen_fluctuating === true` (combat cut-scene / effect transition), you MUST NOT call `save_annotated`, open a screenshot, or read any image file. `cw_observe` already sets `hud.do_not_read_image: true` and `hud.recommended_action` for exactly these frames - just call `cw_act(action=\"wait_until\", params={\"until\":\"combat_end\"})` for auto combat or `cw_act(action=\"wait_until\", params={\"until\":\"ready\"})` for a fluctuating transition, and wait for the HUD to settle.",
      "PUBLIC LESSON MEMORY PROTOCOL (`autochess/data/knowledge/agent_lessons_memory.md`): (1) once per match at startup call `cw_query(kind=\"lessons\", max_chars=1500)` and read the returned `text` - it is the distilled experience of previous matches; (2) at the end of EVERY match (`settlement`) call `cw_coach(command=\"record_lesson\", lesson=\"...\", primary_carry=..., main_bond=..., outcome=..., rank_grade=..., match_id=...)` with EXACTLY ONE reusable lesson of <= 120 chars (hard cap 140 chars); (3) never write play-by-play logs and never invent matches or numbers; (4) call `cw_coach(command=\"prune_lessons\", keep=10)` only when the memory is stale. The file keeps at most 15 entries (FIFO eviction, pinned entries protected) and must never be read beyond 2400 chars.",
      "Overlay: your thinking chain (`thinking` / `next_plan` / `output`) is rendered by the desktop app native Tauri HUD pinned to the game top-right corner (F9 show/hide, fully click-through, stays visible when unfocused, excluded from screen capture). Push it with `cw_overlay(command=\"say\", ...)` or inline `thought`/`next_plan` on `cw_act(...)`; it is the ONLY overlay — do not spawn PyQt/pythonw overlay processes.",
      ].join(' '),
    });
  }
  for (const spec of TOOLS) {
    try {
      ctx.tools.register(defineToolFn({
        name: spec.name,
        description: spec.description,
        parameters: spec.parameters,
        output: OUTPUT,
        timeoutMs: toolTimeoutMs(toolCtx.timeoutMs, spec.meta),
        isConcurrencySafe: () => spec.meta.safe,
        async execute(args, exec) {
          if (spec.meta.note) noteCwToolCall(exec);
          return spec.run(toolCtx, args || {}, exec?.signal);
        },
      }));
    } catch (error) {
      ctx.logger?.warn?.(`dsh-currency-wars: failed to register ${spec.name} (${String(error)})`);
    }
  }
}
