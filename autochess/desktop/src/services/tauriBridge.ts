/** Tauri v2 原生能力适配层：Tauri 下调用原生窗口/全局快捷键/直连 IPC 代理；浏览器调试环境安全降级，避免白屏。 */
import type { BackendLifecycle, BackendState, HotkeyStatus } from "../types/api";
export interface NativeHttpResponse { status: number; body: string }
export type ElevationMode = "scheduled_task" | "explicit_uac" | "already_elevated" | "unsupported";
export interface AutoElevateStatus {
  is_admin: boolean; task_registered: boolean; auto_elevate_enabled: boolean;
  elevation_mode?: ElevationMode;
  elevation_reason?: string;
}
export interface HudVisibilityResult { visible: boolean; reason?: string }
export const BACKEND_STATE_EVENT = "backend://state";
const BACKEND_LIFECYCLES: ReadonlyArray<BackendLifecycle> = ["starting", "ready", "failed", "idle"];
const isLifecycle = (value: string): value is BackendLifecycle => BACKEND_LIFECYCLES.includes(value as BackendLifecycle);
export function normalizeBackendState(payload: unknown): BackendState | null {
  if (typeof payload === "string") return isLifecycle(payload) ? { state: payload } : null;
  if (!payload || typeof payload !== "object") return null;
  const obj = payload as Record<string, unknown>;
  const rawState = typeof obj.state === "string" ? obj.state : typeof obj.status === "string" ? obj.status : "";
  if (!isLifecycle(rawState)) return null;
  const next: BackendState = { state: rawState };
  if (typeof obj.reason === "string" && obj.reason.trim()) next.reason = obj.reason;
  if (typeof obj.log_path === "string" && obj.log_path.trim()) next.log_path = obj.log_path;
  return next;
}
export function isTauriEnv(): boolean { return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window; }
async function inv<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(cmd, args);
}
const currentWindow = async () => (await import("@tauri-apps/api/window")).getCurrentWindow();
export async function minimizeWindow(): Promise<void> { if (!isTauriEnv()) return; await (await currentWindow()).minimize(); }
export async function toggleMaximizeWindow(): Promise<void> { if (!isTauriEnv()) return; await (await currentWindow()).toggleMaximize(); }
export const exitApp = async (): Promise<void> => { if (!isTauriEnv()) { window.close(); return; } await inv("exit_app"); };
export async function relaunchAsAdmin(): Promise<void> {
  if (!isTauriEnv()) throw new Error("请在项目主文件夹中右键 currency-war-desktop.exe 选择「以管理员身份运行」");
  await inv("relaunch_as_admin");
}
export async function getAutoElevateStatus(): Promise<AutoElevateStatus | null> { return isTauriEnv() ? inv<AutoElevateStatus>("get_auto_elevate_status") : null; }
export async function setAutoElevateEnabled(enabled: boolean): Promise<AutoElevateStatus> {
  if (!isTauriEnv()) throw new Error("仅桌面端环境支持自动管理员授权配置");
  return inv<AutoElevateStatus>("set_auto_elevate_enabled", { enabled });
}
export async function closeOrHideWindow(_minimizeToTray?: boolean): Promise<void> { await exitApp(); }
export async function openExternalUrl(url: string): Promise<void> {
  if (isTauriEnv()) {
    try { await inv("open_external_url", { url }); return; } catch { /* 旧版内核没有该命令，回退到 webview 打开 */ }
  }
  window.open(url, "_blank", "noopener,noreferrer");
}
export async function focusMainWindow(): Promise<void> {
  if (!isTauriEnv()) return;
  const win = await currentWindow();
  if (win.label !== "main") return;
  await win.show(); await win.unminimize(); await win.setFocus();
}
export async function startDraggingWindow(): Promise<void> { if (!isTauriEnv()) return; await (await currentWindow()).startDragging(); }
export async function setHudVisible(visible: boolean): Promise<HudVisibilityResult> {
  if (!isTauriEnv()) return { visible };
  const raw = await inv<unknown>("set_hud_visible", { visible });
  if (typeof raw === "boolean") return { visible: raw };
  if (!raw || typeof raw !== "object") return { visible };
  const obj = raw as Record<string, unknown>;
  const result: HudVisibilityResult = { visible: typeof obj.visible === "boolean" ? obj.visible : visible };
  if (typeof obj.reason === "string" && obj.reason.trim()) result.reason = obj.reason;
  return result;
}
export async function toggleHudWindow(): Promise<boolean> { if (!isTauriEnv()) return false; return inv<boolean>("toggle_hud_window"); }
export async function getApiToken(): Promise<string | null> {
  if (!isTauriEnv()) return null;
  try {
    const tok = await inv<string | null>("get_api_token");
    return typeof tok === "string" && tok.trim() ? tok.trim() : null;
  } catch { return null; }
}
export const proxyApiRequest = (method: string, path: string, body?: string, timeoutMs = 8000): Promise<NativeHttpResponse> =>
  inv<NativeHttpResponse>("proxy_api_request", { method, path, body: body ?? null, timeoutMs });
export async function listenHudVisibility(onChange: (visible: boolean) => void): Promise<() => void> {
  if (!isTauriEnv()) return () => {};
  const { listen } = await import("@tauri-apps/api/event");
  return listen<boolean>("hud://visibility", (ev) => onChange(Boolean(ev.payload)));
}
export async function getBackendState(): Promise<BackendState | null> {
  if (!isTauriEnv()) return null;
  try { return normalizeBackendState(await inv<unknown>("get_backend_state")); } catch { return null; }
}
export async function listenBackendState(onChange: (state: BackendState) => void): Promise<() => void> {
  if (!isTauriEnv()) return () => {};
  const { listen } = await import("@tauri-apps/api/event");
  return listen<unknown>(BACKEND_STATE_EVENT, (ev) => { const next = normalizeBackendState(ev.payload); if (next) onChange(next); });
}
function asHotkeyStatuses(raw: unknown): HotkeyStatus[] {
  if (!Array.isArray(raw)) return [];
  const out: HotkeyStatus[] = [];
  for (const entry of raw) {
    if (!entry || typeof entry !== "object") continue;
    const obj = entry as Record<string, unknown>;
    if (typeof obj.action !== "string" || !obj.action) continue;
    const status: HotkeyStatus = { action: obj.action, accelerator: typeof obj.accelerator === "string" ? obj.accelerator : "", registered: obj.registered === true };
    if (typeof obj.error === "string" && obj.error.trim()) status.error = obj.error;
    out.push(status);
  }
  return out;
}
/** 真实快捷键注册状态（内核不支持该命令时返回空数组，由 UI 兜底） */
export async function getHotkeyStatuses(): Promise<HotkeyStatus[]> { return isTauriEnv() ? asHotkeyStatuses(await inv<unknown>("get_hotkey_statuses")) : []; }
export async function updateHotkeys(hotkeys: Record<string, string>): Promise<HotkeyStatus[]> {
  if (!isTauriEnv()) throw new Error("仅桌面端支持修改全局快捷键");
  return asHotkeyStatuses(await inv<unknown>("update_hotkeys", { hotkeys }));
}
export async function listenNativeHotkeys(handlers: {
  onToggleRun: () => void; onCapture: () => void; onToggleHud: () => void; onEmergencyAbort: () => void;
}): Promise<() => void> {
  if (!isTauriEnv()) {
    const byKey: Record<string, () => void> = { F7: handlers.onToggleRun, F8: handlers.onCapture, F9: handlers.onToggleHud };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.altKey || e.metaKey) return;
      const action = e.shiftKey && e.key === "Escape" ? handlers.onEmergencyAbort : !e.shiftKey ? byKey[e.key] : undefined;
      if (!action) return;
      e.preventDefault(); action();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }
  const { listen } = await import("@tauri-apps/api/event");
  const unlisteners = await Promise.all([
    listen("hotkey://toggle-run", () => handlers.onToggleRun()),
    listen("hotkey://capture", () => handlers.onCapture()),
    listen("hotkey://toggle-hud", () => handlers.onToggleHud()),
    listen("hotkey://emergency-abort", () => handlers.onEmergencyAbort()),
  ]);
  return () => unlisteners.forEach((fn) => fn());
}
