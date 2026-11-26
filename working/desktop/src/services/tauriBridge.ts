/**
 * tauriBridge.ts - Tauri v2 原生能力适配层
 *
 * 在 Tauri 桌面环境下调用原生窗口/托盘/透明穿透悬浮窗/全局快捷键接口；
 * 在浏览器调试环境下自动安全降级，避免白屏。
 */

export function isTauriEnv(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function minimizeWindow(): Promise<void> {
  if (!isTauriEnv()) return;
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  await getCurrentWindow().minimize();
}

export async function toggleMaximizeWindow(): Promise<void> {
  if (!isTauriEnv()) return;
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  await getCurrentWindow().toggleMaximize();
}

export async function closeOrHideWindow(minimizeToTray: boolean): Promise<void> {
  if (!isTauriEnv()) return;
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  const win = getCurrentWindow();
  if (minimizeToTray) {
    await win.hide();
  } else {
    await win.close();
  }
}

export async function startDraggingWindow(): Promise<void> {
  if (!isTauriEnv()) return;
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  await getCurrentWindow().startDragging();
}

export async function setHudVisible(visible: boolean): Promise<boolean> {
  if (!isTauriEnv()) return visible;
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<boolean>("set_hud_visible", { visible });
}

export async function toggleHudWindow(): Promise<boolean> {
  if (!isTauriEnv()) return false;
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<boolean>("toggle_hud_window");
}

export async function syncHudGeometry(
  x: number,
  y: number,
  width: number,
  height: number,
): Promise<void> {
  if (!isTauriEnv()) return;
  const { invoke } = await import("@tauri-apps/api/core");
  await invoke("sync_hud_geometry", { x, y, width, height });
}

export async function listenNativeHotkeys(handlers: {
  onToggleRun: () => void;
  onCapture: () => void;
  onToggleHud: () => void;
  onEmergencyAbort: () => void;
}): Promise<() => void> {
  if (!isTauriEnv()) {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "F7") {
        e.preventDefault();
        handlers.onToggleRun();
      } else if (e.key === "F8") {
        e.preventDefault();
        handlers.onCapture();
      } else if (e.key === "F9") {
        e.preventDefault();
        handlers.onToggleHud();
      } else if (e.shiftKey && e.key === "Escape") {
        e.preventDefault();
        handlers.onEmergencyAbort();
      }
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
  return () => {
    unlisteners.forEach((fn) => fn());
  };
}
