import { useEffect, useRef, useState } from "react";
import { apiClient } from "../services/apiClient";
import {
  getAutoElevateStatus,
  isTauriEnv,
  relaunchAsAdmin,
  setAutoElevateEnabled,
  type AutoElevateStatus,
} from "../services/tauriBridge";
import { useAppStore } from "../store/appStore";
import { formatError } from "../utils/format";

export function SettingsPage() {
  const {
    preferences,
    setTheme,
    updatePreferences,
    gameStatus,
    recheckGame,
    extensions,
    showToast,
    bootstrap,
  } = useAppStore();
  const importRef = useRef<HTMLInputElement>(null);
  const [elevating, setElevating] = useState(false);
  const [autoElevate, setAutoElevate] = useState<AutoElevateStatus | null>(null);
  const [togglingAutoElevate, setTogglingAutoElevate] = useState(false);

  useEffect(() => {
    if (!isTauriEnv()) return;
    let cancelled = false;
    const load = () => {
      void getAutoElevateStatus()
        .then((st) => {
          if (!cancelled && st) setAutoElevate(st);
        })
        .catch(() => {});
    };
    load();
    const timer = window.setTimeout(load, 1800);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [gameStatus.is_admin]);

  const handleRelaunchAdmin = async () => {
    setElevating(true);
    try {
      await relaunchAsAdmin();
    } catch (e) {
      showToast(formatError(e, "未能以管理员身份重启"));
    } finally {
      setElevating(false);
    }
  };

  const handleToggleAutoElevate = async (nextEnabled: boolean) => {
    setTogglingAutoElevate(true);
    try {
      const updated = await setAutoElevateEnabled(nextEnabled);
      setAutoElevate(updated);
      showToast(
        nextEnabled
          ? "已启用后续启动免 UAC 自动管理员授权"
          : "已撤销后续启动免 UAC 自动管理员授权",
      );
    } catch (e) {
      showToast(formatError(e, nextEnabled ? "启用自动管理员授权失败" : "撤销自动管理员授权失败"));
    } finally {
      setTogglingAutoElevate(false);
    }
  };

  const handleExportConfig = async () => {
    try {
      const data = await apiClient.exportUserConfig();
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "currency_war_profile.json";
      a.click();
      URL.revokeObjectURL(url);
      showToast("已导出用户配置文件");
    } catch (e) {
      showToast(formatError(e, "导出失败"));
    }
  };

  const handleImportConfig = async (file: File | undefined) => {
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text()) as Record<string, unknown>;
      await apiClient.importUserConfig(parsed);
      await bootstrap();
      showToast(`已导入配置：${file.name}`);
    } catch (e) {
      showToast(formatError(e, "导入配置失败"));
    }
  };

  const handleResetDefaults = async () => {
    try {
      const res = await apiClient.resetUserDefaults();
      document.documentElement.setAttribute("data-theme", res.preferences.theme);
      useAppStore.setState({ preferences: res.preferences, tools: res.tools });
      showToast("已恢复默认设置");
    } catch (e) {
      showToast(formatError(e, "恢复默认失败"));
    }
  };

  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5 text-xs">
      {/* Appearance & Overlay (Dark / Light only) */}
      <div className="surface-card rounded-xl p-4 space-y-3.5">
        <h3 className="text-sm font-semibold">外观与悬浮窗</h3>

        <div>
          <div className="mb-1.5" style={{ color: "var(--text-2)" }}>界面色系</div>
          <div
            className="grid grid-cols-2 p-0.5 rounded-lg"
            style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
          >
            <button
              onClick={() => void setTheme("dark")}
              className="py-1.5 rounded-md font-medium transition cursor-pointer"
              style={{
                background: preferences.theme === "dark" ? "var(--card)" : "transparent",
                color: preferences.theme === "dark" ? "var(--text)" : "var(--text-3)",
              }}
            >
              深色
            </button>
            <button
              onClick={() => void setTheme("light")}
              className="py-1.5 rounded-md font-medium transition cursor-pointer"
              style={{
                background: preferences.theme === "light" ? "var(--card)" : "transparent",
                color: preferences.theme === "light" ? "var(--text)" : "var(--text-3)",
              }}
            >
              浅色
            </button>
          </div>
        </div>

        <label className="flex items-center justify-between pt-1 cursor-pointer">
          <span>启动后在游戏右上角固定跟随显示悬浮窗</span>
          <input
            type="checkbox"
            checked={preferences.auto_show_hud}
            onChange={(e) => void updatePreferences({ auto_show_hud: e.target.checked })}
            className="accent-amber-500 w-4 h-4"
          />
        </label>

        <label className="flex items-center justify-between cursor-pointer">
          <span>在商店槽位标注推荐买入角色</span>
          <input
            type="checkbox"
            checked={preferences.hud_shop_highlight}
            onChange={(e) => void updatePreferences({ hud_shop_highlight: e.target.checked })}
            className="accent-amber-500 w-4 h-4"
          />
        </label>

        <div
          className="flex items-center justify-between text-[11px] pt-1"
          style={{ color: "var(--text-2)" }}
        >
          <span>关闭主窗口行为</span>
          <span style={{ color: "var(--ok)" }}>完全退出（不留最小化进程）</span>
        </div>

        <div
          className="pt-2.5 flex flex-wrap items-center gap-2"
          style={{ borderTop: "1px solid var(--border)" }}
        >
          <input
            ref={importRef}
            type="file"
            accept="application/json,.json"
            className="hidden"
            onChange={(e) => {
              void handleImportConfig(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
          <button
            onClick={() => void handleExportConfig()}
            className="px-2.5 py-1 rounded-lg cursor-pointer hover:opacity-85"
            style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text-2)" }}
          >
            导出配置
          </button>
          <button
            onClick={() => importRef.current?.click()}
            className="px-2.5 py-1 rounded-lg cursor-pointer hover:opacity-85"
            style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text-2)" }}
          >
            导入配置
          </button>
          <button
            onClick={() => void handleResetDefaults()}
            className="px-2.5 py-1 rounded-lg cursor-pointer hover:opacity-85 ml-auto"
            style={{ background: "var(--danger-soft)", color: "var(--danger)" }}
          >
            恢复默认
          </button>
        </div>
      </div>

      {/* Hotkeys & Game Detection */}
      <div className="surface-card rounded-xl p-4 space-y-3.5">
        <h3 className="text-sm font-semibold">快捷键与启动检查</h3>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span>开始 / 暂停</span>
            <span className="kbd-badge">{preferences.hotkeys.toggle_run || "F7"}</span>
          </div>
          <div className="flex items-center justify-between">
            <span>单步截图识别</span>
            <span className="kbd-badge">{preferences.hotkeys.capture || "F8"}</span>
          </div>
          <div className="flex items-center justify-between">
            <span>显示 / 隐藏悬浮窗</span>
            <span className="kbd-badge">{preferences.hotkeys.toggle_hud || "F9"}</span>
          </div>
          <div className="flex items-center justify-between">
            <span style={{ color: "var(--danger)" }}>紧急停止</span>
            <span className="kbd-badge">Shift + Esc</span>
          </div>
        </div>

        <div
          className="pt-2.5 space-y-1.5 text-[11px]"
          style={{ borderTop: "1px solid var(--border)", color: "var(--text-2)" }}
        >
          <div className="flex items-center justify-between">
            <span>非游戏窗口置顶时暂停操作</span>
            <span style={{ color: "var(--ok)" }}>已强制开启</span>
          </div>
          <div className="flex items-center justify-between">
            <span>游戏关闭时自动停止并退出程序</span>
            <span style={{ color: "var(--ok)" }}>已开启</span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span>模拟输入权限状态</span>
            <div className="flex items-center gap-2">
              <span style={{ color: gameStatus.is_admin ? "var(--ok)" : "var(--danger)" }}>
                {gameStatus.is_admin ? "管理员权限已就绪" : "普通权限（需以管理员启动）"}
              </span>
              {!gameStatus.is_admin && (
                <button
                  onClick={() => void handleRelaunchAdmin()}
                  disabled={elevating}
                  className="px-2 py-0.5 rounded text-[11px] font-medium cursor-pointer disabled:opacity-50"
                  style={{ background: "var(--danger)", color: "#ffffff" }}
                >
                  {elevating ? "提权中..." : "以管理员重启"}
                </button>
              )}
            </div>
          </div>
          {autoElevate && (
            <div className="flex items-center justify-between gap-2">
              <span>后续启动自动管理员授权（免 UAC）</span>
              <div className="flex items-center gap-2">
                <span style={{ color: autoElevate.auto_elevate_enabled ? "var(--ok)" : "var(--text-3)" }}>
                  {autoElevate.auto_elevate_enabled ? "已开启" : "未开启"}
                </span>
                <button
                  onClick={() => void handleToggleAutoElevate(!autoElevate.auto_elevate_enabled)}
                  disabled={togglingAutoElevate}
                  className="px-2 py-0.5 rounded text-[11px] font-medium cursor-pointer disabled:opacity-50"
                  style={{
                    background: "var(--inset)",
                    border: "1px solid var(--border)",
                    color: "var(--text-2)",
                  }}
                >
                  {togglingAutoElevate
                    ? "处理中..."
                    : autoElevate.auto_elevate_enabled
                      ? "撤销授权"
                      : "开启"}
                </button>
              </div>
            </div>
          )}
        </div>

        <div
          className="pt-2.5 flex items-center justify-between gap-2"
          style={{ borderTop: "1px solid var(--border)" }}
        >
          <div className="min-w-0">
            <div className="font-medium">游戏进程状态</div>
            <div className="text-[11px] mt-0.5 truncate" style={{ color: "var(--text-3)" }}>
              {gameStatus.message}
            </div>
          </div>
          <button
            onClick={() => void recheckGame()}
            className="px-2.5 py-1 rounded-lg shrink-0 cursor-pointer hover:opacity-85"
            style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text-2)" }}
          >
            重新检测
          </button>
        </div>

        {extensions.length > 0 && (
          <div className="pt-2.5 space-y-1.5" style={{ borderTop: "1px solid var(--border)" }}>
            <div className="font-medium">已挂载扩展模块</div>
            {extensions.map((ext) => (
              <div
                key={ext.id}
                className="flex items-center justify-between text-[11px]"
                style={{ color: "var(--text-3)" }}
              >
                <span>{ext.name}</span>
                <span className="font-mono-code">{ext.prefix}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
