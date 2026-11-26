import { useRef } from "react";
import { apiClient } from "../services/apiClient";
import { useAppStore } from "../store/appStore";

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
      showToast(e instanceof Error ? e.message : "导出失败");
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
      showToast(e instanceof Error ? e.message : "导入配置失败");
    }
  };

  const handleResetDefaults = async () => {
    try {
      const res = await apiClient.resetUserDefaults();
      document.documentElement.setAttribute("data-theme", res.preferences.theme);
      useAppStore.setState({ preferences: res.preferences, tools: res.tools });
      showToast("已恢复默认设置");
    } catch (e) {
      showToast(e instanceof Error ? e.message : "恢复默认失败");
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
          <span>运行时自动显示游戏内悬浮窗</span>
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

        <label className="flex items-center justify-between cursor-pointer">
          <span>关闭窗口时最小化到系统托盘</span>
          <input
            type="checkbox"
            checked={preferences.minimize_to_tray}
            onChange={(e) => void updatePreferences({ minimize_to_tray: e.target.checked })}
            className="accent-amber-500 w-4 h-4"
          />
        </label>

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
