import { useEffect } from "react";
import { CommandPalette } from "./components/CommandPalette";
import { GameGateBanner } from "./components/GameGateBanner";
import { LogDrawer } from "./components/LogDrawer";
import { SideRail } from "./components/SideRail";
import { TitleBar } from "./components/TitleBar";
import { HomePage } from "./pages/HomePage";
import { ReportPage } from "./pages/ReportPage";
import { SettingsPage } from "./pages/SettingsPage";
import { StrategyPage } from "./pages/StrategyPage";
import {
  getRegisteredPages,
  registerCommand,
  registerPage,
} from "./registry/modules";
import { listenNativeHotkeys } from "./services/tauriBridge";
import { useAppStore } from "./store/appStore";

// 一次性注册内置页面与全局命令（幂等覆盖，便于后续扩展模块追加）
registerPage({ id: "home", label: "主页", icon: "home", order: 10, component: HomePage });
registerPage({ id: "strategy", label: "策略", icon: "strategy", order: 20, component: StrategyPage });
registerPage({ id: "report", label: "战报", icon: "report", order: 30, component: ReportPage });
registerPage({ id: "settings", label: "设置", icon: "settings", order: 40, component: SettingsPage });

registerCommand({
  id: "toggle-run",
  title: "开始 / 暂停自动对局",
  hint: "F7",
  action: () => useAppStore.getState().toggleRun(),
});
registerCommand({
  id: "capture-once",
  title: "执行单步截图识别",
  hint: "F8",
  action: () => useAppStore.getState().captureOnce(),
});
registerCommand({
  id: "toggle-hud",
  title: "显示 / 隐藏右上角悬浮窗",
  hint: "F9",
  action: () => useAppStore.getState().toggleHud(),
});
registerCommand({
  id: "recheck-game",
  title: "重新检测《崩坏：星穹铁道》窗口",
  hint: "检测",
  action: () => useAppStore.getState().recheckGame(),
});
registerCommand({
  id: "goto-home",
  title: "前往：对局主页",
  hint: "主页",
  action: () => useAppStore.getState().setActiveTab("home"),
});
registerCommand({
  id: "goto-strategy",
  title: "前往：高费留牌与权重",
  hint: "策略",
  action: () => useAppStore.getState().setActiveTab("strategy"),
});
registerCommand({
  id: "goto-report",
  title: "前往：对局道具与战报",
  hint: "战报",
  action: () => useAppStore.getState().setActiveTab("report"),
});
registerCommand({
  id: "goto-settings",
  title: "前往：外观与快捷键设置",
  hint: "设置",
  action: () => useAppStore.getState().setActiveTab("settings"),
});
registerCommand({
  id: "theme-dark",
  title: "切换深色主题",
  hint: "主题",
  action: () => useAppStore.getState().setTheme("dark"),
});
registerCommand({
  id: "theme-light",
  title: "切换浅色主题",
  hint: "主题",
  action: () => useAppStore.getState().setTheme("light"),
});
registerCommand({
  id: "toggle-log",
  title: "展开 / 收起底部日志",
  hint: "日志",
  action: () => {
    const s = useAppStore.getState();
    s.setLogDrawerOpen(!s.logDrawerOpen);
  },
});

export function App() {
  const activeTab = useAppStore((s) => s.activeTab);
  const toast = useAppStore((s) => s.toast);

  useEffect(() => {
    document.body.classList.add("window-main");
    void useAppStore.getState().bootstrap();

    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        const s = useAppStore.getState();
        s.setCmdPaletteOpen(!s.cmdPaletteOpen);
      } else if (e.key === "Escape") {
        useAppStore.getState().setCmdPaletteOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);

    let disposed = false;
    let unlistenNative: (() => void) | null = null;
    void listenNativeHotkeys({
      onToggleRun: () => void useAppStore.getState().toggleRun(),
      onCapture: () => void useAppStore.getState().captureOnce(),
      onToggleHud: () => void useAppStore.getState().toggleHud(),
      onEmergencyAbort: () => void useAppStore.getState().emergencyAbort(),
    }).then((fn) => {
      if (disposed) {
        fn();
      } else {
        unlistenNative = fn;
      }
    });

    return () => {
      disposed = true;
      document.body.classList.remove("window-main");
      window.removeEventListener("keydown", onKeyDown);
      unlistenNative?.();
      unlistenNative = null;
    };
  }, []);

  const pages = getRegisteredPages();
  const ActiveComponent =
    pages.find((p) => p.id === activeTab)?.component || HomePage;

  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden">
      <TitleBar />
      <div className="flex-1 flex min-h-0 overflow-hidden">
        <SideRail />
        <main className="flex-1 p-4 overflow-y-auto space-y-3.5">
          <GameGateBanner />
          <ActiveComponent />
        </main>
      </div>
      <LogDrawer />
      <CommandPalette />

      {toast && (
        <div
          className="fixed bottom-11 right-4 z-50 px-3 py-2 rounded-lg text-xs shadow-xl"
          style={{
            background: "var(--card)",
            border: "1px solid var(--border-top)",
            color: "var(--text)",
          }}
        >
          {toast}
        </div>
      )}
    </div>
  );
}
