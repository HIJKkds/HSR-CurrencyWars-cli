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

// 注册内置 4 个核心页面（后续扩展模块可直接调用 registerPage 追加）
registerPage({ id: "home", label: "主页", icon: "home", order: 10, component: HomePage });
registerPage({ id: "strategy", label: "策略", icon: "strategy", order: 20, component: StrategyPage });
registerPage({ id: "report", label: "战报", icon: "report", order: 30, component: ReportPage });
registerPage({ id: "settings", label: "设置", icon: "settings", order: 40, component: SettingsPage });

export function App() {
  const {
    activeTab,
    toast,
    bootstrap,
    setActiveTab,
    setTheme,
    setLogDrawerOpen,
    setCmdPaletteOpen,
    recheckGame,
    toggleRun,
    captureOnce,
    toggleHud,
    emergencyAbort,
  } = useAppStore();

  useEffect(() => {
    document.body.classList.add("window-main");
    void bootstrap();

    registerCommand({
      id: "recheck-game",
      title: "重新检测《崩坏：星穹铁道》窗口",
      hint: "检测",
      action: () => useAppStore.getState().recheckGame(),
    });
    registerCommand({
      id: "theme-dark",
      title: "切换深色主题",
      hint: "主题",
      action: () => setTheme("dark"),
    });
    registerCommand({
      id: "theme-light",
      title: "切换浅色主题",
      hint: "主题",
      action: () => setTheme("light"),
    });
    registerCommand({
      id: "goto-strategy",
      title: "前往：高费留牌与权重",
      hint: "策略",
      action: () => setActiveTab("strategy"),
    });
    registerCommand({
      id: "goto-report",
      title: "前往：对局道具与战报",
      hint: "战报",
      action: () => setActiveTab("report"),
    });
    registerCommand({
      id: "toggle-log",
      title: "展开 / 收起日志",
      hint: "日志",
      action: () => setLogDrawerOpen(!useAppStore.getState().logDrawerOpen),
    });

    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCmdPaletteOpen(!useAppStore.getState().cmdPaletteOpen);
      } else if (e.key === "Escape") {
        setCmdPaletteOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);

    let unlistenNative: (() => void) | null = null;
    void listenNativeHotkeys({
      onToggleRun: () => void toggleRun(),
      onCapture: () => void captureOnce(),
      onToggleHud: () => void toggleHud(),
      onEmergencyAbort: () => void emergencyAbort(),
    }).then((fn) => {
      unlistenNative = fn;
    });

    return () => {
      document.body.classList.remove("window-main");
      window.removeEventListener("keydown", onKeyDown);
      unlistenNative?.();
    };
  }, [
    bootstrap,
    setActiveTab,
    setTheme,
    setLogDrawerOpen,
    setCmdPaletteOpen,
    recheckGame,
    toggleRun,
    captureOnce,
    toggleHud,
    emergencyAbort,
  ]);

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
