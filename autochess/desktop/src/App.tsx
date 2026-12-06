import { useEffect } from "react";
import { CommandPalette } from "./components/CommandPalette";
import { GameGateBanner } from "./components/GameGateBanner";
import { LogDrawer } from "./components/LogDrawer";
import { SideRail } from "./components/SideRail";
import { TitleBar } from "./components/TitleBar";
import { Toast } from "./components/ui";
import { HomePage } from "./pages/HomePage";
import { ReportPage } from "./pages/ReportPage";
import { SettingsPage } from "./pages/SettingsPage";
import { StrategyPage } from "./pages/StrategyPage";
import { StudioPage } from "./pages/StudioPage";
import { getRegisteredPages, registerCommand, registerPage, type PageDefinition } from "./registry/modules";
import { listenNativeHotkeys } from "./services/tauriBridge";
import { useAppStore } from "./store/appStore";
// 一次性注册内置页面与全局命令（幂等覆盖，便于后续扩展模块追加）
const PAGES: PageDefinition[] = [
  { id: "home", label: "主页", icon: "home", order: 10, component: HomePage },
  { id: "strategy", label: "策略", icon: "strategy", order: 20, component: StrategyPage },
  { id: "studio", label: "数据", icon: "studio", order: 25, component: StudioPage },
  { id: "report", label: "战报", icon: "report", order: 30, component: ReportPage },
  { id: "settings", label: "设置", icon: "settings", order: 40, component: SettingsPage },
];
type Store = ReturnType<typeof useAppStore.getState>;
const COMMANDS: Array<[id: string, title: string, hint: string, run: (s: Store) => void]> = [
  ["toggle-run", "开始 / 暂停自动对局", "F7", (s) => void s.toggleRun()], ["capture-once", "执行单步截图识别", "F8", (s) => void s.captureOnce()],
  ["toggle-hud", "显示 / 隐藏右上角悬浮窗", "F9", (s) => void s.toggleHud()], ["recheck-game", "重新检测《崩坏：星穹铁道》窗口", "检测", (s) => void s.recheckGame()],
  ["goto-home", "前往：对局主页", "主页", (s) => s.setActiveTab("home")], ["goto-strategy", "前往：高费留牌与权重", "策略", (s) => s.setActiveTab("strategy")],
  ["goto-studio", "前往：数据配置中心", "数据", (s) => s.openStudioTab()],
  ["goto-account-profile", "前往：账号星魂 / 奇缘配置", "星魂", (s) => s.openStudioTab("account_profile")],
  ["goto-weights", "前往：角色 / 羁绊权重", "权重", (s) => s.openStudioTab("weights")],
  ["goto-equipment", "前往：角色配装与装备权重", "装备", (s) => s.openStudioTab("equipment")],
  ["goto-report", "前往：对局道具与战报", "战报", (s) => s.setActiveTab("report")], ["goto-settings", "前往：外观与快捷键设置", "设置", (s) => s.setActiveTab("settings")],
  ["theme-dark", "切换深色主题", "主题", (s) => void s.setTheme("dark")], ["theme-light", "切换浅色主题", "主题", (s) => void s.setTheme("light")],
  ["toggle-log", "展开 / 收起底部日志", "日志", (s) => s.setLogDrawerOpen(!s.logDrawerOpen)],
];
PAGES.forEach(registerPage);
COMMANDS.forEach(([id, title, hint, run]) => registerCommand({ id, title, hint, action: () => run(useAppStore.getState()) }));
export function App() {
  const activeTab = useAppStore((s) => s.activeTab);
  useEffect(() => {
    document.body.classList.add("window-main");
    void useAppStore.getState().bootstrap();
    const onKeyDown = (e: KeyboardEvent) => {
      const mod = (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey;
      if (mod && /^[1-9]$/.test(e.key)) {
        const target = getRegisteredPages()[Number(e.key) - 1];
        if (target) { e.preventDefault(); useAppStore.getState().setActiveTab(target.id); }
        return;
      }
      if (mod && e.key.toLowerCase() === "k") {
        e.preventDefault();
        const s = useAppStore.getState();
        s.setCmdPaletteOpen(!s.cmdPaletteOpen);
      } else if (e.key === "Escape" && !e.ctrlKey && !e.metaKey && !e.altKey && !e.shiftKey) {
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
    }).then((fn) => { if (disposed) fn(); else unlistenNative = fn; });
    return () => {
      disposed = true;
      document.body.classList.remove("window-main");
      window.removeEventListener("keydown", onKeyDown);
      unlistenNative?.();
      unlistenNative = null;
    };
  }, []);
  const ActiveComponent = getRegisteredPages().find((p) => p.id === activeTab)?.component || HomePage;
  return (
    <div className="h-screen w-screen flex flex-col overflow-hidden">
      <TitleBar />
      <div className="flex-1 flex min-h-0 overflow-hidden">
        <SideRail />
        <main className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-[1440px] px-5 py-4 space-y-3">
            <GameGateBanner />
            <ActiveComponent />
          </div>
        </main>
      </div>
      <LogDrawer />
      <CommandPalette />
      <Toast />
    </div>
  );
}
