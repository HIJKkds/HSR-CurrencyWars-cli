import { LayoutGrid, Layers, LineChart, Moon, Puzzle, Settings, SlidersHorizontal, Sun, type LucideIcon } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { getRegisteredPages, type PageDefinition } from "../registry/modules";
import { apiClient } from "../services/apiClient";
import { openExternalUrl } from "../services/tauriBridge";
import { useAppStore } from "../store/appStore";
const ICON_CLS = "w-[18px] h-[18px]";
const STUDIO_LABEL = "高级调参工作台（角色/羁绊/装备/规则）";
const RAIL_BTN = "w-full py-2 flex items-center justify-center text-fg-3 transition-colors hover:text-fg hover:bg-[var(--hover)]";
const ICONS: Record<PageDefinition["icon"], LucideIcon> = { home: LayoutGrid, strategy: Layers, report: LineChart, settings: Settings, plugin: Puzzle };
const renderIcon = (kind: PageDefinition["icon"]) => { const Icon = ICONS[kind] ?? Puzzle; return <Icon className={ICON_CLS} />; };
export function SideRail() {
  const { activeTab, setActiveTab, theme, setTheme } = useAppStore(
    useShallow((s) => ({ activeTab: s.activeTab, setActiveTab: s.setActiveTab, theme: s.preferences.theme, setTheme: s.setTheme })),
  );
  const pages = getRegisteredPages();
  return (
    <aside className="w-14 py-2 flex flex-col items-center justify-between shrink-0 select-none" style={{ background: "var(--rail)", borderRight: "1px solid var(--border)" }}>
      <nav className="flex flex-col gap-0.5 w-full">
        {pages.map((page, idx) => {
          const active = activeTab === page.id;
          return (
            <button key={page.id} onClick={() => setActiveTab(page.id)} title={`${page.label} (Ctrl+${idx + 1})`} aria-current={active ? "page" : undefined}
              className={`relative flex flex-col items-center gap-1 py-2 w-full transition-colors ${active ? "text-accent" : "text-fg-3 hover:text-fg hover:bg-[var(--hover)]"}`}>
              {active && <span className="absolute left-0 top-1.5 bottom-1.5 w-[2px] rounded-full" style={{ background: "var(--accent)" }} />}
              {renderIcon(page.icon)}
              <span className="text-[10px] leading-none">{page.label}</span>
            </button>
          );
        })}
      </nav>
      <div className="w-full">
        <button onClick={() => void openExternalUrl(apiClient.studioUrl())} className={RAIL_BTN} title={STUDIO_LABEL} aria-label={STUDIO_LABEL}><SlidersHorizontal className={ICON_CLS} /></button>
        <button onClick={() => void setTheme(theme === "dark" ? "light" : "dark")} className={RAIL_BTN} title={theme === "dark" ? "切换到浅色主题" : "切换到深色主题"} aria-label="切换主题">
          {theme === "dark" ? <Moon className={ICON_CLS} /> : <Sun className={ICON_CLS} />}
        </button>
      </div>
    </aside>
  );
}
