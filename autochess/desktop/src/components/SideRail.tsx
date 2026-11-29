import {
  LayoutGrid,
  Layers,
  LineChart,
  Settings,
  Puzzle,
  Moon,
  Sun,
} from "lucide-react";
import { getRegisteredPages, type PageDefinition } from "../registry/modules";
import { useAppStore } from "../store/appStore";

function renderIcon(kind: PageDefinition["icon"]) {
  const cls = "w-4 h-4";
  switch (kind) {
    case "home":
      return <LayoutGrid className={cls} />;
    case "strategy":
      return <Layers className={cls} />;
    case "report":
      return <LineChart className={cls} />;
    case "settings":
      return <Settings className={cls} />;
    default:
      return <Puzzle className={cls} />;
  }
}

export function SideRail() {
  const { activeTab, setActiveTab, preferences, setTheme, apiConnected } = useAppStore();
  const pages = getRegisteredPages();

  return (
    <aside
      className="w-16 py-3 flex flex-col items-center justify-between shrink-0 select-none"
      style={{ background: "var(--rail)", borderRight: "1px solid var(--border)" }}
    >
      <nav className="flex flex-col gap-1.5 w-full px-2">
        {pages.map((p) => {
          const active = activeTab === p.id;
          return (
            <button
              key={p.id}
              onClick={() => setActiveTab(p.id)}
              className="flex flex-col items-center gap-1 py-2 rounded-xl text-xs transition cursor-pointer"
              style={{
                background: active ? "var(--accent-soft)" : "transparent",
                color: active ? "var(--accent)" : "var(--text-3)",
              }}
            >
              {renderIcon(p.icon)}
              <span className="text-[11px]">{p.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="flex flex-col items-center gap-2.5">
        <button
          onClick={() => void setTheme(preferences.theme === "dark" ? "light" : "dark")}
          className="w-9 h-9 rounded-xl flex items-center justify-center transition hover:opacity-80 cursor-pointer"
          style={{
            background: "var(--inset)",
            border: "1px solid var(--border)",
            color: "var(--text-2)",
          }}
          title={preferences.theme === "dark" ? "切换浅色" : "切换深色"}
        >
          {preferences.theme === "dark" ? <Moon className="w-4 h-4" /> : <Sun className="w-4 h-4" />}
        </button>

        <span
          className="w-2 h-2 rounded-full"
          style={{ background: apiConnected ? "var(--ok)" : "var(--danger)" }}
          title={apiConnected ? "本地服务已连接" : "本地服务未连接"}
        />
      </div>
    </aside>
  );
}
