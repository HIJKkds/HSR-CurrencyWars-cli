import { ChevronDown, ChevronUp } from "lucide-react";
import { useAppStore } from "../store/appStore";

export function LogDrawer() {
  const { logs, logDrawerOpen, setLogDrawerOpen } = useAppStore();
  const latest = logs[0];

  const levelColor = (lv: string) => {
    if (lv === "error") return "var(--danger)";
    if (lv === "warning") return "var(--warn)";
    if (lv === "success") return "var(--ok)";
    return "var(--text-2)";
  };

  return (
    <footer
      className="shrink-0"
      style={{ background: "var(--shell)", borderTop: "1px solid var(--border)" }}
    >
      <button
        onClick={() => setLogDrawerOpen(!logDrawerOpen)}
        className="w-full h-8 px-4 flex items-center justify-between text-xs hover:opacity-90 transition cursor-pointer"
      >
        <div className="flex items-center gap-2 min-w-0">
          <span
            className="text-[11px] px-1.5 py-0.5 rounded font-medium shrink-0"
            style={{ background: "var(--inset)", color: "var(--text-3)" }}
          >
            日志
          </span>
          <span className="truncate font-mono-code text-[11px]" style={{ color: "var(--text-2)" }}>
            {latest ? `[${latest.timestamp}] ${latest.message}` : "暂无运行日志"}
          </span>
        </div>
        <div className="flex items-center gap-1 shrink-0" style={{ color: "var(--text-3)" }}>
          <span>{logDrawerOpen ? "收起" : "展开"}</span>
          {logDrawerOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
        </div>
      </button>

      {logDrawerOpen && (
        <div className="px-4 pb-3 pt-1">
          <div
            className="h-36 overflow-y-auto rounded-lg p-2.5 font-mono-code text-[11px] space-y-1"
            style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
          >
            {logs.length === 0 ? (
              <div style={{ color: "var(--text-3)" }}>暂无日志</div>
            ) : (
              logs.map((item) => (
                <div key={item.id} className="flex gap-2">
                  <span className="shrink-0" style={{ color: "var(--text-3)" }}>
                    [{item.timestamp}]
                  </span>
                  <span style={{ color: levelColor(item.level) }}>{item.message}</span>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </footer>
  );
}
