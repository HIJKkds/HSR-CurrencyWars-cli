import { ChevronDown, ChevronUp, Copy, Trash2 } from "lucide-react";
import { useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { useAppStore } from "../store/appStore";
import { Button, Segmented } from "./ui";
type LevelFilter = "all" | "warning" | "error";
const FILTER_OPTIONS = [["all", "全部"], ["warning", "警告"], ["error", "错误"]] as const;
const LEVEL_COLOR: Record<string, string> = { error: "var(--danger)", warning: "var(--warn)", success: "var(--ok)" };
const levelColor = (level: string): string => LEVEL_COLOR[level] ?? "var(--text-3)";
const LOG_ROW_STYLE: CSSProperties = { contentVisibility: "auto", containIntrinsicSize: "auto 16px" };
export function LogDrawer() {
  const logs = useAppStore((s) => s.logs);
  const logDrawerOpen = useAppStore((s) => s.logDrawerOpen);
  const setLogDrawerOpen = useAppStore((s) => s.setLogDrawerOpen);
  const clearLogs = useAppStore((s) => s.clearLogs);
  const showToast = useAppStore((s) => s.showToast);
  const [level, setLevel] = useState<LevelFilter>("all");
  const scrollRef = useRef<HTMLDivElement>(null);
  const prevTopIdRef = useRef<number | null>(null);
  const prevScrollHeightRef = useRef<number>(0);
  const latest = logs[0];
  const warnings = useMemo(() => logs.filter((l) => l.level === "warning").length, [logs]);
  const errors = useMemo(() => logs.filter((l) => l.level === "error").length, [logs]);
  const filtered = useMemo(() => (level === "all" ? logs : logs.filter((l) => l.level === level)), [logs, level]);
  useLayoutEffect(() => {
    const el = scrollRef.current;
    const topId = filtered[0]?.id ?? null;
    if (el && prevTopIdRef.current !== null && topId !== prevTopIdRef.current && el.scrollTop > 16) {
      const delta = el.scrollHeight - prevScrollHeightRef.current;
      if (delta > 0) el.scrollTop += delta;
    }
    prevTopIdRef.current = topId;
    prevScrollHeightRef.current = el ? el.scrollHeight : 0;
  }, [filtered]);
  const handlePillFilter = (target: "warning" | "error") => {
    setLevel((prev) => (prev === target && logDrawerOpen ? "all" : target));
    if (!logDrawerOpen) setLogDrawerOpen(true);
  };
  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(filtered.map((l) => `[${l.timestamp}] [${l.level}] ${l.message}`).join("\n"));
      showToast(`已复制 ${filtered.length} 条日志`);
    } catch { showToast("复制失败，请检查剪贴板权限"); }
  };
  return (
    <footer className="shrink-0" style={{ background: "var(--shell)", borderTop: "1px solid var(--border)" }}>
      <div className="h-7 px-3 flex items-center gap-2">
        <button onClick={() => setLogDrawerOpen(!logDrawerOpen)} aria-expanded={logDrawerOpen} title={logDrawerOpen ? "收起日志" : "展开日志"}
          className="flex items-center gap-2 min-w-0 flex-1 h-full text-[11px] transition-colors hover:text-fg">
          <span className="text-fg-3 shrink-0">日志</span>
          <span className="w-1.5 h-1.5 rounded-full shrink-0" style={{ background: latest ? levelColor(latest.level) : "var(--text-4)" }} />
          <span className="font-mono-code truncate text-fg-2">{latest ? `[${latest.timestamp}] ${latest.message}` : "暂无运行日志"}</span>
        </button>
        <div className="flex items-center gap-2 shrink-0 text-[11px] text-fg-3">
          {warnings > 0 && (
            <button
              type="button"
              onClick={() => handlePillFilter("warning")}
              title="筛选警告日志"
              className={`px-1.5 py-0.5 rounded transition-colors hover:bg-[var(--hover)] ${level === "warning" ? "underline font-medium" : ""}`}
              style={{ color: "var(--warn)" }}
            >
              {warnings} 警告
            </button>
          )}
          {errors > 0 && (
            <button
              type="button"
              onClick={() => handlePillFilter("error")}
              title="筛选错误日志"
              className={`px-1.5 py-0.5 rounded transition-colors hover:bg-[var(--hover)] ${level === "error" ? "underline font-medium" : ""}`}
              style={{ color: "var(--danger)" }}
            >
              {errors} 错误
            </button>
          )}
          {warnings === 0 && errors === 0 && <span>无异常</span>}
          <button onClick={() => setLogDrawerOpen(!logDrawerOpen)} className="flex items-center gap-1 transition-colors hover:text-fg" aria-label={logDrawerOpen ? "收起日志" : "展开日志"}>
            <span>{logDrawerOpen ? "收起" : "展开"}</span>
            {logDrawerOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>
      <div className="grid" style={{ gridTemplateRows: logDrawerOpen ? "1fr" : "0fr", transition: "grid-template-rows 240ms var(--ease-in-out)" }}>
        <div className="overflow-hidden" inert={!logDrawerOpen}>
          <div className="h-[172px] px-3 pb-2 flex flex-col gap-1.5">
            <div className="h-7 flex items-center justify-between gap-2 shrink-0">
              <Segmented<LevelFilter> value={level} onChange={setLevel} ariaLabel="日志级别过滤" options={FILTER_OPTIONS} />
              <div className="flex items-center gap-1.5">
                <Button size="sm" icon={<Trash2 className="w-3 h-3" />} onClick={clearLogs} disabled={logs.length === 0}>清空</Button>
                <Button size="sm" icon={<Copy className="w-3 h-3" />} onClick={() => void handleCopy()} disabled={filtered.length === 0}>复制</Button>
              </div>
            </div>
            <div
              ref={scrollRef}
              onScroll={() => {
                if (scrollRef.current) prevScrollHeightRef.current = scrollRef.current.scrollHeight;
              }}
              className="flex-1 min-h-0 overflow-y-auto pr-1 space-y-0.5 font-mono-code text-[11px]"
            >
              {filtered.length === 0 ? <div className="py-3 text-center text-fg-3">暂无日志</div> : filtered.map((item) => (
                <div key={item.id} className="grid grid-cols-[64px_8px_1fr] items-start gap-2 num" style={LOG_ROW_STYLE}>
                  <span className="text-fg-3 truncate">{item.timestamp}</span>
                  <span className="w-1.5 h-1.5 rounded-full mt-1.5" style={{ background: levelColor(item.level) }} />
                  <span className="text-fg-2 break-words">{item.message}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </footer>
  );
}
