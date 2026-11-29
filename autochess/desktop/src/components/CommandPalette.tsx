import { useEffect, useRef, useState } from "react";
import { getRegisteredCommands } from "../registry/modules";
import { useAppStore } from "../store/appStore";

export function CommandPalette() {
  const { cmdPaletteOpen, setCmdPaletteOpen } = useAppStore();
  const [query, setQuery] = useState("");
  const [selectedIdx, setSelectedIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (cmdPaletteOpen) {
      setQuery("");
      setSelectedIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [cmdPaletteOpen]);

  if (!cmdPaletteOpen) return null;

  const q = query.trim().toLowerCase();
  const list = getRegisteredCommands().filter(
    (c) => !q || c.title.toLowerCase().includes(q) || c.hint.toLowerCase().includes(q),
  );
  const safeIdx = list.length > 0 ? Math.min(selectedIdx, list.length - 1) : 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-16 px-4"
      style={{ background: "rgba(8, 10, 14, 0.45)", backdropFilter: "blur(4px)" }}
      onClick={(e) => {
        if (e.target === e.currentTarget) setCmdPaletteOpen(false);
      }}
    >
      <div
        className="w-full max-w-md rounded-xl overflow-hidden shadow-2xl"
        style={{ background: "var(--shell)", border: "1px solid var(--border-top)" }}
      >
        <div
          className="px-3.5 py-2.5 flex items-center gap-2"
          style={{ borderBottom: "1px solid var(--border)" }}
        >
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedIdx(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown" && list.length > 0) {
                e.preventDefault();
                setSelectedIdx((prev) => (prev + 1) % list.length);
              } else if (e.key === "ArrowUp" && list.length > 0) {
                e.preventDefault();
                setSelectedIdx((prev) => (prev - 1 + list.length) % list.length);
              } else if (e.key === "Enter" && list[safeIdx]) {
                e.preventDefault();
                const target = list[safeIdx];
                setCmdPaletteOpen(false);
                void target.action();
              }
            }}
            placeholder="输入命令（↑↓ 选择，Enter 执行）..."
            className="flex-1 bg-transparent outline-none text-xs"
            style={{ color: "var(--text)" }}
          />
          <span className="kbd-badge">ESC</span>
        </div>
        <div className="p-1.5 max-h-64 overflow-y-auto space-y-0.5 text-xs">
          {list.length === 0 ? (
            <div className="px-3 py-5 text-center" style={{ color: "var(--text-3)" }}>
              无匹配项
            </div>
          ) : (
            list.map((cmd, idx) => {
              const active = idx === safeIdx;
              return (
                <button
                  key={cmd.id}
                  onMouseEnter={() => setSelectedIdx(idx)}
                  onClick={() => {
                    setCmdPaletteOpen(false);
                    void cmd.action();
                  }}
                  className="w-full px-3 py-2 rounded-lg flex items-center justify-between text-left transition cursor-pointer"
                  style={{
                    background: active ? "var(--accent-soft)" : "transparent",
                    color: active ? "var(--accent)" : "var(--text)",
                  }}
                >
                  <span>{cmd.title}</span>
                  <span className="kbd-badge">{cmd.hint}</span>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
