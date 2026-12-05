import { useEffect, useRef, useState } from "react";
import { Search } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { getRegisteredCommands } from "../registry/modules";
import { useAppStore } from "../store/appStore";
import type { SeasonCharacter } from "../types/api";
import { Kbd } from "./ui";
type GroupKey = "op" | "nav" | "look" | "hero";
const GROUPS: ReadonlyArray<{ key: GroupKey; label: string }> = [
  { key: "op", label: "操作" }, { key: "nav", label: "导航" }, { key: "look", label: "外观" }, { key: "hero", label: "角色" },
];
const NO_CHARACTERS: SeasonCharacter[] = [];
const NO_WISHLIST: string[] = [];
const MAX_HERO_ROWS = 20;
const groupOfCommand = (cmdId: string): GroupKey => {
  if (cmdId.startsWith("goto")) return "nav";
  if (cmdId.startsWith("theme") || cmdId === "toggle-log") return "look";
  return "op";
};
const isRealKey = (hint: string): boolean => /^(?:(?:Ctrl|Alt|Shift|Meta)\+)*(?:F\d+|[A-Z0-9]|Escape|Esc|Space)$/i.test(hint.trim());
interface PaletteRow { key: string; group: GroupKey; title: string; hint: string; run: () => void | Promise<void> }
function Highlight({ text, query }: { text: string; query: string }) {
  const idx = query ? text.toLowerCase().indexOf(query) : -1;
  if (idx < 0) return <>{text}</>;
  return (<>{text.slice(0, idx)}<span className="text-accent">{text.slice(idx, idx + query.length)}</span>{text.slice(idx + query.length)}</>);
}
const ROW_BASE = "w-full h-8 px-2 rounded-md flex items-center justify-between gap-3 text-left text-[12px] transition-colors";
export function CommandPalette() {
  const { cmdPaletteOpen, setCmdPaletteOpen, characters, wishlist, hotkeys, targetMatches, setTargetMatches, toggleWishlistHero, showToast } = useAppStore(
    useShallow((s) => ({
      cmdPaletteOpen: s.cmdPaletteOpen, setCmdPaletteOpen: s.setCmdPaletteOpen,
      characters: s.seasonCatalog?.characters ?? NO_CHARACTERS, wishlist: s.seasonCatalog?.wishlist ?? NO_WISHLIST,
      hotkeys: s.preferences.hotkeys, targetMatches: s.targetMatches, setTargetMatches: s.setTargetMatches,
      toggleWishlistHero: s.toggleWishlistHero, showToast: s.showToast,
    })),
  );
  const [query, setQuery] = useState("");
  const [selectedIdx, setSelectedIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const itemRefs = useRef<Array<HTMLButtonElement | null>>([]);
  useEffect(() => {
    if (!cmdPaletteOpen) return;
    setQuery("");
    setSelectedIdx(0);
    const timer = window.setTimeout(() => inputRef.current?.focus(), 20);
    return () => window.clearTimeout(timer);
  }, [cmdPaletteOpen]);
  const q = query.trim().toLowerCase();
  const dynamicHotkeyHint = (cmdId: string, fallback: string): string => {
    if (cmdId === "toggle-run") return hotkeys.toggle_run || fallback;
    if (cmdId === "capture-once") return hotkeys.capture || fallback;
    if (cmdId === "toggle-hud") return hotkeys.toggle_hud || fallback;
    return fallback;
  };
  const commandRows: PaletteRow[] = getRegisteredCommands()
    .map((cmd) => ({ ...cmd, hint: dynamicHotkeyHint(cmd.id, cmd.hint) }))
    .filter((c) => !q || c.title.toLowerCase().includes(q) || c.hint.toLowerCase().includes(q))
    .map((cmd) => ({ key: `cmd:${cmd.id}`, group: groupOfCommand(cmd.id), title: cmd.title, hint: cmd.hint, run: () => { void cmd.action(); } }));
  const numericQuery = /^\d{1,3}$/.test(q) ? Math.min(999, Number(q)) : null;
  const targetMatchRows: PaletteRow[] = [];
  if (numericQuery !== null) {
    targetMatchRows.push({
      key: `cmd:set-target-matches-${numericQuery}`,
      group: "op",
      title: numericQuery === 0 ? "设置定量对局：无限 (∞)" : `设置定量对局：${numericQuery} 局`,
      hint: "局数",
      run: () => {
        setTargetMatches(numericQuery);
        showToast(numericQuery === 0 ? "已将定量对局设为无限 (∞)" : `已设置定量对局：${numericQuery} 局`);
      },
    });
  }
  if (!q || "清除定量局数重置无限".includes(q) || "局数".includes(q) || "target".includes(q)) {
    targetMatchRows.push({
      key: "cmd:clear-target-matches",
      group: "op",
      title: targetMatches > 0 ? `清除定量局数限制（当前 ${targetMatches} 局 → ∞）` : "定量对局：当前已为无限 (∞)",
      hint: "局数",
      run: () => {
        setTargetMatches(0);
        showToast("已将定量对局设为无限 (∞)");
      },
    });
  }
  const heroRows: PaletteRow[] = q ? characters
    .filter((hero) => hero.name.toLowerCase().includes(q) || hero.multi_bonds.some((bond) => bond.toLowerCase().includes(q)) || (hero.single_bond || "").toLowerCase().includes(q))
    .slice(0, MAX_HERO_ROWS)
    .map((hero) => {
      const locked = wishlist.includes(hero.name);
      const costLabel = hero.costs.length > 1 ? `${hero.costs.join("/")}费` : `${hero.cost}费`;
      return {
        key: `hero:${hero.id || hero.name}`, group: "hero" as GroupKey, title: `${hero.name} · ${costLabel}`, hint: locked ? "已留牌" : "留牌",
        run: async () => {
          await toggleWishlistHero(hero.name);
          const nowLocked = useAppStore.getState().seasonCatalog?.wishlist.includes(hero.name) ?? false;
          if (nowLocked !== locked) {
            showToast(nowLocked ? `${hero.name} 已加入留牌` : `${hero.name} 已移出留牌`);
          }
        },
      };
    }) : [];
  const allRows: PaletteRow[] = [...commandRows, ...targetMatchRows, ...heroRows];
  const rows = GROUPS.flatMap((group) => allRows.filter((row) => row.group === group.key));
  const safeIdx = rows.length > 0 ? Math.min(selectedIdx, rows.length - 1) : 0;
  useEffect(() => {
    if (!cmdPaletteOpen) return;
    itemRefs.current[safeIdx]?.scrollIntoView({ block: "nearest" });
  }, [cmdPaletteOpen, safeIdx]);
  if (!cmdPaletteOpen) return null;
  const finalize = (row: PaletteRow) => { setCmdPaletteOpen(false); void row.run(); };
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center pt-[12vh] px-4" style={{ background: "rgba(0, 0, 0, 0.45)" }} onClick={(e) => { if (e.target === e.currentTarget) setCmdPaletteOpen(false); }}>
      <div className="anim-pop w-full max-w-lg rounded-lg overflow-hidden" style={{ background: "var(--raised)", boxShadow: "var(--shadow-pop)" }} role="dialog" aria-modal="true" aria-label="命令面板">
        <div className="h-10 px-3 flex items-center gap-2" style={{ borderBottom: "1px solid var(--border)" }}>
          <Search className="w-3.5 h-3.5 shrink-0 text-fg-3" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => { setQuery(e.target.value); setSelectedIdx(0); }}
            onKeyDown={(e) => {
              if (e.nativeEvent.isComposing || e.keyCode === 229) return;
              if (e.key === "ArrowDown" && rows.length > 0) { e.preventDefault(); setSelectedIdx((prev) => (prev + 1) % rows.length); }
              else if (e.key === "ArrowUp" && rows.length > 0) { e.preventDefault(); setSelectedIdx((prev) => (prev - 1 + rows.length) % rows.length); }
              else if (e.key === "Enter" && rows[safeIdx]) { e.preventDefault(); finalize(rows[safeIdx]); }
              else if (e.key === "Escape") { e.preventDefault(); setCmdPaletteOpen(false); }
            }}
            placeholder="输入命令、角色或定量局数（↑↓ 选择，Enter 执行，Esc 关闭）"
            role="combobox"
            aria-expanded
            aria-controls="cmdk-listbox"
            aria-activedescendant={rows.length > 0 ? `cmdk-opt-${safeIdx}` : undefined}
            aria-autocomplete="list"
            className="flex-1 bg-transparent outline-none text-[12px] text-fg placeholder:text-fg-4"
          />
          <Kbd>ESC</Kbd>
        </div>
        <div id="cmdk-listbox" role="listbox" aria-label="命令列表" className="max-h-[320px] overflow-y-auto p-1.5">
          {rows.length === 0 ? (
            <div className="px-3 py-5 text-center text-[12px] text-fg-3">无匹配项</div>
          ) : GROUPS.map((group) => {
            const items = rows.map((row, idx) => ({ row, idx })).filter(({ row }) => row.group === group.key);
            if (items.length === 0) return null;
            return (
              <div key={group.key} className="mb-1 last:mb-0">
                <div role="presentation" className="px-2 pt-1.5 pb-1 text-[11px] text-fg-3">{group.label}</div>
                {items.map(({ row, idx }) => (
                  <button
                    key={row.key}
                    id={`cmdk-opt-${idx}`}
                    ref={(el) => { itemRefs.current[idx] = el; }}
                    role="option"
                    tabIndex={-1}
                    aria-selected={idx === safeIdx}
                    onMouseEnter={() => setSelectedIdx(idx)}
                    onClick={() => finalize(row)}
                    className={`${ROW_BASE} ${idx === safeIdx ? "bg-[var(--accent-soft)] text-accent" : "text-fg hover:bg-[var(--hover)]"}`}
                  >
                    <span className="truncate"><Highlight text={row.title} query={q} /></span>
                    {isRealKey(row.hint) ? <Kbd>{row.hint}</Kbd> : <span className="text-[11px] text-fg-3 shrink-0">{row.hint}</span>}
                  </button>
                ))}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
