import { useState } from "react";
import { Search } from "lucide-react";
import { EmptyState, Panel, Segmented } from "../../components/ui";
import { useAppStore } from "../../store/appStore";
import { isOfflineTestMode } from "../../utils/match";
type RosterFilter = "all" | "board" | "bench";
const FILTER_OPTIONS = [["all", "全部"], ["board", "场上"], ["bench", "备战席"]] as const;
const costColorVar = (cost: number): string => `var(--cost-${Math.max(1, Math.min(5, cost || 1))})`;
export function RosterGrid() {
  const detected = useAppStore((s) => s.gameStatus.detected);
  const matchState = useAppStore((s) => s.matchState);
  const fieldUnits = matchState.field_units;
  const benchUnits = matchState.bench_units;
  const [filter, setFilter] = useState<RosterFilter>("all");
  const [query, setQuery] = useState("");
  const q = query.trim().toLowerCase();
  const totalUnits = fieldUnits.length + benchUnits.length;
  const isOffline = isOfflineTestMode(detected, matchState);
  const visibleUnits = [...fieldUnits, ...benchUnits].filter(
    (u) => (filter === "all" || u.zone === filter) && (!q || u.name.toLowerCase().includes(q) || u.items.some((i) => i.toLowerCase().includes(q))),
  );
  const emptyTitle = totalUnits === 0
    ? (detected || isOffline ? "暂无对局角色数据" : "等待读取对局角色数据")
    : "当前筛选无匹配角色";
  return (
    <Panel
      title="场上与备战席"
      actions={
        <>
          <label className="field flex items-center gap-1.5 w-36">
            <Search className="w-3 h-3 shrink-0 text-fg-3" />
            <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="搜索角色或装备…" className="w-full bg-transparent outline-none text-[12px] text-fg placeholder:text-fg-4" />
          </label>
          <Segmented<RosterFilter> value={filter} onChange={setFilter} ariaLabel="筛选角色位置" options={FILTER_OPTIONS} />
        </>
      }
    >
      {visibleUnits.length === 0 ? <EmptyState title={emptyTitle} /> : (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-2">
          {visibleUnits.map((unit) => {
            const costLabel = unit.costs.length > 1 ? `${unit.costs.join("/")}费` : `${unit.cost}费`;
            return (
              <div key={unit.id} className="card-inset relative overflow-hidden pl-2.5 pr-2 py-1.5 flex items-center justify-between gap-2">
                <span className="absolute left-0 top-0 bottom-0 w-[3px]" style={{ background: costColorVar(unit.cost) }} />
                <div className="min-w-0">
                  <div className="text-[12px] text-fg truncate" title={unit.name}>{unit.name}</div>
                  <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-fg-3 min-w-0">
                    <span className="shrink-0">{unit.zone === "board" ? "场上" : "备战"}</span>
                    <span className="shrink-0">{costLabel}</span>
                    {unit.items.length > 0 && (
                      <span className="text-accent truncate" title={unit.items.join(" · ")}>{unit.items.join("·")}</span>
                    )}
                  </div>
                </div>
                <div className="text-[11px] font-mono-code num text-accent shrink-0">{unit.star_label}</div>
              </div>
            );
          })}
        </div>
      )}
    </Panel>
  );
}
