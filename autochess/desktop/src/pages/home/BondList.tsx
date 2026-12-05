import { EmptyState, Meter, Panel } from "../../components/ui";
import { useAppStore } from "../../store/appStore";
import { formatSeasonName } from "../../utils/format";
import { bondPct, bondReached, isOfflineTestMode } from "../../utils/match";
export function BondList() {
  const detected = useAppStore((s) => s.gameStatus.detected);
  const matchState = useAppStore((s) => s.matchState);
  const bonds = matchState.active_bonds;
  const seasonName = useAppStore((s) => s.seasonCatalog?.season_name);
  const isOffline = isOfflineTestMode(detected, matchState);
  return (
    <Panel title="已生效羁绊" meta={formatSeasonName(seasonName)} className="h-full">
      {bonds.length === 0 ? <EmptyState title={detected || isOffline ? "暂无已激活羁绊" : "检测到游戏后显示当前对局羁绊"} /> : (
        <div className="space-y-2">
          {bonds.map((bond) => (
            <div key={bond.id} className="min-w-0">
              <div className="flex items-baseline justify-between gap-2 mb-1">
                <span className="text-[12px] text-fg truncate" title={bond.name}>{bond.name}{bond.is_single ? " · 独立" : ""}</span>
                <span className="text-[11px] font-mono-code num text-fg-2 shrink-0">{bond.count}/{bond.next_tier || bond.count}</span>
              </div>
              <Meter pct={bondPct(bond)} tone={bondReached(bond) ? "accent" : "muted"} />
            </div>
          ))}
        </div>
      )}
    </Panel>
  );
}
