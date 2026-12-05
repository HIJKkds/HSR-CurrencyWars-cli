import { Panel } from "../../components/ui";
import { useAppStore } from "../../store/appStore";
import { getActivePlaneIdx } from "../../utils/match";
const PLANE_LABELS = ["一位面", "二位面", "三位面"] as const;
const CURRENT_BOSS_STYLE = { boxShadow: "inset 0 -1px 0 var(--accent)" };
export function PlaneTrack() {
  const matchState = useAppStore((s) => s.matchState);
  const activePlane = getActivePlaneIdx(matchState);
  const partner = matchState.partner || matchState.partner_name || "伙伴待识别";
  const affixes = (matchState.enemy_affixes ?? []).filter((affix): affix is string => Boolean(affix && affix.trim()));
  return (
    <Panel title="奇遇伙伴与位面" meta={matchState.current_boss ? <span title={matchState.current_boss}>{matchState.current_boss}</span> : undefined}>
      <div className="flex items-center gap-2 text-[11px] min-w-0">
        <span className="text-fg-3 shrink-0">奇遇伙伴</span><span className="text-fg font-medium truncate" title={partner}>{partner}</span>
      </div>
      {affixes.length > 0 && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px] min-w-0">
          <span className="text-fg-3 shrink-0">敌方词缀</span>
          {affixes.map((affix, idx) => <span key={`${affix}-${idx}`} className="chip" title={affix}>{affix}</span>)}
        </div>
      )}
      <div className="mt-2.5 grid grid-cols-3 gap-2">
        {PLANE_LABELS.map((label, idx) => {
          const boss = matchState.match_bosses?.[idx] ?? null;
          const isCurrent = activePlane === idx;
          return (
            <div key={label} className="min-w-0">
              <div className={`text-[10px] ${isCurrent ? "text-fg-2" : "text-fg-3"}`}>{label}</div>
              <div className={`mt-0.5 text-[12px] truncate ${isCurrent ? "text-fg" : "text-fg-3"}`} title={boss || "待识别"} style={isCurrent ? CURRENT_BOSS_STYLE : undefined}>{boss || "待识别"}</div>
            </div>
          );
        })}
      </div>
    </Panel>
  );
}
