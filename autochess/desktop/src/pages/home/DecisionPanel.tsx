import { Panel } from "../../components/ui";
import { useAppStore } from "../../store/appStore";
import type { LineupModelStatus } from "../../types/api";
export function DecisionPanel({ lineupModel }: { lineupModel: LineupModelStatus | null }) {
  const detected = useAppStore((s) => s.gameStatus.detected);
  const engineText = useAppStore((s) => s.engineStatus.text);
  const matchState = useAppStore((s) => s.matchState);
  const actionHint = matchState.action_hint;
  const isOffline = !detected && Boolean(matchState.stage || actionHint || matchState.updated_at > 0 || matchState.shop_slots.length > 0);
  const alerts = lineupModel?.boss_counter_plan?.alerts ?? [];
  const hint = !detected && !isOffline ? "未检测到游戏窗口，可点击右侧「上传本地截图测试识别」离线体验。" : actionHint || "已就绪，等待对局进入决策阶段。";
  return (
    <Panel title="当前决策" actions={<span className="text-[11px] text-fg-3 truncate max-w-[180px]">{isOffline ? "离线测试模式" : engineText}</span>} className="h-full">
      <p className="text-[15px] font-medium leading-relaxed text-fg line-clamp-3 min-h-[66px]">{hint}</p>
      <div className="mt-3 pt-2.5 border-t border-line">
        <div className="text-[11px] text-fg-3 mb-1.5">首领预警</div>
        {alerts.length > 0 ? (
          <div className="space-y-1">
            {alerts.map((alert, idx) => (
              <div key={idx} className="flex items-stretch gap-2 min-w-0">
                <span className="w-[2px] rounded-full shrink-0 self-stretch" style={{ background: "var(--warn)" }} />
                <span className="text-[11px] text-fg-2 leading-snug">{alert}</span>
              </div>
            ))}
          </div>
        ) : lineupModel === null ? <div className="text-[11px] text-fg-3">--</div> : <div className="text-[11px] text-ok">无特殊首领预警</div>}
      </div>
    </Panel>
  );
}
