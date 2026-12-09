import { useShallow } from "zustand/react/shallow";
import { Panel } from "../../components/ui";
import { useAppStore } from "../../store/appStore";
import { formatActionHint } from "../../utils/format";
import { isOfflineTestMode } from "../../utils/match";
export function DecisionPanel() {
  const { apiConnected, detected, engineStatus, matchState, agentFeed } = useAppStore(
    useShallow((s) => ({
      apiConnected: s.apiConnected,
      detected: s.gameStatus.detected,
      engineStatus: s.engineStatus,
      matchState: s.matchState,
      agentFeed: s.agentFeed,
    })),
  );
  const actionHint = formatActionHint(matchState.action_hint);
  const isOffline = isOfflineTestMode(detected, matchState);
  const agentActive =
    engineStatus.state === "idle" &&
    agentFeed?.takeover === true &&
    Boolean(
      agentFeed.latest_thinking?.trim() ||
        agentFeed.latest_next_plan?.trim() ||
        agentFeed.latest_output?.trim() ||
        (agentFeed.entries?.length ?? 0) > 0,
    );
  const statusLabel = !apiConnected
    ? "服务未连接"
    : agentActive
      ? `Agent 接管中${agentFeed.hud?.dry_run ? " [测试]" : ""}`
      : isOffline
        ? "离线测试模式"
        : engineStatus.text;
  const hint = agentActive
    ? agentFeed.latest_next_plan?.trim() || agentFeed.latest_output?.trim() || actionHint || "Agent 正在接管对局决策…"
    : !detected && !isOffline
      ? "未检测到游戏窗口，可点击「上传本地截图测试识别」离线体验。"
      : actionHint || "已就绪，等待对局进入决策阶段。";
  const thinking = agentActive ? agentFeed.latest_thinking?.trim() : "";
  return (
    <Panel
      title="当前决策"
      actions={
        <span className="text-[11px] text-fg-3 truncate max-w-[180px]" title={statusLabel}>
          {statusLabel}
        </span>
      }
      className="h-full"
    >
      <p className="text-[15px] font-medium leading-relaxed text-fg line-clamp-3 min-h-[48px]" title={hint}>
        {hint}
      </p>
      {thinking && (
        <p className="mt-2 pt-2 border-t border-line text-[12px] text-fg-2 line-clamp-2" title={thinking}>
          {thinking}
        </p>
      )}
    </Panel>
  );
}
