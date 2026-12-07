import { RotateCw } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { Button, Panel } from "../../components/ui";
import { useAppStore } from "../../store/appStore";
import type { LineupModelStatus } from "../../types/api";
import { isOfflineTestMode } from "../../utils/match";
export function DecisionPanel({
  lineupModel,
  lineupError,
  onRetry,
}: {
  lineupModel: LineupModelStatus | null;
  lineupError?: string | null;
  onRetry?: () => void;
}) {
  const { apiConnected, detected, engineStatus, matchState, agentFeed } = useAppStore(
    useShallow((s) => ({
      apiConnected: s.apiConnected,
      detected: s.gameStatus.detected,
      engineStatus: s.engineStatus,
      matchState: s.matchState,
      agentFeed: s.agentFeed,
    })),
  );
  const actionHint = matchState.action_hint;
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
  const counterPlan = lineupModel?.boss_counter_plan;
  const alerts = counterPlan?.alerts ?? [];
  const needHealer = Boolean(counterPlan?.need_healer);
  const needCleanse = Boolean(counterPlan?.need_cleanse);
  const avoidBonds = counterPlan?.avoid_bonds ?? [];
  const hasBossWarnings = alerts.length > 0 || needHealer || needCleanse || avoidBonds.length > 0;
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
      <p className="text-[15px] font-medium leading-relaxed text-fg line-clamp-3 min-h-[66px]" title={hint}>
        {hint}
      </p>
      <div className="mt-3 pt-2.5 border-t border-line">
        <div className="flex items-center justify-between gap-2 mb-1.5">
          <span className="text-[11px] text-fg-3">首领预警</span>
          {apiConnected && lineupError && onRetry && (
            <Button variant="ghost" size="sm" icon={<RotateCw className="w-3 h-3" />} onClick={onRetry}>
              重试
            </Button>
          )}
        </div>
        {!apiConnected ? (
          <div className="text-[11px] text-fg-3">等待后端连接</div>
        ) : lineupError && !lineupModel ? (
          <div className="text-[11px] text-danger truncate" title={lineupError}>{lineupError}</div>
        ) : hasBossWarnings ? (
          <div className="space-y-1.5">
            {(needHealer || needCleanse || avoidBonds.length > 0) && (
              <div className="flex flex-wrap items-center gap-1.5">
                {needHealer && <span className="chip" style={{ color: "var(--warn)", borderColor: "var(--warn)" }}>需带治疗</span>}
                {needCleanse && <span className="chip" style={{ color: "var(--warn)", borderColor: "var(--warn)" }}>需带解控</span>}
                {avoidBonds.length > 0 && (
                  <span className="chip" style={{ color: "var(--danger)", borderColor: "var(--danger)" }} title={`避开羁绊：${avoidBonds.join("、")}`}>
                    避开：{avoidBonds.join("、")}
                  </span>
                )}
              </div>
            )}
            {alerts.length > 0 && (
              <div className="space-y-1">
                {alerts.map((alert, idx) => (
                  <div key={idx} className="flex items-stretch gap-2 min-w-0">
                    <span className="w-[2px] rounded-full shrink-0 self-stretch" style={{ background: "var(--warn)" }} />
                    <span className="text-[11px] text-fg-2 leading-snug" title={alert}>{alert}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        ) : lineupModel === null ? (
          <div className="text-[11px] text-fg-3">加载中…</div>
        ) : (
          <div className="text-[11px] text-ok">无特殊首领预警</div>
        )}
      </div>
    </Panel>
  );
}
