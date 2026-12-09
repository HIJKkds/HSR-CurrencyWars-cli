import { Fragment, useEffect, type ReactNode } from "react";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../store/appStore";
import type { AgentFeedEntry, AgentFeedState, EngineStatus, MatchState } from "../types/api";
import { bondReached, getActivePlaneIdx } from "../utils/match";
import { formatActionHint } from "../utils/format";
const HUD_ICE = "#9dd7ef";
const FEED_ENTRY_LIMIT = 3;
const PLANE_LABELS = ["一位面", "二位面", "三位面"];
const METRIC_VALUE = "font-mono-code num text-[18px] font-semibold leading-none";
const isFiniteNumber = (value: number | null | undefined): value is number => typeof value === "number" && Number.isFinite(value);
const compactBossName = (boss: string | null | undefined): string => {
  const s = (boss ?? "").trim();
  if (!s) return "待识别";
  return s.length > 4 ? `${s.slice(0, 4)}…` : s;
};
export function hasAgentFeedContent(feed: AgentFeedState | null | undefined): boolean {
  if (!feed) return false;
  const hud = feed.hud ?? {};
  return Boolean(
    feed.latest_thinking?.trim() ||
      feed.latest_next_plan?.trim() ||
      feed.latest_output?.trim() ||
      (feed.entries?.length ?? 0) > 0 ||
      hud.stage?.trim() ||
      isFiniteNumber(hud.gold) ||
      isFiniteNumber(hud.hp),
  );
}
export const isAgentControlling = (feed: AgentFeedState | null | undefined, engineState: string | undefined): boolean =>
  engineState === "idle" && feed?.takeover === true && hasAgentFeedContent(feed);
export interface HudMetrics {
  stage: string; gold: number; hp: number; popCurrent: number; popCap: number;
  fromAgentFeed: boolean;
}
/** HUD 指标回退：Agent 接管时优先采用 agentFeed.hud 的实时值，缺失/null 时回落到内置引擎 matchState；人口与上限成对回退 */
export function resolveHudMetrics(
  match: Pick<MatchState, "stage" | "gold" | "hp" | "board_count" | "board_cap">,
  feed: AgentFeedState | null | undefined,
  agentActive: boolean,
): HudMetrics {
  const hud = feed?.hud ?? {};
  const gold = agentActive && isFiniteNumber(hud.gold) ? hud.gold : null;
  const hpValue = agentActive && isFiniteNumber(hud.hp) ? hud.hp : null;
  const hasAgentPop = agentActive && isFiniteNumber(hud.current_pop) && isFiniteNumber(hud.max_pop);
  const popCurrent = hasAgentPop ? (hud.current_pop as number) : match.board_count;
  const popCap = hasAgentPop ? (hud.max_pop as number) : match.board_cap;
  return {
    stage: (agentActive ? (hud.stage ?? "").trim() : "") || match.stage || "待机",
    gold: gold ?? match.gold,
    hp: hpValue ?? match.hp,
    popCurrent,
    popCap,
    fromAgentFeed: agentActive && (gold !== null || hpValue !== null || hasAgentPop),
  };
}
export function pickRecentEntries(entries: AgentFeedEntry[] | null | undefined, limit: number = FEED_ENTRY_LIMIT): AgentFeedEntry[] {
  const usable = (entries ?? []).filter(
    (entry) => Boolean(entry) && Boolean(entry.output?.trim() || entry.action?.trim() || entry.next_plan?.trim() || entry.thinking?.trim()),
  );
  return usable.slice().sort((a, b) => (Number(a.seq) || 0) - (Number(b.seq) || 0)).slice(-Math.max(1, limit));
}
export const entryDisplayText = (entry: AgentFeedEntry): string =>
  entry.output?.trim() || entry.action?.trim() || entry.next_plan?.trim() || entry.thinking?.trim() || "";
export function formatClock(tsSeconds: number | null | undefined): string {
  if (!isFiniteNumber(tsSeconds) || tsSeconds <= 0) return "--:--";
  const date = new Date(tsSeconds * 1000);
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}
const entryBadge = (entry: AgentFeedEntry): { glyph: string; color: string } => {
  if (entry.action?.trim()) return entry.ok === false ? { glyph: "✗", color: "var(--hud-danger)" } : { glyph: "✓", color: "var(--hud-ok)" };
  if (entry.kind === "thought") return { glyph: "💭", color: HUD_ICE };
  return entry.kind === "action" ? { glyph: "•", color: "var(--hud-accent)" } : { glyph: "·", color: "var(--hud-text-3)" };
};
function hudStatus(
  apiConnected: boolean,
  agentActive: boolean,
  agentDryRun: boolean,
  detected: boolean,
  engineStatus: EngineStatus,
  foreground: boolean,
) {
  if (!apiConnected) return { color: "var(--hud-danger)", label: "服务已断开", pulse: false, badge: "" };
  if (agentActive) return { color: agentDryRun ? "var(--hud-warn)" : "var(--hud-ok)", label: "Agent 接管中", pulse: !agentDryRun, badge: agentDryRun ? "[测试]" : "" };
  const engineBadge = engineStatus.dry_run ? "[测试]" : "";
  if (!detected) return { color: "var(--hud-warn)", label: "等待游戏", pulse: false, badge: engineBadge };
  const st = engineStatus.state;
  const rawText = (engineStatus.text ?? "").trim();
  if (st === "aborted") return { color: "var(--hud-danger)", label: rawText && rawText !== "aborted" ? rawText : "已急停", pulse: false, badge: engineBadge };
  if (st === "error") return { color: "var(--hud-danger)", label: rawText && rawText !== "error" ? rawText : "运行异常", pulse: false, badge: engineBadge };
  if (st === "starting") return { color: "var(--hud-accent)", label: "引擎启动中", pulse: true, badge: engineBadge };
  if (st === "stopping") return { color: "var(--hud-warn)", label: "引擎停止中", pulse: true, badge: engineBadge };
  if (st === "running" && !foreground) return { color: "var(--hud-warn)", label: "未置顶暂停", pulse: false, badge: engineBadge };
  if (st === "running") return { color: "var(--hud-ok)", label: "自动运行中", pulse: true, badge: engineBadge };
  if (st === "paused") {
    const pausedLabel = engineStatus.quota_reached
      ? (rawText && rawText !== "paused" && rawText !== "已暂停" ? rawText : "已达目标局数")
      : (rawText && rawText !== "paused" ? rawText : "已暂停");
    return { color: "var(--hud-accent)", label: pausedLabel, pulse: false, badge: engineBadge };
  }
  return { color: "var(--hud-text-3)", label: "待机就绪", pulse: false, badge: engineBadge };
}
const Metric = ({ label, left, footer, children }: { label: string; left?: boolean; footer?: ReactNode; children: ReactNode }) => (
  <div className={`min-w-0 ${left ? "px-2" : "pr-2"}`} style={left ? { borderLeft: "1px solid var(--hud-line)" } : undefined}>
    <div className="text-[10px]" style={{ color: "var(--hud-text-3)" }}>{label}</div>
    <div className="flex items-baseline gap-1 min-w-0">{children}</div>{footer}
  </div>
);
const FeedRow = ({ ts, glyph, glyphColor, text, textColor, tail, testId }: { ts: string; glyph?: string; glyphColor?: string; text: string; textColor: string; tail?: ReactNode; testId?: string }) => (
  <div className="flex items-center gap-1.5 min-w-0 text-[10.5px] leading-tight" data-testid={testId}>
    <span className="font-mono-code num shrink-0" style={{ color: "var(--hud-text-3)" }}>{ts}</span>
    {glyph !== undefined && <span className="shrink-0" style={{ color: glyphColor }}>{glyph}</span>}
    <span className="truncate min-w-0" style={{ color: textColor }}>{text}</span>{tail}
  </div>
);
export function HudOverlayPage() {
  const { bootstrap, apiConnected, matchState, engineStatus, gameStatus, shopHighlight, agentFeed } = useAppStore(useShallow((s) => ({
    bootstrap: s.bootstrap, apiConnected: s.apiConnected, matchState: s.matchState, engineStatus: s.engineStatus, gameStatus: s.gameStatus, agentFeed: s.agentFeed, shopHighlight: s.preferences.hud_shop_highlight,
  })));
  useEffect(() => { document.body.classList.add("window-hud"); void bootstrap(); return () => document.body.classList.remove("window-hud"); }, [bootstrap]);
  const isRunning = engineStatus.state === "running";
  const isForeground = gameStatus.is_foreground;
  const agentActive = isAgentControlling(agentFeed, engineStatus.state);
  const agentDryRun = agentActive && Boolean((agentFeed?.hud ?? {}).dry_run);
  // 当前弹窗标题（环境/策略/伙伴等模态），由后端 overlay_feed 的 hud.modal_title 提供
  const modalTitle = ((agentFeed?.hud ?? {}).modal_title ?? "").trim();
  const metrics = resolveHudMetrics(matchState, agentFeed, agentActive);
  const hp = Math.max(0, Math.min(100, metrics.hp));
  const hpColor = hp <= 15 ? "var(--hud-danger)" : hp <= 30 ? "var(--hud-warn)" : "var(--hud-ok)";
  const recentEntries = pickRecentEntries(agentFeed?.entries);
  const newestEntry = recentEntries[recentEntries.length - 1] ?? null;
  const planText = (agentFeed?.latest_next_plan ?? "").trim() || (newestEntry?.next_plan ?? "").trim();
  const thinkingText = (agentFeed?.latest_thinking ?? "").trim() || (newestEntry?.thinking ?? "").trim();
  const latestOutput = (agentFeed?.latest_output ?? "").trim();
  const showLatestOutputRow = Boolean(latestOutput) && latestOutput !== (newestEntry ? entryDisplayText(newestEntry) : "") && latestOutput !== (agentFeed?.latest_next_plan ?? "").trim();
  const status = hudStatus(apiConnected, agentActive, agentDryRun, gameStatus.detected, engineStatus, isForeground);
  const targetMatches = engineStatus.target_matches ?? 0;
  const matchesStarted = engineStatus.matches_started ?? 0;
  const matchProgress = !agentActive && targetMatches > 0 ? `第 ${matchesStarted}/${targetMatches} 局` : "";
  const adminAlert = gameStatus.detected && !gameStatus.is_admin;
  const focusAlert = isRunning && !isForeground;
  const decisionBar = adminAlert ? "var(--hud-danger)" : focusAlert ? "var(--hud-warn)" : "var(--hud-accent)";
  const decisionText = adminAlert ? "需管理员权限 · 请在主窗口处理"
    : focusAlert ? "游戏窗口未置顶 · 已暂停，切回游戏自动恢复" : formatActionHint(matchState.action_hint) || "已挂接至游戏右上角，按 F7 开始 / 暂停对局";
  const showDecisionRow = !agentActive || adminAlert;
  const activePlane = metrics.fromAgentFeed
    ? getActivePlaneIdx({ ...matchState, stage: metrics.stage, current_boss: "" })
    : getActivePlaneIdx({ ...matchState, stage: metrics.stage });
  const partner = matchState.partner || matchState.partner_name || "伙伴待识别";
  const topBonds = matchState.active_bonds.slice(0, 3);
  const shopTips = Object.entries(matchState.shop_highlights || {}).filter(([, tier]) => tier === "high" || tier === "medium").map(([hero]) => hero).slice(0, 3);
  // Agent 接管时：若指标来自 agentFeed，隔离陈旧的 matchState 衍生字段；否则仅在真有数据时显示
  const hasPlaneData = !metrics.fromAgentFeed && Boolean(matchState.partner || matchState.partner_name || (matchState.match_bosses ?? []).some(Boolean));
  const showPlaneRow = !agentActive || hasPlaneData;
  const showBondRow = !agentActive || (!metrics.fromAgentFeed && topBonds.length > 0);
  const showRound = !metrics.fromAgentFeed && matchState.round > 0;
  const showBenchChip = !metrics.fromAgentFeed && (!agentActive || matchState.bench_count > 0);
  const showInterest = !metrics.fromAgentFeed && matchState.interest > 0;
  const showStreak = !metrics.fromAgentFeed && matchState.streak !== 0;
  const streakText = matchState.streak > 0 ? `${matchState.streak}连` : `${Math.abs(matchState.streak)}连败`;
  return (
    <div className="w-screen h-screen p-1.5 pointer-events-none select-none overflow-hidden">
      <div
        className="w-full h-full p-3 flex flex-col gap-2 rounded-[14px] anim-fade overflow-hidden"
        style={{ background: "var(--hud-bg)", border: "1px solid var(--hud-line)", color: "var(--hud-text)", textShadow: "var(--hud-shadow-text)" }}
      >
        <div className="h-5 min-h-5 flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1.5 min-w-0">
            <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${status.pulse ? "dot-pulse" : ""}`} style={{ background: status.color }} />
            <span className="text-[11px] truncate" style={{ color: "var(--hud-text-2)" }}>{status.label}</span>
            {status.badge && <span className="text-[10px] font-mono-code shrink-0" style={{ color: "var(--hud-warn)" }}>{status.badge}</span>}
            {matchProgress && <span className="text-[10px] font-mono-code num shrink-0" style={{ color: "var(--hud-text-2)" }}>{matchProgress}</span>}
            {agentActive && modalTitle && (
              <span className="text-[10px] truncate max-w-[110px] shrink" style={{ color: "var(--hud-accent)" }}>{modalTitle}</span>
            )}
          </div>
          <div className="flex items-baseline gap-1.5 shrink-0 font-mono-code num">
            <span className="text-[13px] font-semibold" style={{ color: "var(--hud-accent)" }}>{metrics.stage}</span>
            {showRound && <span className="text-[11px]" style={{ color: "var(--hud-text-3)" }}>R{matchState.round}</span>}
          </div>
        </div>
        {showDecisionRow && (
          <div className="min-h-[40px] flex items-stretch gap-2 shrink-0">
            <span className="w-[2px] rounded-full shrink-0 self-stretch" style={{ background: decisionBar }} />
            <div className="min-h-[40px] flex items-center min-w-0"><p className="text-[13px] font-medium leading-snug line-clamp-2">{decisionText}</p></div>
          </div>
        )}
        <div className="grid grid-cols-3 shrink-0">
          <Metric label="金币">
            <span className={METRIC_VALUE} style={{ color: "var(--hud-accent)" }}>{metrics.gold}</span>
            {showInterest && <span className="text-[10px] num" style={{ color: "var(--hud-text-3)" }}>+{matchState.interest}</span>}
          </Metric>
          <Metric label="生命" left footer={
            <div className="mt-1 rounded-full overflow-hidden" style={{ height: 2, background: "var(--hud-line)" }}>
              <div className="h-full rounded-full" style={{ width: `${hp}%`, background: hpColor, transition: "background var(--dur-2) var(--ease-out)" }} />
            </div>
          }>
            <span className={METRIC_VALUE} style={{ color: hpColor, transition: "color var(--dur-2) var(--ease-out)" }}>{metrics.hp}</span>
            {showStreak && <span className="text-[10px] num whitespace-nowrap" style={{ color: matchState.streak < 0 ? "var(--hud-danger)" : "var(--hud-text-3)" }}>{streakText}</span>}
          </Metric>
          <Metric label="人口 / 备战" left>
            <span className={`${METRIC_VALUE} whitespace-nowrap`} style={{ color: "var(--hud-text)" }}>{metrics.popCurrent}/{metrics.popCap > 0 ? metrics.popCap : "-"}</span>
            {showBenchChip && <span className="text-[10px] num whitespace-nowrap" style={{ color: "var(--hud-text-3)" }}>备战 {matchState.bench_count}/{matchState.bench_cap}</span>}
          </Metric>
        </div>
        {agentActive && (
          <div className="flex-1 min-h-0 flex flex-col gap-1.5 overflow-hidden" data-testid="hud-agent-feed">
            {planText && (
              <div className="flex items-stretch gap-2 min-w-0 shrink-0" data-testid="hud-agent-plan">
                <span className="w-[2px] rounded-full shrink-0 self-stretch" style={{ background: "var(--hud-accent)" }} />
                <div className="min-w-0 flex-1">
                  <div className="text-[10px] font-semibold leading-none" style={{ color: "var(--hud-accent)" }}>🎯 下一步计划</div>
                  <p className="mt-1 text-[12px] font-semibold leading-snug line-clamp-2">{planText}</p></div>
              </div>
            )}
            {thinkingText && (
              <div className="min-w-0 shrink-0" data-testid="hud-agent-thinking">
                <div className="text-[10px] font-semibold leading-none" style={{ color: HUD_ICE }}>💭 思考</div>
                <p className="mt-0.5 text-[11px] leading-snug line-clamp-2" style={{ color: "var(--hud-text-2)" }}>{thinkingText}</p></div>
            )}
            <div className="flex-1 min-h-[64px] flex flex-col overflow-hidden">
              <div className="flex items-center justify-between shrink-0">
                <span className="text-[10px] font-semibold leading-none" style={{ color: HUD_ICE }}>💬 输出 / 动作流</span>
                {agentFeed?.seq > 0 && <span className="text-[10px] font-mono-code num" style={{ color: "var(--hud-text-3)" }}>#{agentFeed.seq}</span>}
              </div>
              <div className="mt-1 min-h-[64px] flex-1 flex flex-col justify-end gap-0.5 overflow-hidden" data-testid="hud-agent-entries">
                {recentEntries.length === 0 && latestOutput ? (
                  <FeedRow ts={formatClock(agentFeed?.updated_at)} text={latestOutput} textColor="var(--hud-text-2)" />
                ) : recentEntries.map((entry, idx) => {
                  const badge = entryBadge(entry);
                  return (
                    <FeedRow
                      key={`${entry.seq}-${idx}`} ts={entry.time_str || "--:--"} glyph={badge.glyph} glyphColor={badge.color}
                      text={entryDisplayText(entry)} textColor="var(--hud-text-2)" testId="hud-agent-entry"
                      tail={(entry.repeat_count ?? 0) > 1 ? <span className="shrink-0 font-mono-code num" style={{ color: "var(--hud-text-3)" }}>×{entry.repeat_count}</span> : undefined}
                    />
                  );
                })}
                {recentEntries.length > 0 && showLatestOutputRow && (
                  <FeedRow ts={formatClock(agentFeed?.updated_at)} glyph="▸" glyphColor="var(--hud-accent)" text={latestOutput} textColor="var(--hud-text)" testId="hud-agent-latest-output" />
                )}
              </div>
            </div>
          </div>
        )}
        {showPlaneRow && (
          <div className="min-h-[18px] flex items-center gap-2 text-[11px] min-w-0 shrink-0">
            <span className="shrink-0 truncate max-w-[76px]" style={{ color: "var(--hud-text-3)" }}>{partner}</span>
            <div className="flex items-center gap-1.5 min-w-0 flex-1">
              {PLANE_LABELS.map((label, idx) => {
                const boss = matchState.match_bosses?.[idx] ?? null;
                const isCurrent = activePlane === idx;
                return (
                  <span key={label} className="truncate min-w-0"
                    style={{ color: isCurrent ? "var(--hud-text)" : "var(--hud-text-3)", boxShadow: isCurrent ? "inset 0 -1px 0 var(--hud-accent)" : undefined }}>
                    {label}·{compactBossName(boss)}
                  </span>
                );
              })}
            </div>
          </div>
        )}
        {showBondRow && (
          <div className="min-h-[16px] flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[11px] font-mono-code num shrink-0">
            {topBonds.length === 0 ? <span style={{ color: "var(--hud-text-3)" }}>暂无羁绊</span> : topBonds.map((bond, idx) => (
              <Fragment key={bond.id}>
                {idx > 0 && <span style={{ color: "var(--hud-text-3)" }}>·</span>}
                <span style={{ color: bondReached(bond) ? "var(--hud-accent)" : "var(--hud-text-2)" }}>{bond.name} {bond.count}/{bond.next_tier || bond.count}</span>
              </Fragment>
            ))}
          </div>
        )}
        {shopHighlight && shopTips.length > 0 && (
          <div className="min-h-[16px] flex items-center gap-1.5 text-[11px] min-w-0 shrink-0">
            <span className="font-semibold shrink-0" style={{ color: "var(--hud-accent)" }}>买</span>
            <span className="truncate min-w-0" style={{ color: "var(--hud-text-2)" }}>{shopTips.join(" · ")}</span>
          </div>
        )}
        <div className="mt-auto pt-1 flex items-center justify-between text-[10px] font-mono-code shrink-0" style={{ borderTop: "1px solid var(--hud-line)", color: "var(--hud-text-3)" }}>
          {agentActive ? (
            <><span>F9 显隐 · Agent 接管中</span><span>Shift+Esc 紧急停止</span></>
          ) : isRunning ? (
            <><span>Shift+Esc 急停 · F7 暂停</span><span>F9 显隐</span></>
          ) : (
            <><span>F7 启停 · F9 显隐</span><span>Shift+Esc 紧急停止</span></>
          )}
        </div>
      </div>
    </div>
  );
}
