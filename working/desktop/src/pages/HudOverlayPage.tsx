import { useEffect } from "react";
import { useAppStore } from "../store/appStore";

/**
 * HudOverlayPage - 游戏窗口右上角固定跟随大悬浮窗 (#/hud)
 *
 * 在 Tauri v2 中由原生 Win32 追踪线程紧贴《崩坏：星穹铁道》客户区右上角，
 * 以 transparent + decorations:false + alwaysOnTop + ignoreCursorEvents(true) 运行；
 * 游戏窗口非最上方或最小化时自动隐藏，游戏关闭时联动主程序自动退出。
 */
export function HudOverlayPage() {
  const { bootstrap, matchState, engineStatus, gameStatus, preferences } = useAppStore();

  useEffect(() => {
    document.body.classList.add("window-hud");
    void bootstrap();
    return () => document.body.classList.remove("window-hud");
  }, [bootstrap]);

  const isRunning = engineStatus.state === "running";
  const isPaused = engineStatus.state === "paused";
  const isForeground = gameStatus.is_foreground;
  const hpPct = Math.max(0, Math.min(100, matchState.hp));

  const statusMeta = !gameStatus.detected
    ? { dot: "#e09f5a", label: "等待游戏", bg: "rgba(224, 159, 90, 0.16)", fg: "#f2c48d" }
    : isRunning && !isForeground
      ? { dot: "#e09f5a", label: "未置顶暂停", bg: "rgba(224, 159, 90, 0.18)", fg: "#f5c589" }
      : isRunning
        ? { dot: "#52be8c", label: "自动运行中", bg: "rgba(82, 190, 140, 0.18)", fg: "#82e0b4" }
        : isPaused
          ? { dot: "#d8b36c", label: "已暂停", bg: "rgba(216, 179, 108, 0.18)", fg: "#f0d394" }
          : { dot: "#7da6d8", label: "待机就绪", bg: "rgba(125, 166, 216, 0.16)", fg: "#b5d2f5" };

  const topBonds = matchState.active_bonds.slice(0, 4);
  const shopTips = Object.values(matchState.shop_highlights || {}).filter(Boolean).slice(0, 3);
  const planeBosses: Array<string | null> = [
    matchState.match_bosses?.[0] ?? null,
    matchState.match_bosses?.[1] ?? null,
    matchState.match_bosses?.[2] ?? null,
  ];
  const activePlaneIdx = matchState.stage.startsWith("1-")
    ? 0
    : matchState.stage.startsWith("2-")
      ? 1
      : matchState.stage.startsWith("3-")
        ? 2
        : -1;
  const partnerDisplay = matchState.partner || matchState.partner_name || "";

  return (
    <div className="w-screen h-screen p-1.5 pointer-events-none select-none overflow-hidden">
      <div
        className="w-full h-full rounded-2xl p-3.5 flex flex-col justify-between gap-2.5 shadow-2xl"
        style={{
          background: "linear-gradient(160deg, rgba(16, 20, 30, 0.90) 0%, rgba(11, 14, 22, 0.86) 100%)",
          border: "1.5px solid rgba(216, 179, 108, 0.45)",
          color: "#eef1f6",
          backdropFilter: "blur(14px)",
        }}
      >
        {/* Header: 状态 + 阶段 + 权限/置顶提示 */}
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <span
              className={`w-2.5 h-2.5 rounded-full shrink-0 ${isRunning && isForeground ? "dot-pulse" : ""}`}
              style={{ background: statusMeta.dot }}
            />
            <span className="text-sm font-semibold tracking-wide shrink-0" style={{ color: "#f3dc9e" }}>
              货币战争
            </span>
            <span
              className="text-[11px] px-2 py-0.5 rounded-full font-medium shrink-0"
              style={{ background: statusMeta.bg, color: statusMeta.fg }}
            >
              {statusMeta.label}
            </span>
          </div>

          <div className="flex items-center gap-1.5 shrink-0 text-xs font-mono-code">
            <span
              className="px-2 py-0.5 rounded-md font-semibold"
              style={{ background: "rgba(255, 255, 255, 0.08)", color: "#f5dfaa" }}
            >
              {matchState.stage || "待机"}
            </span>
            {matchState.round > 0 && (
              <span className="text-[11px] opacity-70">R{matchState.round}</span>
            )}
          </div>
        </div>

        {/* 权限告警（非管理员时醒目提醒） */}
        {gameStatus.detected && !gameStatus.is_admin && (
          <div
            className="px-2.5 py-1 rounded-lg text-[11px] font-medium truncate"
            style={{
              background: "rgba(229, 107, 107, 0.20)",
              border: "1px solid rgba(229, 107, 107, 0.45)",
              color: "#ffb4b4",
            }}
          >
            ⚠ 非管理员运行，请右键主目录 currency-war-desktop.exe 以管理员身份启动
          </div>
        )}

        {/* Core 3 Metric Tiles */}
        <div className="grid grid-cols-3 gap-2">
          <div
            className="rounded-xl px-2.5 py-2"
            style={{ background: "rgba(255, 255, 255, 0.055)", border: "1px solid rgba(255, 255, 255, 0.08)" }}
          >
            <div className="flex items-center justify-between text-[11px] opacity-65">
              <span>金币</span>
              <span style={{ color: "#e8c882" }}>+{matchState.interest}</span>
            </div>
            <div className="mt-0.5 text-lg font-bold tabular-nums leading-tight" style={{ color: "#f8e2a8" }}>
              {matchState.gold}
            </div>
          </div>

          <div
            className="rounded-xl px-2.5 py-2"
            style={{ background: "rgba(255, 255, 255, 0.055)", border: "1px solid rgba(255, 255, 255, 0.08)" }}
          >
            <div className="flex items-center justify-between text-[11px] opacity-65">
              <span>生命</span>
              {matchState.streak > 0 && <span style={{ color: "#7fd6ab" }}>{matchState.streak}连</span>}
            </div>
            <div className="mt-0.5 text-lg font-bold tabular-nums leading-tight" style={{ color: "#7fd6ab" }}>
              {matchState.hp}
            </div>
            <div className="mt-1 h-1 rounded-full overflow-hidden" style={{ background: "rgba(255,255,255,0.12)" }}>
              <div className="h-full rounded-full" style={{ width: `${hpPct}%`, background: "#52be8c" }} />
            </div>
          </div>

          <div
            className="rounded-xl px-2.5 py-2"
            style={{ background: "rgba(255, 255, 255, 0.055)", border: "1px solid rgba(255, 255, 255, 0.08)" }}
          >
            <div className="text-[11px] opacity-65">人口 / 备战</div>
            <div className="mt-0.5 text-lg font-bold tabular-nums leading-tight">
              {matchState.board_count}/{matchState.board_cap || "-"}
            </div>
            <div className="text-[10px] opacity-65 tabular-nums">
              备战 {matchState.bench_count}/{matchState.bench_cap}
            </div>
          </div>
        </div>

        {/* 本局奇遇伙伴 + 三位面首领 */}
        <div
          className="rounded-xl px-2.5 py-2 space-y-1.5"
          style={{
            background: "rgba(255, 255, 255, 0.05)",
            border: "1px solid rgba(216, 179, 108, 0.22)",
          }}
        >
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span className="opacity-65 shrink-0">奇遇伙伴</span>
            <span
              className="font-medium truncate"
              style={{ color: partnerDisplay ? "#f5dfaa" : "rgba(238, 241, 246, 0.45)" }}
              title={partnerDisplay || "待识别"}
            >
              {partnerDisplay || "待识别"}
            </span>
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            {(["一位面", "二位面", "三位面"] as const).map((planeLabel, idx) => {
              const bossName = planeBosses[idx];
              const isCurrent =
                activePlaneIdx === idx ||
                (Boolean(bossName) && Boolean(matchState.current_boss) && bossName === matchState.current_boss);
              return (
                <div
                  key={planeLabel}
                  className="rounded-lg px-1.5 py-1 min-w-0"
                  style={{
                    background: isCurrent ? "rgba(216, 179, 108, 0.18)" : "rgba(0, 0, 0, 0.24)",
                    border: isCurrent
                      ? "1px solid rgba(216, 179, 108, 0.55)"
                      : "1px solid rgba(255, 255, 255, 0.07)",
                  }}
                >
                  <div
                    className="text-[10px] leading-none"
                    style={{ color: isCurrent ? "#f5dfaa" : "rgba(238, 241, 246, 0.55)" }}
                  >
                    {planeLabel}
                  </div>
                  <div
                    className="mt-1 text-[11px] font-medium truncate leading-tight"
                    style={{ color: bossName ? "#eef1f6" : "rgba(238, 241, 246, 0.40)" }}
                    title={bossName || "待识别"}
                  >
                    {bossName || "待识别"}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Active Bonds + Shop Recommendations */}
        <div className="space-y-1.5 min-h-0 flex-1 flex flex-col justify-center">
          {topBonds.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {topBonds.map((b) => (
                <span
                  key={b.id}
                  className="px-2 py-0.5 rounded-md text-[11px] font-medium tabular-nums"
                  style={{
                    background: b.count >= b.next_tier ? "rgba(216, 179, 108, 0.22)" : "rgba(255, 255, 255, 0.07)",
                    border: "1px solid rgba(216, 179, 108, 0.28)",
                    color: b.count >= b.next_tier ? "#f5dfaa" : "#d8dee9",
                  }}
                >
                  {b.name} {b.count}/{b.next_tier || b.count}
                </span>
              ))}
            </div>
          )}

          {preferences.hud_shop_highlight && shopTips.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
              <span className="px-1.5 py-0.5 rounded font-semibold" style={{ background: "#d8b36c", color: "#15120a" }}>
                推荐买入
              </span>
              {shopTips.map((tip, i) => (
                <span key={i} className="truncate max-w-[110px]" style={{ color: "#f6e3b3" }}>
                  {tip}
                </span>
              ))}
            </div>
          )}

          {/* Action Hint */}
          <div
            className="rounded-xl px-2.5 py-2 text-xs leading-snug"
            style={{
              background: "rgba(0, 0, 0, 0.30)",
              border: "1px solid rgba(255, 255, 255, 0.08)",
              color: "#e6ebf3",
            }}
          >
            <div className="line-clamp-2">
              {isRunning && !isForeground
                ? "游戏窗口未置顶，已暂停模拟操作，切回游戏自动恢复"
                : matchState.action_hint || "已挂接至游戏右上角，按 F7 开始 / 暂停对局"}
            </div>
          </div>
        </div>

        {/* Footer Hotkey Strip */}
        <div
          className="pt-1.5 flex items-center justify-between text-[10px] opacity-65 font-mono-code"
          style={{ borderTop: "1px solid rgba(255, 255, 255, 0.08)" }}
        >
          <span>F7 启停 · F9 显隐</span>
          <span>Shift+Esc 紧急停止</span>
        </div>
      </div>
    </div>
  );
}
