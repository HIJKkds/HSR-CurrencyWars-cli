import { useEffect } from "react";
import { useAppStore } from "../store/appStore";

/**
 * HudOverlayPage - 独立透明鼠标穿透悬浮窗视图 (#/hud)
 *
 * 在 Tauri v2 中以 transparent + decorations:false + alwaysOnTop + ignoreCursorEvents(true) 运行。
 */
export function HudOverlayPage() {
  const { bootstrap, matchState, engineStatus, preferences } = useAppStore();

  useEffect(() => {
    document.body.classList.add("window-hud");
    void bootstrap();
    return () => document.body.classList.remove("window-hud");
  }, [bootstrap]);

  const topBonds = matchState.active_bonds
    .slice(0, 2)
    .map((b) => `${b.name} ${b.count}/${b.next_tier || b.count}`)
    .join(" · ");

  const highlights = Object.entries(matchState.shop_highlights || {});

  return (
    <div className="w-screen h-screen flex flex-col items-center justify-between p-3 pointer-events-none select-none">
      {/* Top Capsule */}
      <div
        className="px-4 py-1.5 rounded-full flex items-center gap-3 text-xs shadow-xl"
        style={{
          background: "rgba(15, 18, 25, 0.80)",
          border: "1px solid rgba(216, 179, 108, 0.35)",
          color: "#eceff4",
          backdropFilter: "blur(12px)",
        }}
      >
        <span
          className={`w-2 h-2 rounded-full ${engineStatus.state === "running" ? "dot-pulse" : ""}`}
          style={{
            background: engineStatus.state === "running" ? "#52be8c" : "#d8b36c",
          }}
        />
        <span className="font-medium" style={{ color: "#e8c882" }}>
          {matchState.stage || "待机"}
        </span>
        <span className="opacity-30">|</span>
        <span className="tabular-nums">
          {matchState.gold} 金币 (+{matchState.interest})
        </span>
        <span className="opacity-30">|</span>
        <span className="tabular-nums" style={{ color: "#7fd6ab" }}>
          {matchState.hp} HP
        </span>
        {topBonds && (
          <>
            <span className="opacity-30">|</span>
            <span>{topBonds}</span>
          </>
        )}
        {matchState.action_hint && (
          <>
            <span className="opacity-30">|</span>
            <span className="max-w-xs truncate" style={{ color: "#f3dc9e" }}>
              {matchState.action_hint}
            </span>
          </>
        )}
      </div>

      {/* Bottom Shop Slot Highlights */}
      {preferences.hud_shop_highlight && highlights.length > 0 && (
        <div className="w-full max-w-3xl grid grid-cols-5 gap-3 mb-2">
          {[0, 1, 2, 3, 4].map((slotIdx) => {
            const tip = matchState.shop_highlights[String(slotIdx)];
            if (!tip) return <div key={slotIdx} className="h-20" />;
            return (
              <div
                key={slotIdx}
                className="h-20 rounded-xl p-2 flex flex-col justify-between"
                style={{
                  border: "1.5px solid #d8b36c",
                  background: "rgba(216, 179, 108, 0.14)",
                }}
              >
                <span
                  className="text-[10px] px-1.5 py-0.5 rounded w-fit font-semibold"
                  style={{ background: "#d8b36c", color: "#16120a" }}
                >
                  推荐
                </span>
                <span className="text-xs font-medium text-amber-100 truncate">{tip}</span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
