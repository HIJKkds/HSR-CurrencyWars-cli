import { useShallow } from "zustand/react/shallow";
import { Meter } from "../../components/ui";
import { useAppStore } from "../../store/appStore";
import { isOfflineTestMode } from "../../utils/match";
const CELL_BORDER = ["", "border-l border-line", "border-t border-line lg:border-t-0 lg:border-l", "border-l border-t border-line lg:border-t-0"];
const clampInt = (value: number, min = 0, max = Number.POSITIVE_INFINITY): number =>
  Number.isFinite(value) ? Math.min(max, Math.max(min, Math.trunc(value))) : min;
export function StatusStrip() {
  const { apiConnected, gameStatus, matchState } = useAppStore(
    useShallow((s) => ({ apiConnected: s.apiConnected, gameStatus: s.gameStatus, matchState: s.matchState })),
  );
  const hasOfflineResult = isOfflineTestMode(gameStatus.detected, matchState);
  const detected = gameStatus.detected || hasOfflineResult;
  const gold = clampInt(matchState.gold, 0);
  const interest = clampInt(matchState.interest, 0, 99);
  const interestBars = Math.min(5, Math.max(0, interest));
  const hp = detected ? clampInt(matchState.hp, 0, 100) : 0;
  const hpTone = hp <= 15 ? "danger" : hp <= 30 ? "warn" : "ok";
  const streak = Number.isFinite(matchState.streak) ? Math.trunc(matchState.streak) : 0;
  const cells = [
    <div key="node" className="min-w-0">
      <div className="text-[11px] text-fg-3">当前节点</div>
      <div className="mt-1 flex items-baseline gap-2 min-w-0">
        <span className="font-mono-code num text-[20px] font-semibold leading-none text-fg shrink-0">{detected && matchState.stage ? matchState.stage : "--"}</span>
        <span className="text-[11px] text-fg-2 truncate">{!apiConnected ? "等待服务连接" : hasOfflineResult ? "离线测试模式" : detected ? matchState.phase || "等待进入对局" : "等待游戏启动"}</span>
      </div>
    </div>,
    <div key="gold" className="min-w-0">
      <div className="flex items-center justify-between gap-2 text-[11px] text-fg-3"><span>金币</span><span className="text-accent num">+{detected ? interest : 0} 利息</span></div>
      <div className="mt-1 flex items-center justify-between gap-2 min-w-0">
        <span className="num text-[20px] font-semibold leading-none text-fg">{detected ? gold : "--"}</span>
        <div className="flex gap-1 shrink-0">
          {[0, 1, 2, 3, 4].map((idx) => (<span key={idx} className="w-3 h-1 rounded-full" style={{ background: detected && idx < interestBars ? "var(--accent)" : "var(--border-strong)" }} />))}
        </div>
      </div>
    </div>,
    <div key="hp" className="min-w-0">
      <div className="flex items-center justify-between gap-2 text-[11px] text-fg-3">
        <span>生命</span>
        <span className={`num ${streak < 0 ? "text-danger" : "text-ok"}`}>
          {detected && streak !== 0 ? (streak > 0 ? `${streak} 连胜` : `${Math.abs(streak)} 连败`) : ""}
        </span>
      </div>
      <div className="mt-1 flex items-center gap-2.5 min-w-0">
        <span className="num text-[20px] font-semibold leading-none text-fg shrink-0">{detected ? hp : "--"}</span>
        <Meter pct={detected ? hp : 0} tone={hpTone} className="flex-1" />
      </div>
    </div>,
    <div key="pop" className="min-w-0">
      <div className="text-[11px] text-fg-3">人口 / 备战席</div>
      <div className="mt-1 flex items-baseline gap-2 min-w-0">
        <span className="num text-[20px] font-semibold leading-none text-fg shrink-0">{detected ? `${clampInt(matchState.board_count, 0)} / ${matchState.board_cap > 0 ? clampInt(matchState.board_cap, 0) : "-"}` : "--"}</span>
        <span className="text-[11px] text-fg-2 truncate">{detected ? `备战 ${clampInt(matchState.bench_count, 0)} / ${clampInt(matchState.bench_cap, 0)}` : "备战 --"}</span>
      </div>
    </div>,
  ];
  return (
    <section className="card overflow-hidden grid grid-cols-2 lg:grid-cols-4">
      {cells.map((cell, idx) => (<div key={idx} className={`px-3 py-2.5 ${CELL_BORDER[idx]}`}>{cell}</div>))}
    </section>
  );
}
