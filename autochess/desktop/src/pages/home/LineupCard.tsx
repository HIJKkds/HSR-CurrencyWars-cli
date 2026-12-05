import { Meter, Panel } from "../../components/ui";
import { useAppStore } from "../../store/appStore";
import type { LineupModelStatus } from "../../types/api";
import { supportBonds } from "../../utils/match";
const fmtPct = (value: number | undefined): string => (typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "--");
export function LineupCard({ lineupModel }: { lineupModel: LineupModelStatus | null }) {
  const apiConnected = useAppStore((s) => s.apiConnected);
  const supports = supportBonds(lineupModel);
  const summary = lineupModel?.active_guide_summary;
  const carryRoles = summary?.carry_roles ?? [];
  const confidence = summary?.confidence;
  const metrics = lineupModel?.val_metrics;
  // 阵容锁定快照：后端get_lineup_commitment_snapshot() 已提供锁定攻略 / 唯一主 C / 锁定所在位面
  const commitment = lineupModel?.lineup_commitment;
  const lockedTitle = commitment?.locked_guide_title || commitment?.locked_guide_id || "";
  const lockPlane = typeof commitment?.lock_plane === "number" ? commitment.lock_plane : 0;
  const lockedCarry = commitment?.locked_primary_carry || "";
  const metaLabel = lineupModel
    ? `${lineupModel.available ? "ONNX 就绪" : "ONNX 未就绪"} · ${lineupModel.guides_count} 套攻略`
    : apiConnected ? "模型状态加载中" : "等待后端连接";
  return (
    <Panel
      title="阵容推理"
      meta={<span className="inline-flex items-center gap-1.5">
        {lineupModel?.available && <span className="w-1.5 h-1.5 rounded-full shrink-0" style={{ background: "var(--ok)" }} />}<span>{metaLabel}</span>
      </span>}
      className="h-full"
      bodyClassName="flex flex-col"
    >
      <div className="flex flex-col gap-2.5 flex-1">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] min-w-0">
          <span className="text-fg-3 shrink-0">主攻羁绊</span>
          {lineupModel?.main_bond ? <span className="chip chip-accent">{lineupModel.main_bond}</span> : <span className="text-fg-3">待定阵</span>}
          <span className="text-fg-3 shrink-0 ml-1">辅助</span>
          {supports.length > 0 ? <span className="text-fg-2 truncate min-w-0">{supports.join(" · ")}</span> : <span className="text-fg-3">暂无</span>}
        </div>
        <div className="min-w-0">
          <div className="text-[11px] text-fg-3">匹配攻略</div>
          <div className="mt-0.5 flex items-center justify-between gap-2 min-w-0">
            <span className="text-[12px] text-fg truncate">{summary?.guide_title || summary?.guide_id || "等待进入对局或识别场上角色后自动匹配"}</span>
            {typeof confidence === "number" && <span className="text-[11px] font-mono-code num text-accent shrink-0">{(confidence * 100).toFixed(0)}%</span>}
          </div>
          <Meter pct={typeof confidence === "number" ? confidence * 100 : 0} tone="accent" className="mt-1.5" />
        </div>
        <div className="text-[11px] text-fg-2 truncate">{carryRoles.length > 0 ? `主 C：${carryRoles.join("、")}` : "主 C：待识别"}</div>
        <div className="min-w-0">
          <div className="text-[11px] text-fg-3">阵容锁定</div>
          <div className="mt-0.5 flex items-center justify-between gap-2 min-w-0">
            <span className={`text-[12px] truncate ${lockedTitle ? "text-fg" : "text-fg-3"}`}>
              {lockedTitle ? `${lockedTitle}${lockedCarry ? ` · 主 C ${lockedCarry}` : ""}` : "未锁定 · 观察中"}
            </span>
            {lockedTitle !== "" && lockPlane > 0 && <span className="text-[11px] font-mono-code num text-fg-3 shrink-0">{lockPlane} 位面锁定</span>}
          </div>
        </div>
        <div className="mt-auto pt-2 border-t border-line flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] font-mono-code num text-fg-3">
          <span>Top-1 {fmtPct(metrics?.top1_hit)}</span><span>·</span>
          <span>NDCG@3 {typeof metrics?.ndcg3 === "number" ? metrics.ndcg3.toFixed(3) : "--"}</span><span>·</span>
          <span>陷阱规避 {fmtPct(metrics?.trap_avoid_rate)}</span>
        </div>
      </div>
    </Panel>
  );
}
