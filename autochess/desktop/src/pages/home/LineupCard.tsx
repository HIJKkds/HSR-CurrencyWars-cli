import { RotateCw } from "lucide-react";
import { Button, Meter, Panel } from "../../components/ui";
import { useAppStore } from "../../store/appStore";
import type { LineupModelStatus } from "../../types/api";
import { supportBonds } from "../../utils/match";
const fmtPct = (value: number | undefined): string => (typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "--");
export function LineupCard({
  lineupModel,
  lineupError,
  onRetry,
}: {
  lineupModel: LineupModelStatus | null;
  lineupError?: string | null;
  onRetry?: () => void;
}) {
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
  const hasError = apiConnected && Boolean(lineupError);
  const metaLabel = !apiConnected
    ? "等待后端连接"
    : hasError && !lineupModel
      ? "模型状态获取失败"
      : lineupModel
        ? `${lineupModel.available ? "ONNX 就绪" : "ONNX 未就绪"} · ${lineupModel.guides_count} 套攻略`
        : "模型状态加载中";
  const dotColor = !apiConnected
    ? "var(--warn)"
    : hasError
      ? "var(--danger)"
      : lineupModel?.available
        ? "var(--ok)"
        : undefined;
  const supportsText = supports.join(" · ");
  const guideTitle = summary?.guide_title || summary?.guide_id || "等待进入对局或识别场上角色后自动匹配";
  const carryText = carryRoles.length > 0 ? `主 C：${carryRoles.join("、")}` : "主 C：待识别";
  const lockedText = lockedTitle ? `${lockedTitle}${lockedCarry ? ` · 主 C ${lockedCarry}` : ""}` : "未锁定 · 观察中";
  return (
    <Panel
      title="阵容推理"
      meta={
        <span className="inline-flex items-center gap-1.5" title={hasError && lineupError ? lineupError : metaLabel}>
          {dotColor && <span className="w-1.5 h-1.5 rounded-full shrink-0" style={{ background: dotColor }} />}
          <span>{metaLabel}</span>
        </span>
      }
      actions={
        hasError && onRetry ? (
          <Button variant="ghost" size="sm" icon={<RotateCw className="w-3 h-3" />} onClick={onRetry} title={lineupError || "重试获取阵容推理"}>
            重试
          </Button>
        ) : undefined
      }
      className="h-full"
      bodyClassName="flex flex-col"
    >
      <div className="flex flex-col gap-2.5 flex-1">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] min-w-0">
          <span className="text-fg-3 shrink-0">主攻羁绊</span>
          {lineupModel?.main_bond ? <span className="chip chip-accent">{lineupModel.main_bond}</span> : <span className="text-fg-3">待定阵</span>}
          <span className="text-fg-3 shrink-0 ml-1">辅助</span>
          {supports.length > 0 ? <span className="text-fg-2 truncate min-w-0" title={supportsText}>{supportsText}</span> : <span className="text-fg-3">暂无</span>}
        </div>
        <div className="min-w-0">
          <div className="text-[11px] text-fg-3">匹配攻略</div>
          <div className="mt-0.5 flex items-center justify-between gap-2 min-w-0">
            <span className="text-[12px] text-fg truncate" title={guideTitle}>{guideTitle}</span>
            {typeof confidence === "number" && <span className="text-[11px] font-mono-code num text-accent shrink-0">{(confidence * 100).toFixed(0)}%</span>}
          </div>
          <Meter pct={typeof confidence === "number" ? confidence * 100 : 0} tone="accent" className="mt-1.5" />
        </div>
        <div className="text-[11px] text-fg-2 truncate" title={carryText}>{carryText}</div>
        <div className="min-w-0">
          <div className="text-[11px] text-fg-3">阵容锁定</div>
          <div className="mt-0.5 flex items-center justify-between gap-2 min-w-0">
            <span className={`text-[12px] truncate ${lockedTitle ? "text-fg" : "text-fg-3"}`} title={lockedText}>
              {lockedText}
            </span>
            {lockedTitle !== "" && lockPlane > 0 && <span className="text-[11px] font-mono-code num text-fg-3 shrink-0">{lockPlane} 位面锁定</span>}
          </div>
        </div>
        {lineupModel && (
          <div className="mt-auto pt-1.5 border-t border-line flex items-center gap-x-2 text-[10.5px] font-mono-code num text-fg-3 truncate" title={`Top-1 ${fmtPct(metrics?.top1_hit)} · NDCG@3 ${typeof metrics?.ndcg3 === "number" ? metrics.ndcg3.toFixed(3) : "--"} · 陷阱规避 ${fmtPct(metrics?.trap_avoid_rate)}`}>
            <span>Top-1 {fmtPct(metrics?.top1_hit)}</span><span>·</span>
            <span>NDCG@3 {typeof metrics?.ndcg3 === "number" ? metrics.ndcg3.toFixed(3) : "--"}</span><span>·</span>
            <span>避坑 {fmtPct(metrics?.trap_avoid_rate)}</span>
          </div>
        )}
      </div>
    </Panel>
  );
}
