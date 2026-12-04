import { Panel } from "../../components/ui";
import { useLineupModel } from "../home/useLineupModel";
export type EngineRowTone = "default" | "ok" | "warn" | "danger" | "accent";
export interface EngineRow { label: string; value: string; tone?: EngineRowTone }
const TONE_CLASS: Record<EngineRowTone, string> = { default: "text-fg-2", ok: "text-ok", warn: "text-warn", danger: "text-danger", accent: "text-accent" };
const fmtPct = (value: number | undefined): string | null => (typeof value === "number" ? `${(value * 100).toFixed(1)}%` : null);
export function EngineSection({ rows }: { rows: EngineRow[] }) {
  const model = useLineupModel();
  const metric = (label: string, value: string | null | undefined): EngineRow => ({ label, value: value || "--" });
  const modelRows: EngineRow[] = model ? [
    metric("阵容模型类型", model.model_type), metric("模型导出时间", model.exported_at), metric("Top-1 命中", fmtPct(model.val_metrics?.top1_hit)),
    metric("NDCG@3", typeof model.val_metrics?.ndcg3 === "number" ? model.val_metrics.ndcg3.toFixed(3) : null),
    metric("陷阱规避", fmtPct(model.val_metrics?.trap_avoid_rate)),
  ] : [{ label: "阵容模型状态", value: "加载中…" }];
  return (
    <Panel title="引擎" meta="以下状态均来自后端实时返回">
      <div>
        {[...rows, ...modelRows].map((row) => (
          <div key={row.label} className="grid grid-cols-[1fr_auto] items-center gap-3 py-1.5 border-t border-line first:border-t-0 first:pt-0 last:pb-0">
            <span className="text-[12px] text-fg-2 truncate">{row.label}</span>
            <span className={`text-[11px] font-mono-code num truncate max-w-[320px] ${TONE_CLASS[row.tone ?? "default"]}`}>{row.value}</span>
          </div>
        ))}
      </div>
    </Panel>
  );
}
