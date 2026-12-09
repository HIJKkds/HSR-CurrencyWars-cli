import { Panel } from "../../components/ui";
export type EngineRowTone = "default" | "ok" | "warn" | "danger" | "accent";
export interface EngineRow { label: string; value: string; tone?: EngineRowTone }
const TONE_CLASS: Record<EngineRowTone, string> = { default: "text-fg-2", ok: "text-ok", warn: "text-warn", danger: "text-danger", accent: "text-accent" };
export function EngineSection({ rows }: { rows: EngineRow[] }) {
  return (
    <Panel title="引擎" meta="以下状态均来自后端实时返回">
      <div>
        {rows.map((row) => (
          <div key={row.label} className="grid grid-cols-[1fr_auto] items-center gap-3 py-1.5 border-t border-line first:border-t-0 first:pt-0 last:pb-0">
            <span className="text-[12px] text-fg-2 truncate">{row.label}</span>
            <span className={`text-[11px] font-mono-code num truncate max-w-[320px] ${TONE_CLASS[row.tone ?? "default"]}`}>{row.value}</span>
          </div>
        ))}
      </div>
    </Panel>
  );
}
